//! Indirect execution on the native side ([`victory_metal_proto::Cmd::ClampIndirect`]):
//! the title's records bounded on the GPU before Metal reads them, as
//! VIctory's own clamp does on the D3D12 path (`victory-gpu`'s
//! `indirect-clamp.hlsl`, the same bounds), by a kernel Metal compiles at
//! run time (no toolchain). Metal's indirect argument layouts are D3D12's
//! for draws (`MTLDrawPrimitivesIndirectArguments`), indexed draws
//! (`MTLDrawIndexedPrimitivesIndirectArguments`), dispatches and mesh
//! dispatches (three group counts), so the clamped records are read by
//! Metal as they are. Metal has no count buffer: the records past the
//! count are written empty, so encoding all `records` runs what D3D12
//! would.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// The clamp's parameters, as the kernel reads them (`Params`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    /// 0 draw, 1 indexed draw, 2 dispatch, 3 mesh dispatch.
    pub kind: u32,
    /// Bytes from one record to the next (a multiple of 4).
    pub stride: u32,
    pub records: u32,
    /// Whether `count` names the title's record count.
    pub counted: u32,
    /// The most groups in x a dispatch runs (`indirect::widest`).
    pub widest: u32,
}

/// One threadgroup of 64 walks the records in tiles: each lane clamps its
/// own, then the first lane charges the tile against the budget in order
/// (2^27 vertex instances or threads per command buffer, the D3D12 path's
/// per list), and records past it or past the count run empty.
pub const CLAMP: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Params { uint kind; uint stride; uint records; uint counted; uint widest; };
constant uint BUDGET = 1u << 27;
constant uint GROUPS = 1u << 20;
constant uint PAST = 0xffffffffu;
static uint clamped(device const uint *a, device uint *d, uint kind, uint widest) {
    if (kind <= 1) {
        uint count = min(a[0], 1u << 24);
        uint instances = min(a[1], (1u << 26) / max(count, 1u));
        d[0] = count;
        d[1] = instances;
        d[2] = a[2];
        d[3] = a[3];
        if (kind == 1) {
            d[4] = a[4];
        }
        return count * instances;
    }
    uint3 g = uint3(a[0], a[1], a[2]);
    uint per;
    if (kind == 2) {
        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0);
        }
        per = 64;
    } else {
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        per = 128;
    }
    d[0] = g.x;
    d[1] = g.y;
    d[2] = g.z;
    return g.x * g.y * g.z * per;
}
kernel void victory_clamp_indirect(device const uchar *args [[buffer(0)]],
                                   device uchar *dest [[buffer(1)]],
                                   device atomic_uint *budget [[buffer(2)]],
                                   device const uint *count [[buffer(3)]],
                                   constant Params &p [[buffer(4)]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint costs[64];
    threadgroup uint left;
    if (lane == 0) {
        left = BUDGET - min(atomic_load_explicit(budget, memory_order_relaxed), BUDGET);
    }
    uint walked = p.counted != 0 ? min(p.records, count[0]) : p.records;
    uint tiles = (p.records + 63) / 64;
    for (uint tile = 0; tile < tiles; tile++) {
        uint record = tile * 64 + lane;
        device uint *d = (device uint *)(dest + ulong(record) * p.stride);
        uint cost = 0;
        if (record < walked) {
            cost = clamped((device const uint *)(args + ulong(record) * p.stride), d, p.kind, p.widest);
        } else if (record < p.records) {
            // Past the count: D3D12 would not run it.
            d[0] = 0;
            if (p.kind >= 2) {
                d[1] = 0;
                d[2] = 0;
            }
        }
        costs[lane] = cost;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            for (uint i = 0; i < 64; i++) {
                if (costs[i] > left) {
                    costs[i] = PAST;
                    left = 0;
                } else {
                    left -= costs[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (costs[lane] == PAST && record < walked) {
            d[0] = 0;
            if (p.kind >= 2) {
                d[1] = 0;
                d[2] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        atomic_store_explicit(budget, BUDGET - left, memory_order_relaxed);
    }
}
// A run of indirect calls of one record each, as the title makes them: one
// group of 256 walks `n` entries (each a record's and its clamped copy's GPU
// addresses), every lane clamping its own, the first lane charging them in
// order against the same budget.
struct Entry { ulong args; ulong dest; uint kind; uint pad; };
struct Run { uint n; uint widest; };
kernel void victory_clamp_indirect_run(device const Entry *e [[buffer(0)]],
                                       device atomic_uint *budget [[buffer(2)]],
                                       constant Run &p [[buffer(4)]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint costs[256];
    threadgroup uint left;
    if (lane == 0) {
        left = BUDGET - min(atomic_load_explicit(budget, memory_order_relaxed), BUDGET);
    }
    for (uint tile = 0; tile < (p.n + 255) / 256; tile++) {
        uint k = tile * 256 + lane;
        device uint *d = k < p.n ? (device uint *)e[k].dest : nullptr;
        costs[lane] = k < p.n ? clamped((device const uint *)e[k].args, d, e[k].kind, p.widest) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            for (uint i = 0; i < 256; i++) {
                if (costs[i] > left) {
                    costs[i] = PAST;
                    left = 0;
                } else {
                    left -= costs[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (k < p.n && costs[lane] == PAST) {
            d[0] = 0;
            if (e[k].kind >= 2) {
                d[1] = 0;
                d[2] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        atomic_store_explicit(budget, BUDGET - left, memory_order_relaxed);
    }
}
"#;

/// An entry of a run (`victory_clamp_indirect_run`'s `Entry`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Entry {
    pub args: u64,
    pub dest: u64,
    pub kind: u32,
    pub pad: u32,
}

/// A run's parameters (`Run`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Run {
    pub n: u32,
    pub widest: u32,
}

/// Kernel `name` of Metal source `source`, compiled by Metal at run time.
pub fn compile(device: &ProtocolObject<dyn MTLDevice>, source: &str, name: &str) -> Result<Pipeline, String> {
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let f = lib
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| format!("no kernel {name}"))?;
    device
        .newComputePipelineStateWithFunction_error(&f)
        .map_err(|e| e.localizedDescription().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLResourceOptions, MTLSize,
    };
    use std::ptr::NonNull;

    /// Runs the clamp over `records` (words) with `p`, the count `count`
    /// and a budget already spent of `spent`; the clamped words and the
    /// budget after.
    fn clamp(words: &[u32], p: Params, count: u32, spent: u32) -> Option<(Vec<u32>, u32)> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice()?;
        let pipeline = compile(&device, CLAMP, "victory_clamp_indirect").unwrap();
        let shared = MTLResourceOptions::StorageModeShared;
        let buf = |w: &[u32]| unsafe {
            device
                .newBufferWithBytes_length_options(
                    NonNull::new(w.as_ptr() as *mut _).unwrap(),
                    4 * w.len().max(1),
                    shared,
                )
                .unwrap()
        };
        let (args, dest) = (buf(words), buf(&vec![0xdead_beef; words.len()]));
        let (budget, count) = (buf(&[spent]), buf(&[count]));
        let queue = device.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        unsafe {
            for (i, b) in [&args, &dest, &budget, &count].iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            enc.setBytes_length_atIndex(NonNull::from(&p).cast(), std::mem::size_of::<Params>(), 4);
        }
        let one = |n| MTLSize { width: n, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one(1), one(64));
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let read = |b: &Retained<ProtocolObject<dyn MTLBuffer>>, n: usize| {
            // SAFETY: shared memory the GPU is done with.
            unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const u32, n) }.to_vec()
        };
        Some((read(&dest, words.len()), read(&budget, 1)[0]))
    }

    #[test]
    fn draws_dispatches_and_counts() {
        let p = |kind, stride, records, counted| Params { kind, stride, records, counted, widest: 1 << 20 };
        // Draws, 16 bytes apart: a sane one, a garbage one, one past the count.
        let words = [3, 2, 7, 1, u32::MAX, u32::MAX, 0, 0, 9, 9, 9, 9];
        let Some((d, budget)) = clamp(&words, p(0, 16, 3, 1), 2, 0) else {
            return;
        };
        assert_eq!(&d[0..4], &[3, 2, 7, 1]);
        assert_eq!(&d[4..6], &[1 << 24, (1 << 26) >> 24]);
        assert_eq!(d[8], 0, "past the count");
        assert_eq!(budget, 6 + (1 << 26));
        // Indexed draws, 24 bytes apart (a word of padding left alone).
        let words = [4, 1, 2, 3, 5, 77, 6, 2, 0, 0, 0, 77];
        let (d, _) = clamp(&words, p(1, 24, 2, 0), 0, 0).unwrap();
        assert_eq!(&d[0..5], &[4, 1, 2, 3, 5]);
        assert_eq!(&d[6..11], &[6, 2, 0, 0, 0]);
        assert_eq!((d[5], d[11]), (0xdead_beef, 0xdead_beef));
        // Dispatches: too many groups in all run none; past the budget too.
        let words = [8, 2, 1, 1 << 20, 2, 1, 4, 4, 4];
        let (d, budget) = clamp(&words, p(2, 12, 3, 0), 0, (1 << 27) - 64 * 16 - 64).unwrap();
        assert_eq!(&d[0..3], &[8, 2, 1]);
        assert_eq!(&d[3..6], &[0, 0, 0]);
        assert_eq!(&d[6..9], &[0, 0, 0], "past the budget");
        assert_eq!(budget, 1 << 27);
        // Mesh dispatches are one-dimensional.
        let (d, _) = clamp(&[70000, 3, 3], p(3, 12, 1, 0), 0, 0).unwrap();
        assert_eq!(d, [65535, 1, 1]);
        // 200 records, count 130: three tiles, the last records empty.
        let words: Vec<u32> = (0..200).flat_map(|_| [1, 1, 1]).collect();
        let (d, budget) = clamp(&words, p(2, 12, 200, 1), 130, 0).unwrap();
        assert_eq!(d.chunks(3).filter(|g| g == &[1, 1, 1]).count(), 130);
        assert!(d[390..].iter().all(|&w| w == 0));
        assert_eq!(budget, 130 * 64);
    }

    /// A run of 300 one-record calls of every kind in one kernel, through
    /// GPU addresses: each clamped as alone, the budget charged in order.
    #[test]
    fn a_run_of_calls() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let pipeline = compile(&device, CLAMP, "victory_clamp_indirect_run").unwrap();
        let shared = MTLResourceOptions::StorageModeShared;
        let n = 300usize;
        // Records of 5 words, kinds in turn.
        let words: Vec<u32> = (0..n)
            .flat_map(|k| if k % 2 == 0 { [2, 3, 1, 0, 0] } else { [100, 1, 1, 0, 0] })
            .collect();
        let buf = |w: &[u32]| unsafe {
            device
                .newBufferWithBytes_length_options(NonNull::new(w.as_ptr() as *mut _).unwrap(), 4 * w.len(), shared)
                .unwrap()
        };
        let (args, dest, budget) = (buf(&words), buf(&vec![7; words.len()]), buf(&[0]));
        let entries: Vec<Entry> = (0..n)
            .map(|k| Entry {
                args: args.gpuAddress() + 20 * k as u64,
                dest: dest.gpuAddress() + 20 * k as u64,
                kind: [0, 1, 2, 3][k % 4],
                pad: 0,
            })
            .collect();
        let table = unsafe {
            device
                .newBufferWithBytes_length_options(
                    NonNull::new(entries.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(entries.as_slice()),
                    shared,
                )
                .unwrap()
        };
        let queue = device.newCommandQueue().unwrap();
        let cb = queue.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        let run = Run { n: n as u32, widest: 1 << 20 };
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&table), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&budget), 0, 2);
            enc.setBytes_length_atIndex(NonNull::from(&run).cast(), std::mem::size_of::<Run>(), 4);
        }
        use objc2_metal::MTLResourceUsage;
        for b in [&args, &dest] {
            enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        let one = |n| MTLSize { width: n, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one(1), one(256));
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        // SAFETY: shared memory the GPU is done with.
        let d = unsafe { std::slice::from_raw_parts(dest.contents().as_ptr() as *const u32, words.len()) };
        for k in 0..n {
            let r = &d[5 * k..5 * k + 5];
            let want: &[u32] = match k % 4 {
                0 => &[2, 3, 1, 0, 7],
                1 => &[100, 1, 1, 0, 0],
                2 => &[2, 3, 1, 7, 7],
                _ => &[100, 1, 1, 7, 7],
            };
            assert_eq!(r, want, "entry {k}");
        }
        let spent = unsafe { *(budget.contents().as_ptr() as *const u32) } as u64;
        // Per four entries: 6 vertex instances, 100 indices, 6 groups of 64, 100 of 128.
        assert_eq!(spent, 75 * (6 + 100 + 6 * 64 + 100 * 128));
    }
}
