//! mac: `VICTORY_ALPHA_LIGHT=0|<scale>` (off when unset): the ray-traced
//! alpha light volume cleared or scaled after the program that writes it
//! last in a frame.
//!
//! The title lights its see-through surfaces and its fog from a 32x16x64
//! R11G11B10_FLOAT volume of ray-traced radiance (`CS_ShadeAlpha`, filtered
//! by `CS_VarianceFilterAlpha` and written again by `CS_SpatialFilterAlpha`).
//! With the BVH never built every ray misses and takes the sky probe, so
//! indoor froxels hold open-sky light and the fog lays a bright veil over
//! rooms. In a replay of capture-8 with the volume zeroed the room's
//! darkest 1 %/5 % went from 33/38 to 8/10; glass, hair and the plastic
//! holder looked right (`notes/picture-next.md`, "Fog indirect input").
//! Leaving the writers out is not enough: the volume then keeps an earlier
//! frame's light.
//!
//! With the switch on, right after each dispatch of `CS_SpatialFilterAlpha`
//! (direct or indirect) a pass of ours clears the volume it wrote (`0`) or
//! multiplies every texel by `<scale>` (`0.25`), through a 32-bit integer
//! view of its host texture (`crate::alpha_light_set::SOURCE`). The volume
//! is found as `crate::ambient` finds its images: the place the program's
//! used-resource list names (`alpha_light_set::VOLUME`), viewed through the
//! table the title bound. A texture that is not a 3-D R11G11B10_FLOAT one
//! with such a view is left alone (said once).
//!
//! shortcut: stands in for rays that hit; the real fix is the BVH builder
//! (`notes/rt-builder.md`). Alpha surfaces lose the volume's ambient light
//! (all of it with `0`).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::alpha_light_set as set;
use crate::host::{Host, HostList, host};
use crate::object::This;

pub(crate) use set::VOLUME;

const NAME: &str = "VICTORY_ALPHA_LIGHT";

/// The mode asked for, read once; `None` is off.
pub(crate) fn mode() -> Option<set::Mode> {
    static MODE: OnceLock<Option<set::Mode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(NAME).ok();
        let (mode, understood) = set::mode(value.as_deref());
        if !understood {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                "{NAME} takes 0 (clear) or a scale above 0 (0.25): the volume is left alone"
            );
        }
        mode
    })
}

/// Says what is on, once, when the host device is ready.
pub(crate) fn announce() {
    if let Some(mode) = mode() {
        tracing::info!("{}", set::start_line(mode));
    }
}

/// The containers seen so far of the program the pass follows, by their
/// hash as logged (one, or a handful).
static FOLLOWED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The title passed the shader container `container` of `stage` for the
/// first time, `hash` as logged: remembered if it is the program the pass
/// follows. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if mode().is_none() || !set::follows(stage, container) {
        return;
    }
    tracing::info!(hash, "{NAME}: the volume is cleared or scaled after this program (CS_SpatialFilterAlpha)");
    FOLLOWED.lock().unwrap_or_else(|e| e.into_inner()).push(hash.to_owned());
}

/// Whether a title pipeline of the shaders with these hashes is one the
/// pass follows (never while the switch is off).
pub(crate) fn follows<'a>(mut hashes: impl Iterator<Item = &'a str>) -> bool {
    if mode().is_none() {
        return false;
    }
    let followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    !followed.is_empty() && hashes.any(|hash| followed.iter().any(|h| h == hash))
}

/// Views, used in turn: more than the passes of every list in flight (one
/// a frame).
const SLOTS: u32 = 256;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The pass: compiled with the system's compiler (Wine's under Wine), its
/// root signature built here: the constants, then a table of the volume.
fn make(host: &Host) -> windows::core::Result<Pass> {
    use crate::compute::{Param, uav};
    let ranges = [uav(0, 1)];
    let params = [
        Param::Constants { register: 0, count: set::CONSTANTS as u32 },
        Param::Table(&ranges),
    ];
    let (root, pso) = crate::compute::pipeline(set::SOURCE, s!("alpha light"), 0, &params)?;
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // Under Wine on D3DMetal, lists other threads submit while a view heap
    // is made can lose their views (VIctory-macOS issue #31).
    let _quiet = host.quiet();
    // SAFETY: plain creations.
    unsafe {
        let views = host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        Ok(Pass {
            root,
            pso,
            views,
            step: host.device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
        })
    }
}

/// The pass, made on first use; `None` if the host does not take it (said
/// once, with the compiler's messages).
fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        make(host)
            .inspect_err(|e| tracing::warn!(error = %e, "{NAME}: its pass was not made; the volume is left alone"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Clears or scales the volume in the title texture `volume`, in `list`,
/// right after the program that wrote it. Whether it recorded anything
/// (the list's heaps, compute root signature and pipeline are then ours).
pub(crate) fn record(list: &HostList, volume: This) -> bool {
    let Some(mode) = mode() else {
        return false;
    };
    let Some(host) = host() else {
        return false;
    };
    let Some(volume) = crate::resource::host_copy(volume) else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { volume.texture.GetDesc() };
    let viewed_as = |f: DXGI_FORMAT| d.Format == f || volume.castable.contains(&(f.0 as u32));
    static REFUSED: std::sync::Once = std::sync::Once::new();
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
        || !viewed_as(DXGI_FORMAT(set::FORMAT as i32))
        || !(d.Format == DXGI_FORMAT_R32_TYPELESS || viewed_as(DXGI_FORMAT_R32_UINT))
    {
        REFUSED.call_once(|| {
            tracing::warn!(
                format = d.Format.0,
                dimension = d.Dimension.0,
                "{NAME}: the volume is not a 3-D R11G11B10_FLOAT texture a 32-bit integer view can be made of; left alone"
            );
        });
        return false;
    }
    let Some(pass) = pass(host) else {
        return false;
    };
    let size = [d.Width as u32, d.Height, u32::from(d.DepthOrArraySize)];
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!("{}", set::first_line(mode, size, d.Format.0 as u32)));
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    list.keep(&volume.texture);
    let constants = set::constants(mode.scale(), size);
    let l = &list.list;
    uav_barrier(l);
    // SAFETY: an open list; a live texture the list keeps, in the
    // unordered-access state as the program before left it; a view in a
    // slot no list in flight reads.
    unsafe {
        let cpu = pass.views.GetCPUDescriptorHandleForHeapStart();
        let gpu = pass.views.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: size[2] },
            },
        };
        host.device
            .CreateUnorderedAccessView(&volume.texture, None::<&ID3D12Resource>, Some(&view), at);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            },
        );
        l.Dispatch(
            size[0].div_ceil(set::GROUP),
            size[1].div_ceil(set::GROUP),
            size[2].div_ceil(set::GROUP),
        );
    }
    uav_barrier(l);
    true
}

#[cfg(test)]
mod tests {
    /// The pass compiles with the system's compiler and the host takes it.
    #[test]
    fn alpha_light_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        super::make(host).expect("the alpha light pass");
    }
}
