//! Residency of the textures shaders reach through heap entries
//! (`VICTORY_METAL_TEXTURE_RESIDENCY=1`, off by default).
//!
//! A converted shader reads a texture through the `gpuResourceID` in a
//! descriptor table entry, which Metal does not follow: the texture has to
//! be resident by other means. `Cmd::UseTextures` declares the ones a table
//! names (`useResource`, per draw), but a shader that indexes the heap
//! itself (bindless) reads textures no table names. Declaring every texture
//! the heap holds to each encoder costs the CPU time of one call per texture
//! per pass (measured by `tests::cost_of_residency_per_pass`: thousands of
//! textures make a pass cost milliseconds), so instead one `MTLResidencySet`
//! of all the textures the bridge keeps is attached to the native queue once:
//! a texture is added when the bridge keeps it ([`crate::identity`], the
//! bridge's own textures) and removed when the PE side lets it go, the
//! changes are applied in one commit before the next command buffer is
//! committed ([`flush`]), and no pass pays anything.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSObjectProtocol;
use objc2_metal::{
    MTLAllocation, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
    MTLTexture,
};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type ResidencySet = Retained<ProtocolObject<dyn MTLResidencySet>>;

/// Whether the switch is on (`VICTORY_METAL_TEXTURE_RESIDENCY=1`).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_TEXTURE_RESIDENCY").is_ok_and(|v| v == "1"))
}

/// A residency set of textures with its uncommitted changes counted.
pub struct Set {
    set: ResidencySet,
    /// Adds and removes since the last commit.
    pending: usize,
}

// SAFETY: Metal objects may be used from any thread; the set is only
// touched with its lock held.
unsafe impl Send for Set {}

/// What a set was asked: adds, removes, commits made.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Nanoseconds the commits took.
static COMMIT_NS: AtomicU64 = AtomicU64::new(0);

impl Set {
    /// A set on `device` that expects about `capacity` textures, or `None`
    /// where Metal has none (before macOS 15) or refuses it.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, capacity: usize) -> Option<Set> {
        use objc2::sel;
        if !device.respondsToSelector(sel!(newResidencySetWithDescriptor:error:)) {
            return None;
        }
        let d = MTLResidencySetDescriptor::new();
        // SAFETY: a plain count.
        unsafe { d.setInitialCapacity(capacity) };
        device
            .newResidencySetWithDescriptor_error(&d)
            .ok()
            .map(|set| Set { set, pending: 0 })
    }

    /// The set's textures follow the queue's command buffers from now on.
    pub fn attach(&self, queue: &ProtocolObject<dyn MTLCommandQueue>) {
        queue.addResidencySet(&self.set);
    }

    /// Adds `t`, leaving it uncommitted.
    pub fn add(&mut self, t: &Texture) {
        self.set
            .addAllocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&**t));
        self.pending += 1;
        COUNTS[0].fetch_add(1, Relaxed);
    }

    /// Adds all of `textures` in one call, leaving them uncommitted.
    pub fn add_all(&mut self, textures: &[Texture]) {
        if textures.is_empty() {
            return;
        }
        let mut raw: Vec<std::ptr::NonNull<ProtocolObject<dyn MTLAllocation>>> = textures
            .iter()
            .map(|t| std::ptr::NonNull::from(ProtocolObject::<dyn MTLAllocation>::from_ref(&**t)))
            .collect();
        // SAFETY: `raw` holds `len` live allocations (the textures are kept
        // by the caller until the call returns).
        unsafe {
            self.set
                .addAllocations_count(std::ptr::NonNull::new(raw.as_mut_ptr()).unwrap(), raw.len())
        };
        self.pending += raw.len();
        COUNTS[0].fetch_add(raw.len() as u64, Relaxed);
    }

    /// Marks `t` for removal on the next commit.
    pub fn remove(&mut self, t: &Texture) {
        self.set
            .removeAllocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&**t));
        self.pending += 1;
        COUNTS[1].fetch_add(1, Relaxed);
    }

    /// Applies the adds and removes since the last commit; whether there
    /// were any.
    pub fn commit(&mut self) -> bool {
        if self.pending == 0 {
            return false;
        }
        let start = std::time::Instant::now();
        self.set.commit();
        COMMIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[2].fetch_add(1, Relaxed);
        self.pending = 0;
        true
    }

    /// Textures in the set (committed or not).
    pub fn len(&self) -> usize {
        self.set.allocationCount()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The set's memory footprint at its last commit, in bytes.
    pub fn allocated_size(&self) -> u64 {
        self.set.allocatedSize()
    }
}

/// The queue's set, once [`attach`] made it.
static SET: Mutex<Option<Set>> = Mutex::new(None);
/// Whether the set has changes no commit applied yet, and when the last
/// commit of [`flush_idle`] was (milliseconds since the first call).
static PENDING: AtomicBool = AtomicBool::new(false);
static LAST_IDLE_MS: AtomicU64 = AtomicU64::new(0);
/// How long the serving thread leaves changes uncommitted while it has
/// nothing else to do ([`flush_idle`]).
const IDLE_COMMIT_MS: u64 = 100;

/// Makes the native queue's set (when the switch is on and Metal has
/// residency sets), attaches it, and adds the textures `kept` names: those
/// the bridge holds already. The set is published first, so a texture kept
/// while `kept` runs is added by its keeper or found by `kept`, one of the
/// two (the set holds each allocation once). Whether textures are kept
/// resident from now on.
pub fn attach(
    device: &ProtocolObject<dyn MTLDevice>,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    kept: impl FnOnce() -> Vec<Texture>,
) -> bool {
    if !enabled() {
        return false;
    }
    let Some(set) = Set::new(device, 4096) else {
        eprintln!(
            "victory-metal: VICTORY_METAL_TEXTURE_RESIDENCY=1 but this Metal has no residency sets"
        );
        return false;
    };
    set.attach(queue);
    *SET.lock().unwrap_or_else(|e| e.into_inner()) = Some(set);
    PENDING.store(true, Relaxed);
    let kept = kept();
    let mut guard = SET.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = guard.as_mut() {
        set.add_all(&kept);
        set.commit();
        eprintln!(
            "victory-metal: texture residency set attached, {} textures so far",
            set.len()
        );
    }
    true
}

/// Whether the queue's set holds `t` (committed or not): `None` while there
/// is no set.
pub fn holds(t: &Texture) -> Option<bool> {
    SET.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|s| {
            s.set
                .containsAllocation(ProtocolObject::<dyn MTLAllocation>::from_ref(&**t))
        })
}

/// The bridge keeps `t` now: a texture shaders may reach through a heap.
pub fn add(t: &Texture) {
    if let Some(set) = SET.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.add(t);
        PENDING.store(true, Relaxed);
    }
}

/// The bridge lets go of `t`.
pub fn remove(t: &Texture) {
    if let Some(set) = SET.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(t);
        PENDING.store(true, Relaxed);
    }
}

/// Applies the changes made since the last call: before a command buffer is
/// committed, so its textures are the set's at that point.
pub fn flush() {
    if !PENDING.swap(false, Relaxed) {
        return;
    }
    if let Some(set) = SET.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.commit();
    }
}

/// [`flush`] for the serving thread's idle moments: changes older than
/// [`IDLE_COMMIT_MS`] are applied while nothing is committed, so a command
/// buffer's commit finds a small batch (or none) and the commit's cost shows
/// in [`report`] even in a run that commits no command buffers.
pub fn flush_idle() {
    if !PENDING.load(Relaxed) {
        return;
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    if now.saturating_sub(LAST_IDLE_MS.load(Relaxed)) >= IDLE_COMMIT_MS {
        LAST_IDLE_MS.store(now, Relaxed);
        flush();
    }
}

/// The set's counts for a log line: textures in it, bytes, adds, removes,
/// commits and the commits' time in milliseconds.
pub fn report() -> Option<String> {
    let guard = SET.lock().unwrap_or_else(|e| e.into_inner());
    let set = guard.as_ref()?;
    Some(format!(
        "texture residency set: {} textures, {} MiB at the last commit; {} added, {} removed, {} commits in {:.1} ms",
        set.len(),
        set.allocated_size() >> 20,
        COUNTS[0].load(Relaxed),
        COUNTS[1].load(Relaxed),
        COUNTS[2].load(Relaxed),
        COMMIT_NS.load(Relaxed) as f64 / 1e6
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
        MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor, MTLHeapType, MTLLibrary, MTLOrigin,
        MTLPixelFormat, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize, MTLStorageMode,
        MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
    };

    /// A kernel that reads a texel of heap entries chosen by an index array,
    /// as a converted shader reads the textures of a heap it indexes itself:
    /// only the entry's `gpuResourceID` names the texture.
    const SOURCE: &str = "
        #include <metal_stdlib>
        using namespace metal;
        struct Entry { ulong va; texture2d<float> tex; ulong meta; };
        kernel void read_heap(device const Entry *heap [[buffer(0)]],
                              device const uint *index [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
            out[i] = heap[index[i]].tex.read(uint2(1, 2)).x;
        }";

    /// A texture's red byte: distinct for neighbours, never 0.
    fn red(i: usize) -> u8 {
        (i % 250 + 1) as u8
    }

    fn descriptor() -> Retained<MTLTextureDescriptor> {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type2D);
        d.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: plain sizes.
        unsafe {
            d.setWidth(4);
            d.setHeight(4);
        }
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView);
        d
    }

    /// `n` private 4x4 RGBA8 textures, texture `i` filled with `red(i)`
    /// through a blit (D3DMetal's textures are private and filled by the
    /// GPU too).
    fn textures(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        n: usize,
    ) -> Vec<Texture> {
        let out: Vec<Texture> = (0..n)
            .map(|_| device.newTextureWithDescriptor(&descriptor()).unwrap())
            .collect();
        fill(device, queue, &out);
        out
    }

    /// `n` such textures placed in a heap of their own (D3DMetal makes some
    /// of its textures that way), and the heap.
    fn placed_textures(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        n: usize,
    ) -> (Vec<Texture>, Retained<ProtocolObject<dyn MTLHeap>>) {
        let d = descriptor();
        let sa = device.heapTextureSizeAndAlignWithDescriptor(&d);
        let stride = sa
            .size
            .next_multiple_of(sa.align)
            .next_multiple_of(16 << 10);
        let hd = MTLHeapDescriptor::new();
        hd.setSize(stride * n);
        hd.setType(MTLHeapType::Placement);
        hd.setStorageMode(MTLStorageMode::Private);
        hd.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        d.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let heap = device.newHeapWithDescriptor(&hd).unwrap();
        // SAFETY: offsets inside the heap, a multiple of the alignment apart.
        let out: Vec<Texture> = (0..n)
            .map(|i| unsafe { heap.newTextureWithDescriptor_offset(&d, i * stride) }.unwrap())
            .collect();
        fill(device, queue, &out);
        (out, heap)
    }

    /// Fills texture `i` of `ts` with `red(i)`.
    fn fill(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        ts: &[Texture],
    ) {
        // One staging slot of 64 bytes per distinct value, reused.
        let source = device
            .newBufferWithLength_options(64 * 250, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: a shared buffer of 250 slots, no pass uses it yet.
        let slots = unsafe {
            std::slice::from_raw_parts_mut(source.contents().as_ptr() as *mut u8, 64 * 250)
        };
        for (slot, chunk) in slots.chunks_exact_mut(64).enumerate() {
            for px in chunk.chunks_exact_mut(4) {
                px.copy_from_slice(&[red(slot), 0, 0, 255]);
            }
        }
        let cb = queue.commandBuffer().unwrap();
        let blit = cb.blitCommandEncoder().unwrap();
        for (i, t) in ts.iter().enumerate() {
            // SAFETY: live objects; 64 bytes inside the staging buffer.
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &source,
                    (i % 250) * 64,
                    16,
                    64,
                    MTLSize { width: 4, height: 4, depth: 1 },
                    t,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// The heap of `IRDescriptorTableEntry`s naming `textures`.
    fn heap_of(
        device: &ProtocolObject<dyn MTLDevice>,
        textures: &[Texture],
    ) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        let heap = device
            .newBufferWithLength_options(textures.len() * 24, MTLResourceOptions::StorageModeShared)
            .unwrap();
        for (i, t) in textures.iter().enumerate() {
            // SAFETY: entry `i` of the shared memory, no pass uses it yet.
            unsafe {
                (heap.contents().as_ptr() as *mut [u64; 3]).add(i).write([
                    0,
                    t.gpuResourceID().to_raw(),
                    0,
                ])
            };
        }
        heap
    }

    /// A deterministic shuffle of `0..n` (the kernel's indices).
    fn shuffled(n: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (0..n as u32).collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for i in (1..n).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            v.swap(i, (state >> 33) as usize % (i + 1));
        }
        v
    }

    struct Rig {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    fn rig() -> Option<Rig> {
        let device = MTLCreateSystemDefaultDevice()?;
        let queue = device.newCommandQueue()?;
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None)
            .unwrap();
        let f = library
            .newFunctionWithName(&NSString::from_str("read_heap"))
            .unwrap();
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&f)
            .unwrap();
        Some(Rig {
            device,
            queue,
            pipeline,
        })
    }

    type Raw = Vec<std::ptr::NonNull<ProtocolObject<dyn MTLResource>>>;

    fn raw_of(textures: &[Texture]) -> Raw {
        textures
            .iter()
            .map(|t| std::ptr::NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&**t)))
            .collect()
    }

    /// `useResources` of all `raw` in `enc`, in batches.
    fn use_all(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, raw: &Raw) {
        for batch in raw.chunks(1024) {
            // SAFETY: live textures; `batch` is a valid array of its length.
            unsafe {
                enc.useResources_count_usage(
                    std::ptr::NonNull::new(batch.as_ptr() as *mut _).unwrap(),
                    batch.len(),
                    MTLResourceUsage::Read,
                );
            }
        }
    }

    /// One dispatch of one thread per index, reading those entries of `heap`
    /// (every texture declared in the encoder when `each`); what it read.
    fn read(
        rig: &Rig,
        heap: &ProtocolObject<dyn MTLBuffer>,
        raw: &Raw,
        index: &[u32],
        each: bool,
    ) -> Vec<f32> {
        let n = index.len();
        let idx = rig
            .device
            .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let out = rig
            .device
            .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
            .unwrap();
        // SAFETY: shared buffers of `n` words.
        unsafe {
            std::ptr::copy_nonoverlapping(index.as_ptr(), idx.contents().as_ptr() as *mut u32, n);
            std::ptr::write_bytes(out.contents().as_ptr() as *mut u8, 0xff, n * 4);
        }
        let cb = rig.queue.commandBuffer().unwrap();
        let enc = cb.computeCommandEncoder().unwrap();
        if each {
            use_all(&enc, raw);
        }
        enc.setComputePipelineState(&rig.pipeline);
        // SAFETY: live buffers.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(heap), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&idx), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 2);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: n,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 64.min(n),
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        // SAFETY: shared memory the GPU is done with.
        unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, n) }.to_vec()
    }

    /// How many of `read`'s values are not what the textures of `index` hold.
    fn wrong(read: &[f32], index: &[u32]) -> usize {
        read.iter()
            .zip(index)
            .filter(|&(&got, &i)| (got - f32::from(red(i as usize)) / 255.0).abs() > 1e-6)
            .count()
    }

    /// Textures reached only through heap entries are read right when the
    /// queue's set holds them, and when the encoder declares each of them.
    #[test]
    fn textures_the_set_holds_are_read_through_heap_entries() {
        let Some(rig) = rig() else { return };
        let Some(mut set) = Set::new(&rig.device, 512) else {
            return;
        };
        set.attach(&rig.queue);
        let ts = textures(&rig.device, &rig.queue, 512);
        let heap = heap_of(&rig.device, &ts);
        let raw = raw_of(&ts);
        let index = shuffled(ts.len());
        set.add_all(&ts);
        assert_eq!(set.len(), 512);
        assert!(set.commit());
        assert!(!set.commit(), "nothing new to apply");
        for each in [false, true] {
            let got = read(&rig, &heap, &raw, &index, each);
            assert_eq!(wrong(&got, &index), 0, "each: {each}");
        }
        // Removing them applies on the next commit, and the set empties.
        for t in &ts {
            set.remove(t);
        }
        assert!(set.commit());
        assert_eq!(set.len(), 0);
    }

    /// What the bridge keeps goes into the queue's set and out of it: a
    /// view made for the PE side (`identity::make_view`) joins, the PE
    /// side's word that it is gone (`identity::forget`) removes it, a
    /// texture buffer view is never in it, and a flush applies the changes.
    /// The only test that turns the switch on (it is read once per process).
    #[test]
    fn the_bridge_keeps_its_textures_in_the_set() {
        let Some(rig) = rig() else { return };
        // SAFETY: this test is the only reader and writer of the variable
        // before `enabled` reads it, and no other thread reads the
        // environment meanwhile.
        unsafe { std::env::set_var("VICTORY_METAL_TEXTURE_RESIDENCY", "1") };
        assert!(enabled());
        let base = textures(&rig.device, &rig.queue, 1).remove(0);
        // One kept before the set exists, found when it starts.
        let v = |id: u32| victory_metal_proto::TextureView {
            view: id,
            texture: 1,
            texture_type: 2,
            first_mip: 0,
            mips: 1,
            first_slice: 0,
            slices: 1,
        };
        assert_ne!(
            crate::identity::make_view(Some(base.clone()), &v(7_200_001)),
            0
        );
        let first = crate::identity::texture(7_200_001).unwrap();
        assert_eq!(holds(&first), None);
        assert!(attach(
            &rig.device,
            &rig.queue,
            crate::identity::resident_textures
        ));
        assert_eq!(holds(&first), Some(true));
        // One kept after.
        assert_ne!(
            crate::identity::make_view(Some(base.clone()), &v(7_200_002)),
            0
        );
        let second = crate::identity::texture(7_200_002).unwrap();
        assert_eq!(holds(&second), Some(true));
        flush();
        crate::identity::forget(7_200_001);
        assert_eq!(holds(&first), Some(false));
        assert_eq!(holds(&second), Some(true));
        flush();
        crate::identity::forget(7_200_002);
        flush();
        assert_eq!(holds(&second), Some(false));
        // A view the PE side forgets twice, or never made: nothing to remove.
        crate::identity::forget(7_200_002);
        flush();
        assert!(report().unwrap().contains("textures"));
    }

    /// Textures placed in a heap (some of D3DMetal's are): read with nothing
    /// declared, with a set holding only the textures, and with one holding
    /// only their heap. Prints what it finds (`--nocapture`); asserts the
    /// reads are right when the set holds the textures, which is what the
    /// bridge adds.
    #[test]
    fn placed_textures_are_read_through_heap_entries() {
        let Some(rig) = rig() else { return };
        let (ts, heap) = placed_textures(&rig.device, &rig.queue, 256);
        let entries = heap_of(&rig.device, &ts);
        let raw = raw_of(&ts);
        let index = shuffled(ts.len());
        let nothing = wrong(&read(&rig, &entries, &raw, &index, false), &index);
        let Some(mut set) = Set::new(&rig.device, 256) else {
            return;
        };
        set.attach(&rig.queue);
        set.add_all(&ts);
        set.commit();
        let textures_only = wrong(&read(&rig, &entries, &raw, &index, false), &index);
        for t in &ts {
            set.remove(t);
        }
        set.commit();
        let heap_alloc = ProtocolObject::<dyn MTLAllocation>::from_ref(&*heap);
        set.set.addAllocation(heap_alloc);
        set.set.commit();
        let heap_only = wrong(&read(&rig, &entries, &raw, &index, false), &index);
        eprintln!(
            "residency: 256 placed textures read through entries, wrong of 256: nothing declared {nothing}, set of the textures {textures_only}, set of their heap {heap_only}"
        );
        assert_eq!(textures_only, 0);
    }

    /// Texture views of kept textures: a view's `gpuResourceID` read while
    /// only its base is in the set, and the other way round, and what the
    /// set counts. Prints what it finds (`--nocapture`); asserts that the
    /// reads are right whichever of the two the set holds.
    #[test]
    fn a_view_is_read_through_its_base_or_by_itself() {
        let Some(rig) = rig() else { return };
        let Some(mut set) = Set::new(&rig.device, 64) else {
            return;
        };
        set.attach(&rig.queue);
        let bases = textures(&rig.device, &rig.queue, 64);
        let views: Vec<Texture> = bases
            .iter()
            .map(|t| {
                t.newTextureViewWithPixelFormat(MTLPixelFormat::RGBA8Unorm_sRGB)
                    .unwrap()
            })
            .collect();
        let heap = heap_of(&rig.device, &views);
        let index = shuffled(views.len());
        let raw = raw_of(&views);
        // The kernel reads the red channel, which sRGB decoding changes, so
        // compare with the decoded value.
        let srgb = |b: u8| {
            let c = f32::from(b) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        let check = |got: &[f32]| {
            got.iter()
                .zip(&index)
                .filter(|&(&g, &i)| (g - srgb(red(i as usize))).abs() > 2e-3)
                .count()
        };
        set.add_all(&bases);
        set.commit();
        let only_bases = check(&read(&rig, &heap, &raw, &index, false));
        for t in &bases {
            set.remove(t);
        }
        set.add_all(&views);
        set.commit();
        let only_views = check(&read(&rig, &heap, &raw, &index, false));
        eprintln!(
            "residency: 64 views read through a set holding only their bases: {only_bases} wrong; only the views: {only_views} wrong; set holds {} allocations, {} bytes",
            set.len(),
            set.allocated_size()
        );
        assert_eq!((only_bases, only_views), (0, 0));
    }

    /// The cost of the three ways to make a heap's textures resident, by
    /// the number of textures: the CPU time a pass takes to encode, the time
    /// to commit and finish a command buffer of such passes, and the set's
    /// own costs (making it, adding, removing). Run with
    /// `cargo test -p victory-metal-host --release --target x86_64-apple-darwin -- --ignored --nocapture cost_of_residency_per_pass`.
    #[test]
    #[ignore = "a measurement: prints a table"]
    fn cost_of_residency_per_pass() {
        use objc2_metal::{
            MTLLoadAction, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderStages,
            MTLStoreAction,
        };
        use std::time::Instant;
        const PASSES: usize = 64;
        let Some(rig) = rig() else { return };
        let one = shuffled(64);
        eprintln!(
            "textures | mode | encode per compute pass | encode per render pass | commit+finish per pass | set: build+add+commit, then +64 / -64 and commit"
        );
        for n in [256usize, 1024, 4096, 16384] {
            let ts = textures(&rig.device, &rig.queue, n);
            let heap = heap_of(&rig.device, &ts);
            let raw = raw_of(&ts);
            let idx = rig
                .device
                .newBufferWithLength_options(64 * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            let out = rig
                .device
                .newBufferWithLength_options(64 * 4, MTLResourceOptions::StorageModeShared)
                .unwrap();
            // SAFETY: a shared buffer of 64 words.
            unsafe {
                std::ptr::copy_nonoverlapping(one.as_ptr(), idx.contents().as_ptr() as *mut u32, 64)
            };
            let target = {
                let d = MTLTextureDescriptor::new();
                d.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
                // SAFETY: plain sizes.
                unsafe {
                    d.setWidth(4);
                    d.setHeight(4);
                }
                d.setStorageMode(MTLStorageMode::Private);
                d.setUsage(MTLTextureUsage::RenderTarget);
                rig.device.newTextureWithDescriptor(&d).unwrap()
            };
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: attachment 0 exists.
            let a = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            a.setTexture(Some(&target));
            a.setLoadAction(MTLLoadAction::DontCare);
            a.setStoreAction(MTLStoreAction::DontCare);
            // `Set` of the textures, on a queue of its own.
            let queue = rig.device.newCommandQueue().unwrap();
            let built = Instant::now();
            let mut set = Set::new(&rig.device, n).unwrap();
            set.add_all(&ts);
            set.commit();
            set.attach(&queue);
            let build_ms = built.elapsed().as_secs_f64() * 1e3;
            let extra = textures(&rig.device, &rig.queue, 64);
            let t = Instant::now();
            set.add_all(&extra);
            set.commit();
            let add_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            for e in &extra {
                set.remove(e);
            }
            set.commit();
            let remove_ms = t.elapsed().as_secs_f64() * 1e3;
            for (mode, queue) in [
                ("nothing", &rig.queue),
                ("each", &rig.queue),
                ("set", &queue),
            ] {
                let cb = queue.commandBuffer().unwrap();
                let compute = Instant::now();
                for _ in 0..PASSES {
                    let enc = cb.computeCommandEncoder().unwrap();
                    if mode == "each" {
                        use_all(&enc, &raw);
                    }
                    enc.setComputePipelineState(&rig.pipeline);
                    // SAFETY: live buffers.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&heap), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(&idx), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(&out), 0, 2);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc.endEncoding();
                }
                let compute_us = compute.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
                let finish = Instant::now();
                cb.commit();
                cb.waitUntilCompleted();
                let compute_finish_us = finish.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
                // SAFETY: shared memory the GPU is done with.
                let read = unsafe {
                    std::slice::from_raw_parts(out.contents().as_ptr() as *const f32, 64)
                };
                let bad = wrong(read, &one);
                // SAFETY: as above.
                unsafe { std::ptr::write_bytes(out.contents().as_ptr() as *mut u8, 0xff, 64 * 4) };
                let cb = queue.commandBuffer().unwrap();
                let render = Instant::now();
                for _ in 0..PASSES {
                    let enc = cb.renderCommandEncoderWithDescriptor(&pass).unwrap();
                    if mode == "each" {
                        for batch in raw.chunks(1024) {
                            // SAFETY: live textures; a valid array.
                            unsafe {
                                enc.useResources_count_usage_stages(
                                    std::ptr::NonNull::new(batch.as_ptr() as *mut _).unwrap(),
                                    batch.len(),
                                    MTLResourceUsage::Read,
                                    MTLRenderStages::Vertex | MTLRenderStages::Fragment,
                                );
                            }
                        }
                    }
                    enc.endEncoding();
                }
                let render_us = render.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
                let finish = Instant::now();
                cb.commit();
                cb.waitUntilCompleted();
                let render_finish_us = finish.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
                // One pass a command buffer, committed and waited for one at a time.
                let single = Instant::now();
                for _ in 0..PASSES {
                    let cb = queue.commandBuffer().unwrap();
                    let enc = cb.computeCommandEncoder().unwrap();
                    if mode == "each" {
                        use_all(&enc, &raw);
                    }
                    enc.setComputePipelineState(&rig.pipeline);
                    // SAFETY: live buffers.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&heap), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(&idx), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(&out), 0, 2);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 64,
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                }
                let single_us = single.elapsed().as_secs_f64() * 1e6 / PASSES as f64;
                let tail = if mode == "set" {
                    format!(
                        "{build_ms:.1} ms, +64 {add_ms:.2} ms, -64 {remove_ms:.2} ms, {} MiB",
                        set.allocated_size() >> 20
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "{n:>6} | {mode:<7} | {compute_us:>8.1} us | {render_us:>8.1} us | compute {compute_finish_us:>7.1} us, render {render_finish_us:>7.1} us | one pass a cb {single_us:>7.1} us | {bad} of 64 reads wrong | {tail}"
                );
            }
        }
    }
}
