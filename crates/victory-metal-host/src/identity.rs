//! Texture identity (`VICTORY_METAL_TEXTURES=1`, ottco-dev#29 item 1):
//! which `MTLTexture` D3DMetal makes for each host texture, kept as a
//! bridge texture.
//!
//! D3DMetal makes its textures with `newTextureWithDescriptor:` (the spy's
//! hooks see every call), synchronously inside the D3D12 creation. Around
//! each host texture it makes, the PE side opens a key window in the ring
//! header ([`Shared::open_texture_window`]): a key and the D3D12
//! description. The texture made while a window is open, whose descriptor
//! matches that description, belongs to that key: it is kept here under
//! the key as a bridge texture id ([`texture`]), and its `gpuResourceID`
//! goes back through the header for the PE side's descriptors, until the PE
//! side's [`Cmd::ForgetTexture`](victory_metal_proto::Cmd::ForgetTexture)
//! when the host texture goes. A census line counts keys with exactly one
//! matching texture, with several, with only textures that do not match,
//! windows that got none, and textures made outside any window.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::MTLTexture;
use victory_metal_proto::{Shared, TextureDesc};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// A kept texture, and whether it is in the native queue's residency set
/// (`crate::residency`): texture buffer views are not, they live in their
/// buffer's memory.
struct Kept(Texture, bool);

// SAFETY: Metal resources may be used and released from any thread; the
// table only holds and hands out references.
unsafe impl Send for Kept {}

/// The matched textures, by bridge texture id (the window's key).
static TEXTURES: Mutex<Option<HashMap<u32, Kept>>> = Mutex::new(None);
/// Textures kept, and let go of on the PE side's word.
static KEPT: AtomicU64 = AtomicU64::new(0);
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Bridge texture `id`: the `MTLTexture` D3DMetal made for that host
/// texture (or a view of it), while the PE side keeps it.
pub fn texture(id: u32) -> Option<Texture> {
    TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&id)
        .map(|k| k.0.clone())
}

/// Views made, and refused (no such texture, a range or type Metal does
/// not take).
static VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether `MTLTextureType` `from` can be viewed as `to` (Metal's texture
/// view rules; anything else is refused before Metal sees it).
pub fn view_type_ok(from: usize, to: usize) -> bool {
    // 0 1D, 1 1D array, 2 2D, 3 2D array, 4 2D MS, 5 cube, 6 cube array,
    // 7 3D, 8 2D MS array.
    match from {
        0 | 1 => matches!(to, 0 | 1),
        2 => matches!(to, 2 | 3),
        3 | 6 => matches!(to, 2 | 3 | 5 | 6),
        5 => matches!(to, 2 | 3 | 5),
        7 => to == 7,
        4 => to == 4,
        8 => matches!(to, 4 | 8),
        _ => false,
    }
}

/// Slices a texture of `texture_type` with `array` array elements has, for
/// a view's slice range (cubes have six a cube; 3D textures one).
pub fn slices_of(texture_type: usize, array: usize) -> usize {
    match texture_type {
        5 => 6,
        6 => 6 * array,
        7 => 1,
        _ => array,
    }
}

/// Makes bridge texture `v.view`, a view of `base`, bridge texture
/// `v.texture` (found by the caller: a kept title texture, or one of the
/// bridge's own), in its own pixel format; its `gpuResourceID`, 0 if refused.
pub fn make_view(base: Option<Texture>, v: &victory_metal_proto::TextureView) -> u64 {
    use objc2_foundation::NSRange;
    use objc2_metal::MTLTextureType;
    let made = (|| {
        let t = base.clone()?;
        let (from, to) = (t.textureType().0, v.texture_type as usize);
        let (levels, slices) = (t.mipmapLevelCount(), slices_of(from, t.arrayLength()));
        let (first_mip, mips) = (v.first_mip as usize, v.mips as usize);
        let (first_slice, count) = (v.first_slice as usize, v.slices as usize);
        let cube_ok =
            !matches!(to, 5 | 6) || (count > 0 && count % 6 == 0 && (to == 6 || count == 6));
        if !view_type_ok(from, to)
            || !cube_ok
            || mips == 0
            || count == 0
            || first_mip + mips > levels
            || first_slice + count > slices
        {
            return None;
        }
        // SAFETY: the ranges are inside the texture (checked above).
        unsafe {
            t.newTextureViewWithPixelFormat_textureType_levels_slices(
                t.pixelFormat(),
                MTLTextureType(to),
                NSRange::new(first_mip, mips),
                NSRange::new(first_slice, count),
            )
        }
    })();
    let Some(view) = made else {
        if VIEWS[1].fetch_add(1, Relaxed) < 10 {
            eprintln!(
                "victory-metal: texture view refused: {v:?} of {:?}",
                base.map(|t| (
                    t.textureType().0,
                    t.mipmapLevelCount(),
                    t.arrayLength(),
                    t.pixelFormat().0
                ))
            );
        }
        return 0;
    };
    VIEWS[0].fetch_add(1, Relaxed);
    let id = view.gpuResourceID().to_raw();
    keep(v.view, view, true);
    id
}

/// Keeps `texture` as bridge texture `id`, in the residency set if it is
/// one shaders read through heap entries (`resident`).
fn keep(id: u32, texture: Texture, resident: bool) {
    TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .insert(id, Kept(texture.clone(), resident));
    if resident {
        crate::residency::add(&texture);
    }
}

/// The kept textures that belong in the residency set, for the set's start.
pub fn resident_textures() -> Vec<Texture> {
    TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|t| t.values().filter(|k| k.1).map(|k| k.0.clone()).collect())
        .unwrap_or_default()
}

/// What the residency set holds, counted from the kept textures: how many
/// are textures of their own, how many views of one, and the bytes of the
/// textures of their own (a view shares its texture's storage).
fn resident_stats() -> (usize, usize, u64) {
    use objc2_metal::MTLResource;
    let kept = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let (mut own, mut views, mut bytes) = (0, 0, 0u64);
    for k in kept.iter().flat_map(|t| t.values()).filter(|k| k.1) {
        if k.0.parentTexture().is_some() {
            views += 1;
        } else {
            own += 1;
            bytes += k.0.allocatedSize() as u64;
        }
    }
    (own, views, bytes)
}

/// The PE side let go of bridge texture `id`.
pub fn forget(id: u32) {
    let gone = TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|t| t.remove(&id));
    if let Some(Kept(texture, resident)) = gone {
        FORGOTTEN.fetch_add(1, Relaxed);
        if resident {
            crate::residency::remove(&texture);
        }
    }
}

/// Texture buffer views of NoCopy buffers ([`make_buffer_view`]), by the
/// bridge buffer they view, so they go with it ([`forget_buffer_views`]).
static BUFFER_VIEWS: Mutex<Option<HashMap<u32, Vec<u32>>>> = Mutex::new(None);
/// Texture buffer views made, and refused (by `texel` or by Metal).
static BUFFER_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most elements a texture buffer view is asked for; Metal refuses
/// what a device cannot (its limit depends on the pixel format).
const MAX_TEXEL_WIDTH: u64 = 1 << 28;

/// Makes bridge texture `view`, a texture buffer view of `buffer` (the
/// NoCopy buffer of bridge buffer `id`) in `DXGI_FORMAT` `format` showing
/// `elements` elements from byte `offset`, folded to the device's alignment
/// ([`victory_metal_proto::texel::fold`]). The view's `gpuResourceID` and
/// its gap in elements; `(0, 0)` if refused.
pub fn make_buffer_view(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
    id: u32,
    view: u32,
    format: u32,
    elements: u32,
    offset: u64,
) -> (u64, u32) {
    use objc2_metal::{
        MTLBuffer, MTLDevice, MTLPixelFormat, MTLResourceOptions, MTLTextureDescriptor,
        MTLTextureUsage,
    };
    use victory_metal_proto::texel;
    let made = (|| {
        let f = texel::format(format)?;
        let pixel = MTLPixelFormat(f.metal as usize);
        let align = device.minimumTextureBufferAlignmentForPixelFormat(pixel) as u32;
        let fold = texel::fold(
            offset,
            f.bytes,
            elements,
            align,
            MAX_TEXEL_WIDTH,
            buffer.length() as u64,
        )
        .ok()?;
        // SAFETY: a plain descriptor; the range is inside the buffer
        // (checked by the fold).
        let texture = unsafe {
            let d = MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                pixel,
                fold.width as usize,
                MTLResourceOptions::StorageModeShared,
                MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
            );
            buffer.newTextureWithDescriptor_offset_bytesPerRow(
                &d,
                fold.offset as usize,
                fold.width as usize * f.bytes as usize,
            )
        }?;
        Some((texture, fold.misalign))
    })();
    let Some((texture, misalign)) = made else {
        if BUFFER_MADE[1].fetch_add(1, Relaxed) < 10 {
            eprintln!(
                "victory-metal: texture buffer view refused: buffer {id} format {format} {elements} elements at {offset:#x}"
            );
        }
        return (0, 0);
    };
    BUFFER_MADE[0].fetch_add(1, Relaxed);
    let resource = texture.gpuResourceID().to_raw();
    keep(view, texture, false);
    BUFFER_VIEWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .entry(id)
        .or_default()
        .push(view);
    (resource, misalign)
}

/// Bridge buffer `id` went: its texture buffer views go too.
pub fn forget_buffer_views(id: u32) {
    let views = BUFFER_VIEWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|b| b.remove(&id));
    for view in views.into_iter().flatten() {
        forget(view);
    }
}

/// Whether the probe is on.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_TEXTURES").is_ok_and(|v| v == "1"))
}

/// The shared memory's base, once the ring is served (0 before).
static BASE: AtomicUsize = AtomicUsize::new(0);

/// What an `MTLTextureDescriptor` asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Made {
    pub texture_type: usize,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub array: usize,
    pub mips: usize,
    pub samples: usize,
    pub format: usize,
}

/// `MTLTextureType` values.
const CUBE: usize = 5;
const CUBE_ARRAY: usize = 6;
const TYPE_3D: usize = 7;

/// Whether `m` is a texture for host texture `d`: the same size, mips and
/// samples, and depth (3D) or layers (cubes count six each). The formats
/// are not compared (D3DMetal maps DXGI's its own way; they are counted).
pub fn matches(d: &TextureDesc, m: &Made) -> bool {
    let full_chain = |w: u32, h: u32| 32 - (w.max(h).max(1)).leading_zeros();
    let mips = if d.mips == 0 {
        full_chain(d.width, d.height)
    } else {
        d.mips
    };
    let layers = match m.texture_type {
        TYPE_3D => m.depth,
        CUBE | CUBE_ARRAY => 6 * m.array,
        _ => m.array,
    };
    m.width == d.width as usize
        && m.height == d.height.max(1) as usize
        && m.mips == mips as usize
        && m.samples == d.samples.max(1) as usize
        && layers == d.depth_or_array.max(1) as usize
}

#[derive(Default)]
struct Census {
    /// By key: textures made in its window that match, and that do not.
    keys: HashMap<u64, (u32, u32)>,
    /// Textures made with no window open, by creation kind.
    outside: [u64; 4],
    /// Made before the ring was served (the title's own start-up).
    before: u64,
    /// Matched (host DXGI format, `MTLPixelFormat`) pairs.
    formats: BTreeMap<(u32, usize), u64>,
    /// Mismatches logged so far.
    logged: u32,
    /// The highest key a texture was made in: keys are numbered from 1,
    /// so the windows that got none are about this less `keys.len()`.
    highest: u64,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);
static MADE: AtomicU64 = AtomicU64::new(0);

/// The ring is served from `shared`: windows can be read now.
pub fn serve(shared: &Shared) {
    if !enabled() {
        return;
    }
    BASE.store(shared.base() as usize, Relaxed);
    eprintln!("victory-metal: texture identity probe on");
    let _ = std::thread::Builder::new()
        .name("victory-metal-identity".into())
        .spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                report();
            }
        });
}

/// D3DMetal made `texture` (`kind`: device, heap and offset, heap,
/// buffer) of descriptor `descriptor`.
pub fn made(kind: usize, descriptor: *mut c_void, texture: *mut c_void) {
    if !enabled() || descriptor.is_null() {
        return;
    }
    MADE.fetch_add(1, Relaxed);
    // SAFETY: a live MTLTextureDescriptor passed to the call being observed.
    let m = unsafe {
        let o = &*(descriptor as *const AnyObject);
        Made {
            texture_type: msg_send![o, textureType],
            width: msg_send![o, width],
            height: msg_send![o, height],
            depth: msg_send![o, depth],
            array: msg_send![o, arrayLength],
            mips: msg_send![o, mipmapLevelCount],
            samples: msg_send![o, sampleCount],
            format: msg_send![o, pixelFormat],
        }
    };
    let base = BASE.load(Relaxed);
    let window = (base != 0)
        .then(|| {
            // SAFETY: the base of the served shared memory, mapped for the
            // process's life.
            unsafe { Shared::new(base as *mut u8) }.texture_window()
        })
        .flatten();
    let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = census.get_or_insert_default();
    let Some((key, d)) = window else {
        if base == 0 {
            c.before += 1;
        } else {
            c.outside[kind.min(3)] += 1;
        }
        return;
    };
    c.highest = c.highest.max(key);
    let entry = c.keys.entry(key).or_default();
    if matches(&d, &m) {
        entry.0 += 1;
        *c.formats.entry((d.format, m.format)).or_default() += 1;
        // The first match is the window's: kept, and its resource id told.
        if entry.0 == 1
            && let Ok(id) = u32::try_from(key)
            // SAFETY: the texture the original call just returned (+1, ours
            // to retain once more).
            && let Some(t) = unsafe { Retained::retain(texture as *mut ProtocolObject<dyn MTLTexture>) }
        {
            // SAFETY: as above.
            unsafe { Shared::new(base as *mut u8) }
                .set_texture_resource(t.gpuResourceID().to_raw(), t.textureType().0 as u32);
            keep(id, t, true);
            KEPT.fetch_add(1, Relaxed);
        }
    } else {
        entry.1 += 1;
        if c.logged < 20 {
            c.logged += 1;
            eprintln!("victory-metal: texture identity: in window {key}, {d:?} but made {m:?}");
        }
    }
}

/// The census line.
fn report() {
    let census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = census.as_ref() else { return };
    let (mut one, mut several, mut wrong) = (0, 0, 0);
    for &(good, bad) in c.keys.values() {
        match (good, bad) {
            (1, _) => one += 1,
            (0, _) => wrong += 1,
            _ => several += 1,
        }
    }
    let mut formats: Vec<_> = c.formats.iter().collect();
    formats.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    let formats: Vec<String> = formats
        .iter()
        .take(24)
        .map(|((dxgi, mtl), n)| format!("{dxgi}->{mtl}: {n}"))
        .collect();
    eprintln!(
        "victory-metal: texture identity: {} made; windows with textures {}: one matching {one}, several matching {several}, only mismatches {wrong}; windows that got none {} (up to the last that got one); outside windows (device, heap+offset, heap, buffer) {:?}, before the ring {}; bridge textures kept {}, let go {}, held {}; views made {}, refused {}; formats (DXGI->Metal) {}",
        MADE.load(Relaxed),
        c.keys.len(),
        c.highest.saturating_sub(c.keys.len() as u64),
        c.outside,
        c.before,
        KEPT.load(Relaxed),
        FORGOTTEN.load(Relaxed),
        TEXTURES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |t| t.len()),
        VIEWS[0].load(Relaxed),
        VIEWS[1].load(Relaxed),
        formats.join(", ")
    );
    if let Some(line) = crate::residency::report() {
        let (own, views, bytes) = resident_stats();
        eprintln!(
            "victory-metal: {line}; of the kept: {own} textures of their own ({} MiB), {views} views",
            bytes >> 20
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(dimension: u32, w: u32, h: u32, layers: u32, mips: u32) -> TextureDesc {
        TextureDesc {
            dimension,
            width: w,
            height: h,
            depth_or_array: layers,
            mips,
            format: 28,
            samples: 1,
            flags: 0,
        }
    }

    fn made(
        texture_type: usize,
        w: usize,
        h: usize,
        depth: usize,
        array: usize,
        mips: usize,
    ) -> Made {
        Made {
            texture_type,
            width: w,
            height: h,
            depth,
            array,
            mips,
            samples: 1,
            format: 70,
        }
    }

    /// Metal's texture view rules, and the slices a view can name.
    #[test]
    fn texture_view_types_and_slices() {
        assert!(view_type_ok(3, 5) && view_type_ok(3, 2) && view_type_ok(6, 6));
        assert!(!view_type_ok(2, 5) && !view_type_ok(7, 2) && !view_type_ok(5, 6));
        assert_eq!(slices_of(5, 1), 6);
        assert_eq!(slices_of(6, 2), 12);
        assert_eq!(slices_of(7, 1), 1);
        assert_eq!(slices_of(3, 8), 8);
    }

    /// Size, mips (0: the full chain), layers (3D depth, cubes six each)
    /// and samples must agree; the format is not compared.
    #[test]
    fn descriptors_match_their_host_texture() {
        let d = desc(3, 1920, 1080, 1, 0);
        assert!(matches(&d, &made(2, 1920, 1080, 1, 1, 11)));
        assert!(!matches(&d, &made(2, 1920, 1080, 1, 1, 1)));
        assert!(!matches(&d, &made(2, 960, 540, 1, 1, 11)));
        // A cube is an array of six on the D3D12 side.
        assert!(matches(
            &desc(3, 256, 256, 6, 1),
            &made(CUBE, 256, 256, 1, 1, 1)
        ));
        assert!(matches(
            &desc(3, 256, 256, 12, 1),
            &made(CUBE_ARRAY, 256, 256, 1, 2, 1)
        ));
        assert!(matches(&desc(3, 64, 64, 4, 1), &made(3, 64, 64, 1, 4, 1)));
        assert!(matches(
            &desc(4, 32, 32, 16, 1),
            &made(TYPE_3D, 32, 32, 16, 1, 1)
        ));
        assert!(!matches(
            &desc(4, 32, 32, 16, 1),
            &made(TYPE_3D, 32, 32, 8, 1, 1)
        ));
        // A 1D texture has height 1 on both sides.
        assert!(matches(&desc(2, 512, 1, 1, 1), &made(0, 512, 1, 1, 1, 1)));
        let mut ms = desc(3, 1280, 720, 1, 1);
        ms.samples = 4;
        assert!(!matches(&ms, &made(4, 1280, 720, 1, 1, 1)));
    }

    /// A texture buffer view on a real buffer: aligned, and folded into the
    /// width when the start is not on Metal's grid, reading the elements the
    /// view names.
    #[test]
    fn buffer_views_fold_to_the_alignment() {
        use objc2_metal::{
            MTLCreateSystemDefaultDevice, MTLDevice, MTLRegion, MTLResourceOptions,
            MTLTexture,
        };
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let floats: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let bytes = floats.len() * 4;
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(
                std::ptr::NonNull::new(floats.as_ptr() as *mut _).unwrap(),
                bytes,
                MTLResourceOptions::StorageModeShared,
            )
        }
        .unwrap();
        // R32Float (DXGI 41) from float 8: aligned, from float 5: one gap.
        for (view, first, gap) in [(9_001u32, 8usize, 0u32), (9_002, 5, 1), (9_003, 7, 3)] {
            let (resource, misalign) =
                make_buffer_view(&device, &buffer, 77, view, 41, 10, first as u64 * 4);
            assert_ne!(resource, 0, "view of float {first}");
            assert_eq!(misalign, gap);
            let t = texture(view).unwrap();
            assert_eq!(t.width(), (10 + gap) as usize);
            let mut out = vec![0f32; t.width()];
            // SAFETY: a shared buffer-backed texture, read into `out`.
            unsafe {
                t.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                    std::ptr::NonNull::new(out.as_mut_ptr().cast()).unwrap(),
                    t.width() * 4,
                    MTLRegion {
                        origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                        size: objc2_metal::MTLSize { width: t.width(), height: 1, depth: 1 },
                    },
                    0,
                );
            }
            // The view's first element is at `misalign` in the Metal view.
            for k in 0..10 {
                assert_eq!(out[gap as usize + k], (first + k) as f32);
            }
        }
        // A format with no texture buffer, and a view past the end.
        assert_eq!(make_buffer_view(&device, &buffer, 77, 9_010, 29, 4, 0), (0, 0));
        assert_eq!(make_buffer_view(&device, &buffer, 77, 9_011, 41, 65, 0), (0, 0));
        forget_buffer_views(77);
        assert!(texture(9_001).is_none() && texture(9_003).is_none());
    }

    /// A shader reading a folded texture buffer view as the typed gap says
    /// (`VICTORY_METAL_TYPED_FOLD=1`: the element index plus the gap, the
    /// size minus it) gets the elements the title's view names, in 4-, 2-
    /// and 1-byte formats, at offsets on and off the 16-byte grid; and the
    /// index alone reads `gap` elements early (what the converter's output
    /// does without the patch).
    #[test]
    fn a_shader_adding_the_gap_reads_the_views_elements() {
        use objc2_metal::{
            MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
            MTLComputeCommandEncoder, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
            MTLSize,
        };
        use std::ptr::NonNull;
        const SOURCE: &str = "
            #include <metal_stdlib>
            using namespace metal;
            kernel void gapped(texture_buffer<uint, access::read> t [[texture(0)]],
                               device uint* out [[buffer(0)]],
                               constant uint& gap [[buffer(1)]],
                               constant uint& n [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
                if (i < n) { out[i] = t.read(i + gap).x; out[n + 1 + i] = t.read(i).x; }
                if (i == 0) { out[n] = t.get_width() - gap; }
            }";
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let pipeline = crate::indirect::compile(&device, SOURCE, "gapped").unwrap();
        let shared = MTLResourceOptions::StorageModeShared;
        // Bytes 0..=255: the element at byte b holds the bytes from b.
        let data: Vec<u8> = (0..=255u8).collect();
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(NonNull::new(data.as_ptr() as *mut _).unwrap(), 256, shared)
        }
        .unwrap();
        let mut view = 30_000;
        // (DXGI format, element bytes) of unsigned integer formats.
        for (dxgi, bytes) in [(42u32, 4usize), (57, 2), (62, 1)] {
            for first in [0usize, 1, 2, 3, 4, 5, 7, 9, 15, 16, 17, 31, 33] {
                let n = 12usize;
                let offset = (first * bytes) as u64;
                view += 1;
                let (resource, gap) = make_buffer_view(&device, &buffer, 9, view, dxgi, n as u32, offset);
                assert_ne!(resource, 0, "format {dxgi} element {first}");
                assert_eq!(u64::from(gap) * bytes as u64, offset % 16, "format {dxgi} element {first}");
                let texture = texture(view).unwrap();
                let out = device.newBufferWithLength_options(4 * (2 * n + 1), shared).unwrap();
                let (g, count) = (gap, n as u32);
                let queue = device.newCommandQueue().unwrap();
                let cb = queue.commandBuffer().unwrap();
                let enc = cb.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(&pipeline);
                // SAFETY: live objects and small plain values.
                unsafe {
                    enc.setTexture_atIndex(Some(&texture), 0);
                    enc.setBuffer_offset_atIndex(Some(&out), 0, 0);
                    enc.setBytes_length_atIndex(NonNull::from(&g).cast(), 4, 1);
                    enc.setBytes_length_atIndex(NonNull::from(&count).cast(), 4, 2);
                }
                let size = |w| MTLSize { width: w, height: 1, depth: 1 };
                enc.dispatchThreads_threadsPerThreadgroup(size(n), size(n));
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                // SAFETY: shared memory the GPU is done with.
                let words = unsafe { std::slice::from_raw_parts(out.contents().as_ptr() as *const u32, 2 * n + 1) };
                let want = |k: usize| -> u32 {
                    let at = (first + k) * bytes;
                    data[at..at + bytes].iter().rev().fold(0, |a, &b| a << 8 | u32::from(b))
                };
                for k in 0..n {
                    assert_eq!(words[k], want(k), "format {dxgi} element {first}+{k}");
                }
                // GetDimensions: the view's elements, not the folded width.
                assert_eq!(words[n] as usize, n, "format {dxgi} element {first}: size");
                if gap != 0 {
                    // Without the add the reads start `gap` elements early.
                    assert_ne!(words[n + 1], want(0), "format {dxgi} element {first}: unpatched");
                } else {
                    assert_eq!(words[n + 1], want(0));
                }
            }
        }
        forget_buffer_views(9);
    }

    /// The proto table's pixel format numbers are Metal's, and every format
    /// in it has a texture buffer on this device (or is named here as one
    /// Metal refuses).
    #[test]
    fn typed_formats_are_metal_formats() {
        use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLPixelFormat, MTLResourceOptions};
        use victory_metal_proto::texel;
        assert_eq!(texel::format(2).unwrap().metal as usize, MTLPixelFormat::RGBA32Float.0);
        assert_eq!(texel::format(41).unwrap().metal as usize, MTLPixelFormat::R32Float.0);
        assert_eq!(texel::format(26).unwrap().metal as usize, MTLPixelFormat::RG11B10Float.0);
        assert_eq!(texel::format(24).unwrap().metal as usize, MTLPixelFormat::RGB10A2Unorm.0);
        assert_eq!(texel::format(87).unwrap().metal as usize, MTLPixelFormat::BGRA8Unorm.0);
        assert_eq!(texel::format(67).unwrap().metal as usize, MTLPixelFormat::RGB9E5Float.0);
        assert_eq!(texel::format(18).unwrap().metal as usize, MTLPixelFormat::RG32Sint.0);
        assert_eq!(texel::format(58).unwrap().metal as usize, MTLPixelFormat::R16Snorm.0);
        assert_eq!(texel::format(64).unwrap().metal as usize, MTLPixelFormat::R8Sint.0);
        assert_eq!(texel::format(37).unwrap().metal as usize, MTLPixelFormat::RG16Snorm.0);
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let buffer = device
            .newBufferWithLength_options(1 << 16, MTLResourceOptions::StorageModeShared)
            .unwrap();
        let mut refused = Vec::new();
        for dxgi in 0..130u32 {
            if texel::format(dxgi).is_none() {
                continue;
            }
            if make_buffer_view(&device, &buffer, 5, 20_000 + dxgi, dxgi, 16, 0) == (0, 0) {
                refused.push(dxgi);
            }
        }
        eprintln!("texture buffer formats Metal refuses here: {refused:?}");
        // The common ones are served on every Apple GPU.
        for dxgi in [2, 3, 4, 10, 12, 16, 17, 18, 28, 30, 34, 36, 41, 42, 43, 54, 57, 61, 62] {
            assert!(!refused.contains(&dxgi), "{dxgi}");
        }
    }
}
