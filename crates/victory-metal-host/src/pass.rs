//! Render passes on the native side ([`victory_metal_proto::Cmd::BeginPass`]
//! and the commands after it): the pass plan's targets, load and store
//! actions and clear values as an `MTLRenderPassDescriptor`, and the render
//! encoder's state before a draw (#30's depth and stencil states and
//! rasterizer settings, viewport, scissor). Targets are bridge textures: the
//! bridge's own ([`victory_metal_proto::Cmd::MakeTexture`]), or title textures
//! and views of them kept by the texture identity probe (`identity`, #29),
//! looked up by id; the textures the draws sample are declared in use
//! ([`use_textures`]).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLClearColor, MTLCullMode, MTLDepthClipMode, MTLDevice, MTLLibrary, MTLLoadAction,
    MTLMeshRenderPipelineDescriptor, MTLPipelineOption,
    MTLPixelFormat, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineDescriptor,
    MTLRenderStages, MTLResourceUsage, MTLScissorRect, MTLStoreAction, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureType, MTLTextureUsage, MTLTriangleFillMode, MTLViewport, MTLWinding,
};
use victory_metal_proto::{PassColors, PassDepth, RenderState};

pub type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
pub type RenderEncoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

/// A DXGI format as Metal's, color or depth, and whether it is depth.
fn format(dxgi: u32) -> Option<(MTLPixelFormat, bool)> {
    if let Some(f) = crate::render::color_format(dxgi) {
        return Some((f, false));
    }
    crate::render::depth_format(dxgi)
        .filter(|(d, _)| *d != MTLPixelFormat::Invalid)
        .map(|(d, _)| (d, true))
}

/// A 2D private texture of DXGI `dxgi`, usable as a render target and read
/// by shaders.
pub fn make_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    dxgi: u32,
    width: u32,
    height: u32,
) -> Result<Texture, String> {
    let (f, _) = format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
    let d = MTLTextureDescriptor::new();
    d.setTextureType(MTLTextureType::Type2D);
    d.setPixelFormat(f);
    // SAFETY: plain sizes.
    unsafe {
        d.setWidth(width as usize);
        d.setHeight(height as usize);
    }
    d.setStorageMode(MTLStorageMode::Private);
    d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    device
        .newTextureWithDescriptor(&d)
        .ok_or_else(|| "refused by Metal".to_string())
}

/// Declares `textures` (and whether shaders write each) in use by every
/// stage of the render pass `enc`: a shader reaches them through descriptor
/// table entries by `gpuResourceID`, which Metal does not follow, so each
/// must be named (`useResource`) before the draws that read it, as the
/// resident buffers are (`Server::render_resident`).
pub fn use_textures(enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, textures: &[(Texture, bool)]) {
    let stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment | MTLRenderStages::Object | MTLRenderStages::Mesh;
    for (t, write) in textures {
        enc.useResource_usage_stages(ProtocolObject::from_ref(&**t), usage(*write), stages);
    }
}

/// How shaders use a texture reached through a table entry.
pub fn usage(write: bool) -> MTLResourceUsage {
    if write {
        MTLResourceUsage::Read | MTLResourceUsage::Write
    } else {
        MTLResourceUsage::Read
    }
}

fn load(l: u32) -> MTLLoadAction {
    match l {
        1 => MTLLoadAction::Clear,
        2 => MTLLoadAction::DontCare,
        _ => MTLLoadAction::Load,
    }
}

fn store(s: u32) -> MTLStoreAction {
    if s == 1 {
        MTLStoreAction::DontCare
    } else {
        MTLStoreAction::Store
    }
}

/// The pass descriptor of `colors` and `depth` over the textures `texture`
/// finds by bridge id: the bridge's own (`MakeTexture`), or title textures
/// and their views kept by the texture identity probe (`identity`).
pub fn descriptor(
    colors: PassColors<'_>,
    depth: Option<PassDepth>,
    texture: impl Fn(u32) -> Option<Texture>,
) -> Result<Retained<MTLRenderPassDescriptor>, String> {
    if colors.len() > 8 {
        return Err(format!("{} color targets", colors.len()));
    }
    let get = |id: u32| texture(id).ok_or_else(|| format!("unknown texture {id}"));
    let d = MTLRenderPassDescriptor::new();
    for (i, c) in colors.iter().enumerate() {
        let t = get(c.texture)?;
        // SAFETY: an index below 8.
        let a = unsafe { d.colorAttachments().objectAtIndexedSubscript(i) };
        a.setTexture(Some(&t));
        a.setLoadAction(load(c.load));
        a.setStoreAction(store(c.store));
        let [red, green, blue, alpha] = c.clear.map(f64::from);
        a.setClearColor(MTLClearColor { red, green, blue, alpha });
    }
    if let Some(z) = depth {
        let t = get(z.texture)?;
        let a = d.depthAttachment();
        a.setTexture(Some(&t));
        a.setLoadAction(load(z.load));
        a.setStoreAction(store(z.store));
        a.setClearDepth(f64::from(z.clear));
        if matches!(t.pixelFormat(), MTLPixelFormat::Depth32Float_Stencil8) {
            let s = d.stencilAttachment();
            s.setTexture(Some(&t));
            s.setLoadAction(load(z.stencil_load));
            s.setStoreAction(store(z.store));
            s.setClearStencil(z.stencil_clear);
        }
    }
    Ok(d)
}

/// Render pipeline of `library`'s `vertex` and `fragment` for color
/// targets of DXGI `formats` (4 bytes each) and depth `depth` (0: none).
pub fn make_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    mesh: bool,
    formats: &[u8],
    depth: u32,
    vertex: &str,
    fragment: &str,
) -> Result<crate::render::RenderPipeline, String> {
    let f = |n: &str| {
        library
            .newFunctionWithName(&NSString::from_str(n))
            .ok_or_else(|| format!("no function {n}"))
    };
    let (z, s) = crate::render::depth_format(depth).ok_or_else(|| format!("depth format {depth}"))?;
    if mesh {
        let d = MTLMeshRenderPipelineDescriptor::new();
        let (m, fr) = (f(vertex)?, f(fragment)?);
        // SAFETY: live functions; attachment indices below 8.
        unsafe {
            d.setMeshFunction(Some(&m));
            d.setFragmentFunction(Some(&fr));
            for (i, c) in formats.as_chunks::<4>().0.iter().enumerate() {
                let dxgi = u32::from_le_bytes(*c);
                let pf = crate::render::color_format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
                d.colorAttachments().objectAtIndexedSubscript(i).setPixelFormat(pf);
            }
            d.setDepthAttachmentPixelFormat(z);
            d.setStencilAttachmentPixelFormat(s);
        }
        return device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string());
    }
    let d = MTLRenderPipelineDescriptor::new();
    let (v, fr) = (f(vertex)?, f(fragment)?);
    d.setVertexFunction(Some(&v));
    d.setFragmentFunction(Some(&fr));
    for (i, c) in formats.as_chunks::<4>().0.iter().enumerate() {
        let dxgi = u32::from_le_bytes(*c);
        let pf = crate::render::color_format(dxgi).ok_or_else(|| format!("format {dxgi}"))?;
        // SAFETY: an index below 8 (checked by Metal when made).
        unsafe { d.colorAttachments().objectAtIndexedSubscript(i) }.setPixelFormat(pf);
    }
    d.setDepthAttachmentPixelFormat(z);
    d.setStencilAttachmentPixelFormat(s);
    device
        .newRenderPipelineStateWithDescriptor_error(&d)
        .map_err(|e| e.localizedDescription().to_string())
}

/// Sets `s` on `enc` (the pipeline and depth state looked up by the caller).
pub fn set_state(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    s: &RenderState,
    pipeline: &crate::render::RenderPipeline,
    depth: Option<&crate::depth::State>,
) {
    enc.setRenderPipelineState(pipeline);
    if let Some(d) = depth {
        enc.setDepthStencilState(Some(d));
    }
    let r = &s.raster;
    enc.setTriangleFillMode(MTLTriangleFillMode(r.fill as usize));
    enc.setCullMode(MTLCullMode(r.cull as usize));
    enc.setFrontFacingWinding(MTLWinding(r.winding as usize));
    enc.setDepthClipMode(MTLDepthClipMode(r.clip as usize));
    enc.setDepthBias_slopeScale_clamp(r.bias, r.slope, r.clamp);
    let v = s.viewport.map(f64::from);
    enc.setViewport(MTLViewport {
        originX: v[0],
        originY: v[1],
        width: v[2],
        height: v[3],
        znear: v[4],
        zfar: v[5],
    });
    let [x, y, width, height] = s.scissor.map(|v| v as usize);
    enc.setScissorRect(MTLScissorRect { x, y, width, height });
    enc.setStencilReferenceValue(s.stencil_ref);
    let [red, green, blue, alpha] = s.blend;
    enc.setBlendColorRed_green_blue_alpha(red, green, blue, alpha);
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCreateSystemDefaultDevice,
        MTLOrigin, MTLPrimitiveType, MTLResourceOptions, MTLSize,
    };
    use std::collections::HashMap;
    use victory_metal_proto::{Cmd, PassColor, Record, TextureView, decode};

    /// A full-screen triangle whose pixel stage reads texture 1 of a heap of
    /// `IRDescriptorTableEntry`s (`{gpuVA, textureViewID, metadata}`) as a
    /// texture, the way converted shaders reach theirs.
    const SOURCE: &str = "
        #include <metal_stdlib>
        using namespace metal;
        struct V { float4 pos [[position]]; };
        struct Entry { ulong va; texture2d<float> tex; ulong meta; };
        vertex V victory_vs(uint vid [[vertex_id]]) {
            V o;
            float2 p = float2((vid << 1) & 2, vid & 2);
            o.pos = float4(p * 2.0 - 1.0, 0.5, 1.0);
            return o;
        }
        fragment float4 victory_fs(V in [[stage_in]], device const Entry *heap [[buffer(0)]]) {
            constexpr sampler s(filter::nearest, address::clamp_to_edge);
            return heap[1].tex.sample(s, in.pos.xy / 4.0);
        }";

    const BLUE: PassColor = PassColor { texture: 0, load: 1, store: 0, clear: [0.25, 0.5, 0.75, 1.0] };
    const BLUE_BYTES: [u8; 4] = [64, 128, 191, 255];

    /// The pass descriptor for `colors`, through the same decode the Mac
    /// side runs, textures found by `find`.
    fn descriptor_of(colors: &[PassColor], find: impl Fn(u32) -> Option<Texture>) -> Retained<MTLRenderPassDescriptor> {
        let bytes = Record::begin_pass(colors, None).to_bytes();
        let (Some(Cmd::BeginPass { colors, depth }), _) = decode(&bytes).unwrap() else { panic!("not a pass") };
        descriptor(colors, depth, find).unwrap()
    }

    /// The first `side` x `side` texels of `slice` of mip `level` of a
    /// texture, read through a blit into shared memory.
    fn texels(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        texture: &Texture,
        level: usize,
        slice: usize,
        side: usize,
    ) -> Vec<[u8; 4]> {
        let buffer = device.newBufferWithLength_options(side * side * 4, MTLResourceOptions::StorageModeShared).unwrap();
        let cb = queue.commandBuffer().unwrap();
        let blit = cb.blitCommandEncoder().unwrap();
        // SAFETY: live objects; the buffer holds `side * side` texels.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                texture,
                slice,
                level,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: side, height: side, depth: 1 },
                &buffer,
                0,
                side * 4,
                side * side * 4,
            );
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        // SAFETY: shared memory the GPU is done with.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr() as *const [u8; 4], side * side) }.to_vec()
    }

    /// A pass that samples a texture only through a heap entry's
    /// `gpuResourceID`, with the texture declared in use ([`use_textures`]),
    /// draws what it holds: the path native draw lists take for textures.
    #[test]
    fn a_pass_samples_a_texture_it_declared_in_use() {
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let queue = device.newCommandQueue().unwrap();
        let library = device.newLibraryWithSource_options_error(&NSString::from_str(SOURCE), None).unwrap();
        let pipeline = make_pipeline(&device, &library, false, &28u32.to_le_bytes(), 0, "victory_vs", "victory_fs").unwrap();
        let source = make_texture(&device, 28, 4, 4).unwrap();
        let target = make_texture(&device, 28, 4, 4).unwrap();
        let textures: HashMap<u32, Texture> = [(1, source.clone()), (2, target.clone())].into();
        let find = |id: u32| textures.get(&id).cloned();
        let heap = device.newBufferWithLength_options(3 * 24, MTLResourceOptions::StorageModeShared).unwrap();
        // SAFETY: three entries of 24 bytes, shared memory no pass uses yet.
        unsafe {
            (heap.contents().as_ptr() as *mut [u64; 3]).add(1).write([0, source.gpuResourceID().to_raw(), 0]);
        }
        // `source` is cleared by a pass of its own, then `target` draws it.
        let cb = queue.commandBuffer().unwrap();
        let clear = cb.renderCommandEncoderWithDescriptor(&descriptor_of(&[PassColor { texture: 1, ..BLUE }], find)).unwrap();
        clear.endEncoding();
        let enc = cb.renderCommandEncoderWithDescriptor(&descriptor_of(&[PassColor { texture: 2, load: 2, ..BLUE }], find)).unwrap();
        use_textures(&enc, &[(source.clone(), false)]);
        let state = RenderState {
            pipeline: 1,
            viewport: [0.0, 0.0, 4.0, 4.0, 0.0, 1.0],
            scissor: [0, 0, 4, 4],
            ..Default::default()
        };
        set_state(&enc, &state, &pipeline, None);
        // SAFETY: a live buffer; a draw of three vertices.
        unsafe {
            enc.setFragmentBuffer_offset_atIndex(Some(&heap), 0, 0);
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let drawn = texels(&device, &queue, &target, 0, 0, 4);
        assert!(drawn.iter().all(|t| *t == BLUE_BYTES), "{drawn:?}");
    }

    /// A mip and a slice of a title-style texture (here a 2D array with
    /// mips) are render targets through the texture views the PE side asks
    /// for (`identity::make_view`): the pass finds them by their view ids and
    /// writes only their subresource. A view of a base nobody found is
    /// refused.
    #[test]
    fn a_mip_and_a_slice_are_render_targets_through_texture_views() {
        let Some(device) = MTLCreateSystemDefaultDevice() else { return };
        let queue = device.newCommandQueue().unwrap();
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type2DArray);
        d.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        // SAFETY: plain sizes.
        unsafe {
            d.setWidth(8);
            d.setHeight(8);
            d.setMipmapLevelCount(3);
            d.setArrayLength(2);
        }
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView);
        let base = device.newTextureWithDescriptor(&d).unwrap();
        // Views of mip 1, slice 1 (4x4) and of mip 2, slice 0 (2x2); and one
        // of a base nobody found.
        let view = |id: u32, mip: u32, slice: u32| TextureView {
            view: id,
            texture: 1,
            texture_type: 2,
            first_mip: mip,
            mips: 1,
            first_slice: slice,
            slices: 1,
        };
        let (a, b, c) = (7_100_001, 7_100_002, 7_100_003);
        assert_ne!(crate::identity::make_view(Some(base.clone()), &view(a, 1, 1)), 0);
        assert_ne!(crate::identity::make_view(Some(base.clone()), &view(b, 2, 0)), 0);
        assert_eq!(crate::identity::make_view(None, &view(c, 0, 0)), 0);
        assert!(crate::identity::texture(c).is_none());
        let (va, vb) = (crate::identity::texture(a).unwrap(), crate::identity::texture(b).unwrap());
        assert_eq!((va.width(), va.height(), vb.width(), vb.height()), (4, 4, 2, 2));
        // Clear the first view blue, the second red.
        let red = PassColor { clear: [1.0, 0.0, 0.0, 1.0], ..BLUE };
        let cb = queue.commandBuffer().unwrap();
        for colors in [[PassColor { texture: a, ..BLUE }], [PassColor { texture: b, ..red }]] {
            let enc = cb.renderCommandEncoderWithDescriptor(&descriptor_of(&colors, crate::identity::texture)).unwrap();
            enc.endEncoding();
        }
        cb.commit();
        cb.waitUntilCompleted();
        // The base's subresources: the cleared ones hold their color; the
        // others (nothing wrote them) do not hold the first one.
        let read = |level, slice, n| texels(&device, &queue, &base, level, slice, n);
        assert!(read(1, 1, 4).iter().all(|t| *t == BLUE_BYTES));
        assert!(read(2, 0, 2).iter().all(|t| *t == [255, 0, 0, 255]));
        assert!(read(1, 0, 4).iter().all(|t| *t != BLUE_BYTES));
        assert!(read(0, 1, 8).iter().all(|t| *t != BLUE_BYTES));
        crate::identity::forget(a);
        crate::identity::forget(b);
    }

    /// An unknown texture id is an error, not a pass on nothing.
    #[test]
    fn a_pass_on_an_unknown_texture_is_refused() {
        let bytes = Record::begin_pass(&[PassColor { texture: 99, ..BLUE }], None).to_bytes();
        let (Some(Cmd::BeginPass { colors, depth }), _) = decode(&bytes).unwrap() else { panic!("not a pass") };
        let err = descriptor(colors, depth, |_| None).err().unwrap();
        assert!(err.contains("unknown texture 99"), "{err}");
    }

    #[test]
    fn usage_is_read_unless_written() {
        assert_eq!(usage(false), MTLResourceUsage::Read);
        assert_eq!(usage(true), MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
}
