//! Render pipeline states from converted stage functions and a pipeline's
//! D3D12 description (`victory_metal_proto::RenderDesc`; MIGRATION_PLAN M3).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLColorWriteMask, MTLDevice, MTLFunction,
    MTLLinkedFunctions, MTLMeshRenderPipelineDescriptor, MTLPipelineOption, MTLPixelFormat,
    MTLPrimitiveTopologyClass, MTLRenderPipelineColorAttachmentDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState,
};
use victory_metal_proto::RenderDesc;

pub type Function = Retained<ProtocolObject<dyn MTLFunction>>;

/// A converted graphics stage: its function and, for a vertex stage with an
/// input layout, the stage-in function that fetches its vertex buffers.
pub struct Stage {
    pub function: Function,
    pub stage_in: Option<Function>,
    /// A stage converted with geometry emulation on: its library (the
    /// emulation pipeline makes its functions with constant values) and what
    /// its reflection says.
    pub library: Option<Retained<ProtocolObject<dyn objc2_metal::MTLLibrary>>>,
    pub emulation: crate::msc::Emulation,
    /// A mesh stage's threads a threadgroup (`numthreads`), from the
    /// converter's reflection.
    pub threads: Option<[u32; 3]>,
}

/// The object function (from the vertex stage) and the mesh function (from
/// the geometry stage) of a geometry emulation pipeline, made as
/// `IRRuntimeNewGeometryEmulationPipeline` does.
fn emulation_functions(vertex: &Stage, geometry: &Stage) -> Result<(Function, Function), Refused> {
    use objc2_foundation::NSString;
    use objc2_metal::{MTLDataType, MTLFunctionConstantValues, MTLLibrary};
    use std::ptr::NonNull;
    let (Some(vl), Some(gl)) = (&vertex.library, &geometry.library) else {
        return Err(Refused::Function);
    };
    let constants = MTLFunctionConstantValues::new();
    let mut off = false;
    let mut size = vertex.emulation.vertex_output_bytes as i32;
    let why = |e: Retained<objc2_foundation::NSError>| {
        Refused::Metal(e.localizedDescription().to_string())
    };
    // SAFETY: the pointers name live locals of the types given.
    unsafe {
        constants.setConstantValue_type_withName(
            NonNull::from(&mut off).cast(),
            MTLDataType::Bool,
            &NSString::from_str("tessellationEnabled"),
        );
    }
    let object = vl
        .newFunctionWithName_constantValues_error(
            &NSString::from_str("main.dxil_irconverter_object_shader"),
            &constants,
        )
        .map_err(why)?;
    // SAFETY: as above.
    unsafe {
        constants.setConstantValue_type_withName(
            NonNull::from(&mut size).cast(),
            MTLDataType::Int,
            &NSString::from_str("vertex_shader_output_size_fc"),
        );
    }
    let mesh = gl
        .newFunctionWithName_constantValues_error(
            &NSString::from_str(crate::msc::ENTRY),
            &constants,
        )
        .map_err(why)?;
    Ok((object, mesh))
}
pub type RenderPipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// Why a render pipeline was not made (the reply codes of `Cmd::MakeRender`).
#[derive(Debug)]
pub enum Refused {
    Metal(String),
    Format(u32),
    Inputs,
    Geometry,
    Function,
}

impl Refused {
    pub fn code(&self) -> u64 {
        match self {
            Refused::Metal(_) => 2,
            Refused::Format(_) => 3,
            Refused::Inputs => 4,
            Refused::Geometry => 5,
            Refused::Function => 6,
        }
    }
}

/// Metal's pixel format for a DXGI render target format.
pub(crate) fn color_format(dxgi: u32) -> Option<MTLPixelFormat> {
    use MTLPixelFormat as F;
    Some(match dxgi {
        2 => F::RGBA32Float,
        3 => F::RGBA32Uint,
        10 => F::RGBA16Float,
        11 => F::RGBA16Unorm,
        12 => F::RGBA16Uint,
        16 => F::RG32Float,
        17 => F::RG32Uint,
        24 => F::RGB10A2Unorm,
        26 => F::RG11B10Float,
        28 => F::RGBA8Unorm,
        29 => F::RGBA8Unorm_sRGB,
        30 => F::RGBA8Uint,
        34 => F::RG16Float,
        35 => F::RG16Unorm,
        41 => F::R32Float,
        42 => F::R32Uint,
        49 => F::RG8Unorm,
        54 => F::R16Float,
        56 => F::R16Unorm,
        57 => F::R16Uint,
        61 => F::R8Unorm,
        65 => F::A8Unorm,
        62 => F::R8Uint,
        13 => F::RGBA16Snorm,
        14 => F::RGBA16Sint,
        25 => F::RGB10A2Uint,
        27 => F::RGBA8Unorm,
        31 => F::RGBA8Snorm,
        32 => F::RGBA8Sint,
        36 => F::RG16Uint,
        37 => F::RG16Snorm,
        38 => F::RG16Sint,
        43 => F::R32Sint,
        50 => F::RG8Uint,
        51 => F::RG8Snorm,
        52 => F::RG8Sint,
        58 => F::R16Snorm,
        59 => F::R16Sint,
        63 => F::R8Snorm,
        64 => F::R8Sint,
        67 => F::RGB9E5Float,
        85 => F::B5G6R5Unorm,
        86 => F::A1BGR5Unorm,
        87 => F::BGRA8Unorm,
        91 => F::BGRA8Unorm_sRGB,
        _ => return None,
    })
}

/// Metal's depth and stencil formats for a DXGI depth format. Apple GPUs have
/// no 24-bit depth: D24S8 becomes 32-bit float depth with 8-bit stencil.
pub(crate) fn depth_format(dxgi: u32) -> Option<(MTLPixelFormat, MTLPixelFormat)> {
    use MTLPixelFormat as F;
    Some(match dxgi {
        0 => (F::Invalid, F::Invalid),
        40 => (F::Depth32Float, F::Invalid),
        55 => (F::Depth16Unorm, F::Invalid),
        20 | 45 => (F::Depth32Float_Stencil8, F::Depth32Float_Stencil8),
        _ => return None,
    })
}

fn factor(d3d: u32) -> MTLBlendFactor {
    use MTLBlendFactor as B;
    match d3d {
        1 => B::Zero,
        3 => B::SourceColor,
        4 => B::OneMinusSourceColor,
        5 => B::SourceAlpha,
        6 => B::OneMinusSourceAlpha,
        7 => B::DestinationAlpha,
        8 => B::OneMinusDestinationAlpha,
        9 => B::DestinationColor,
        10 => B::OneMinusDestinationColor,
        11 => B::SourceAlphaSaturated,
        14 => B::BlendColor,
        15 => B::OneMinusBlendColor,
        16 => B::Source1Color,
        17 => B::OneMinusSource1Color,
        18 => B::Source1Alpha,
        19 => B::OneMinusSource1Alpha,
        _ => B::One,
    }
}

fn operation(d3d: u32) -> MTLBlendOperation {
    use MTLBlendOperation as O;
    match d3d {
        2 => O::Subtract,
        3 => O::ReverseSubtract,
        4 => O::Min,
        5 => O::Max,
        _ => O::Add,
    }
}

/// D3D12's write mask (red 1, green 2, blue 4, alpha 8) as Metal's (red 8,
/// green 4, blue 2, alpha 1).
fn write_mask(d3d: u32) -> MTLColorWriteMask {
    let bit = |b: u32, m: usize| if d3d & b != 0 { m } else { 0 };
    MTLColorWriteMask(bit(1, 8) | bit(2, 4) | bit(4, 2) | bit(8, 1))
}

fn set_target(
    a: &MTLRenderPipelineColorAttachmentDescriptor,
    format: MTLPixelFormat,
    b: &[u32; 8],
) {
    a.setPixelFormat(format);
    a.setWriteMask(write_mask(b[7]));
    // D3D12 ignores the factors of a target that does not blend; Metal checks
    // them (dual-source factors need the shader's second output), so such a
    // target keeps Metal's defaults.
    if b[0] == 0 {
        a.setBlendingEnabled(false);
        return;
    }
    a.setBlendingEnabled(true);
    a.setSourceRGBBlendFactor(factor(b[1]));
    a.setDestinationRGBBlendFactor(factor(b[2]));
    a.setRgbBlendOperation(operation(b[3]));
    a.setSourceAlphaBlendFactor(factor(b[4]));
    a.setDestinationAlphaBlendFactor(factor(b[5]));
    a.setAlphaBlendOperation(operation(b[6]));
}

/// Makes `d`'s render pipeline from its stage functions.
pub fn make(
    device: &ProtocolObject<dyn MTLDevice>,
    d: &RenderDesc,
    first: &Stage,
    fragment: Option<&Stage>,
    gs: Option<&Stage>,
) -> Result<RenderPipeline, Refused> {
    match make_once(device, d, first, fragment, gs) {
        // Dual-source factors with a pixel shader that writes no second
        // output: D3D12 blends with an undefined second source, Metal
        // refuses. The plain source factors are what such a shader can give.
        Err(Refused::Metal(why)) if why.contains("index(1)") => {
            let mut plain = *d;
            for t in &mut plain.blend {
                for f in [1, 2, 4, 5] {
                    t[f] = match t[f] {
                        16 => 3,
                        17 => 4,
                        18 => 5,
                        19 => 6,
                        v => v,
                    };
                }
            }
            make_once(device, &plain, first, fragment, gs)
        }
        other => other,
    }
}

fn make_once(
    device: &ProtocolObject<dyn MTLDevice>,
    d: &RenderDesc,
    first: &Stage,
    fragment: Option<&Stage>,
    gs: Option<&Stage>,
) -> Result<RenderPipeline, Refused> {
    // A geometry stage is emulated by a mesh pipeline: the vertex stage
    // as its object function, the geometry stage as its mesh function.
    let emulated = match (d.geometry, gs) {
        (false, _) => None,
        (true, None) => return Err(Refused::Geometry),
        (true, Some(g)) => Some(emulation_functions(first, g)?),
    };
    // A vertex stage with an input layout needs the stage-in function made
    // from it (Metal Shader Converter made none: refused).
    if d.inputs && !d.mesh && first.stage_in.is_none() {
        return Err(Refused::Inputs);
    }
    let n = (d.targets as usize).min(8);
    let formats: Vec<MTLPixelFormat> = d.formats[..n]
        .iter()
        .map(|&f| color_format(f).ok_or(Refused::Format(f)))
        .collect::<Result<_, _>>()?;
    let (depth, stencil) = depth_format(d.depth).ok_or(Refused::Format(d.depth))?;
    let samples = d.samples.max(1) as usize;
    let metal = |e: objc2::rc::Retained<objc2_foundation::NSError>| {
        Refused::Metal(e.localizedDescription().to_string())
    };
    // SAFETY: plain descriptor setters on fresh descriptors; the functions
    // are live, and attachment indices are below 8.
    unsafe {
        if d.mesh || emulated.is_some() {
            let desc = MTLMeshRenderPipelineDescriptor::new();
            if let Some((object, mesh)) = &emulated {
                desc.setObjectFunction(Some(object));
                desc.setMeshFunction(Some(mesh));
                if let Some(stage_in) = &first.stage_in {
                    let linked = MTLLinkedFunctions::new();
                    linked.setFunctions(Some(&NSArray::from_retained_slice(std::slice::from_ref(
                        stage_in,
                    ))));
                    desc.setObjectLinkedFunctions(Some(&linked));
                }
            } else {
                desc.setMeshFunction(Some(&first.function));
            }
            desc.setFragmentFunction(fragment.map(|f| &*f.function));
            for (i, &f) in formats.iter().enumerate() {
                set_target(
                    &desc.colorAttachments().objectAtIndexedSubscript(i),
                    f,
                    &d.blend[i],
                );
            }
            desc.setDepthAttachmentPixelFormat(depth);
            desc.setStencilAttachmentPixelFormat(stencil);
            desc.setRasterSampleCount(samples);
            device
                .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                    &desc,
                    MTLPipelineOption::None,
                    None,
                )
                .map_err(metal)
        } else {
            let desc = MTLRenderPipelineDescriptor::new();
            desc.setVertexFunction(Some(&first.function));
            if let (true, Some(stage_in)) = (d.inputs, &first.stage_in) {
                let linked = MTLLinkedFunctions::new();
                linked.setFunctions(Some(&NSArray::from_retained_slice(std::slice::from_ref(
                    stage_in,
                ))));
                desc.setVertexLinkedFunctions(Some(&linked));
            }
            desc.setFragmentFunction(fragment.map(|f| &*f.function));
            for (i, &f) in formats.iter().enumerate() {
                set_target(
                    &desc.colorAttachments().objectAtIndexedSubscript(i),
                    f,
                    &d.blend[i],
                );
            }
            desc.setDepthAttachmentPixelFormat(depth);
            desc.setStencilAttachmentPixelFormat(stencil);
            desc.setRasterSampleCount(samples);
            desc.setInputPrimitiveTopology(match d.topology {
                1 => MTLPrimitiveTopologyClass::Point,
                2 => MTLPrimitiveTopologyClass::Line,
                _ => MTLPrimitiveTopologyClass::Triangle,
            });
            device
                .newRenderPipelineStateWithDescriptor_error(&desc)
                .map_err(metal)
        }
    }
}
