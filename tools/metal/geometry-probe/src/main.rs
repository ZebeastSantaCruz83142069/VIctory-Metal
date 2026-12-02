//! Geometry emulation probe: for each vertex shader container given,
//! builds VIctory's rectangle geometry shader for it, converts both with
//! Metal Shader Converter's emulation on, and tries the mesh pipeline
//! (object = vertex, mesh = geometry) that `IRRuntimeNewGeometryEmulationPipeline`
//! builds. Prints what each step did.

use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use std::ptr::NonNull;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary, MTLMeshRenderPipelineDescriptor,
    MTLPipelineOption, MTLPixelFormat,
};
use victory_metal_host::msc::{self, NO_ROOT_SIGNATURE, STAGE_GEOMETRY};

const STAGE_VERTEX: u32 = 1;

fn main() {
    let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
    for path in std::env::args().skip(1) {
        let vs = std::fs::read(&path).expect("read");
        println!("== {path} ({} bytes)", vs.len());
        let gs = match victory_shader::emit::rectangle_gs(&vs) {
            Ok(g) => g,
            Err(e) => {
                println!("  rectangle_gs: {e}");
                continue;
            }
        };
        println!("  rectangle_gs: {} bytes of DXIL", gs.len());
        let convert = |dxil: &[u8], stage: u32, what: &str| {
            match msc::convert(dxil, stage, NO_ROOT_SIGNATURE, std::iter::empty(), &[], &[], true) {
                Ok(c) => {
                    println!(
                        "  {what}: converted, {} bytes of metallib, reflection {:?}",
                        c.metallib.len(),
                        c.emulation
                    );
                    Some((c.metallib, c.emulation))
                }
                Err(e) => {
                    println!("  {what}: {e}");
                    None
                }
            }
        };
        let (Some((vlib, vinfo)), Some((glib, ginfo))) =
            (convert(&vs, STAGE_VERTEX, "vertex (object)"), convert(&gs, STAGE_GEOMETRY, "geometry (mesh)"))
        else {
            continue;
        };
        let load = |bytes: &[u8]| -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
            match device.newLibraryWithData_error(&DispatchData::from_bytes(bytes)) {
                Ok(l) => Some(l),
                Err(e) => {
                    println!("  library: {}", e.localizedDescription());
                    None
                }
            }
        };
        let (Some(vl), Some(gl)) = (load(&vlib), load(&glib)) else { continue };
        let names = |l: &ProtocolObject<dyn MTLLibrary>| {
            l.functionNames().iter().map(|n| n.to_string()).collect::<Vec<_>>()
        };
        println!("  vertex library functions: {:?}", names(&vl));
        println!("  geometry library functions: {:?}", names(&gl));
        // The runtime's recipe: the vertex function is "<DXIL entry>.dxil_irconverter_object_shader"
        // with tessellationEnabled = false; the geometry function gets
        // vertex_shader_output_size_fc = the vertex stage's output size.
        let constants = MTLFunctionConstantValues::new();
        let mut off = false;
        let mut size = vinfo.vertex_output_bytes as i32;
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
            .map_err(|e| println!("  object function: {}", e.localizedDescription()))
            .ok();
        // SAFETY: as above.
        unsafe {
            constants.setConstantValue_type_withName(
                NonNull::from(&mut size).cast(),
                MTLDataType::Int,
                &NSString::from_str("vertex_shader_output_size_fc"),
            );
        }
        let mesh = gl
            .newFunctionWithName_constantValues_error(&NSString::from_str(msc::ENTRY), &constants)
            .map_err(|e| println!("  mesh function: {}", e.localizedDescription()))
            .ok();
        let _ = ginfo;
        println!("  object function: {}, mesh function: {}", object.is_some(), mesh.is_some());
        let (Some(object), Some(mesh)) = (object, mesh) else { continue };
        // SAFETY: plain setters on a fresh descriptor with live functions.
        unsafe {
            let desc = MTLMeshRenderPipelineDescriptor::new();
            desc.setObjectFunction(Some(&object));
            desc.setMeshFunction(Some(&mesh));
            // Metal wants a fragment function; the probe's writes a constant.
            let source = "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 f() { return float4(1.0); }\n";
            let fragment = device
                .newLibraryWithSource_options_error(&NSString::from_str(source), None)
                .ok()
                .and_then(|l| l.newFunctionWithName(&NSString::from_str("f")));
            desc.setFragmentFunction(fragment.as_deref());
            desc.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
            match device.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::None,
                None,
            ) {
                Ok(_) => println!("  mesh pipeline: MADE"),
                Err(e) => println!("  mesh pipeline: {}", e.localizedDescription()),
            }
        }
    }
}
