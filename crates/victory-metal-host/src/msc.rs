//! DXIL to metallib with Apple's Metal Shader Converter, in this process
//! (`libmetalirconverter.dylib`, loaded when first needed, so the dylib still
//! loads where it is not installed). Settings as measured on the title's whole
//! shader cache (docs/metal/DECISIONS.md D8): macOS 26, Apple9.

use std::ffi::{CStr, c_char, c_void};
use std::sync::OnceLock;
use victory_metal_proto::RootParam;

/// Metal Shader Converter's geometry stage (`IRShaderStageGeometry`).
pub const STAGE_GEOMETRY: u32 = 7;

/// `flags` value of [`convert`]: no root signature.
pub const NO_ROOT_SIGNATURE: u32 = u32::MAX;

/// The entry point every converted shader gets.
pub const ENTRY: &str = "victory_main";
const ENTRY_C: &CStr = c"victory_main";
const GPU_APPLE9: u32 = 1009; // IRGPUFamilyApple9
const OS_MACOS: u32 = 0; // IROperatingSystem_macOS
const ROOT_SIGNATURE_1_1: u32 = 2; // IRRootSignatureVersion_1_1

#[repr(C)]
struct RootParameter1 {
    kind: u32,
    _pad: u32,
    /// The union: constants (register, space, count) or a descriptor
    /// (register, space, flags); VIctory uses no tables.
    u: [u32; 4],
    visibility: u32,
    _pad2: u32,
}

#[repr(C)]
struct RootSignatureDescriptor1 {
    num_parameters: u32,
    parameters: *const RootParameter1,
    num_static_samplers: u32,
    static_samplers: *const [u32; 13],
    flags: u32,
}

#[repr(C)]
struct Versioned {
    version: u32,
    desc: RootSignatureDescriptor1,
}

const _: () =
    assert!(std::mem::size_of::<RootParameter1>() == 32 && std::mem::size_of::<Versioned>() == 48);

type P = *mut c_void;

struct Api {
    object_from_dxil: unsafe extern "C" fn(*const u8, usize, u32) -> P,
    object_destroy: unsafe extern "C" fn(P),
    compiler_create: unsafe extern "C" fn() -> P,
    compiler_destroy: unsafe extern "C" fn(P),
    set_root_signature: unsafe extern "C" fn(P, P),
    set_gpu_family: unsafe extern "C" fn(P, u32),
    set_deployment: unsafe extern "C" fn(P, u32, *const c_char),
    set_entry: unsafe extern "C" fn(P, *const c_char),
    compile: unsafe extern "C" fn(P, *const c_char, P, *mut P) -> P,
    root_signature: unsafe extern "C" fn(*const Versioned, *mut P) -> P,
    root_signature_destroy: unsafe extern "C" fn(P),
    resource_count: unsafe extern "C" fn(P) -> usize,
    resource_locations: unsafe extern "C" fn(P, *mut ResourceLocation),
    metallib_create: unsafe extern "C" fn() -> P,
    metallib_destroy: unsafe extern "C" fn(P),
    get_metallib: unsafe extern "C" fn(P, u32, P) -> bool,
    metallib_size: unsafe extern "C" fn(P) -> usize,
    metallib_bytes: unsafe extern "C" fn(P, *mut u8) -> usize,
    error_code: unsafe extern "C" fn(P) -> u32,
    error_destroy: unsafe extern "C" fn(P),
    reflection_create: unsafe extern "C" fn() -> P,
    reflection_destroy: unsafe extern "C" fn(P),
    get_reflection: unsafe extern "C" fn(P, u32, P) -> bool,
    set_stage_in_mode: unsafe extern "C" fn(P, u32),
    enable_emulation: unsafe extern "C" fn(P, bool),
    copy_vertex_info: unsafe extern "C" fn(P, u32, *mut VersionedVs) -> bool,
    copy_compute_info: unsafe extern "C" fn(P, u32, *mut VersionedCs) -> bool,
    release_compute_info: unsafe extern "C" fn(*mut VersionedCs) -> bool,
    release_vertex_info: unsafe extern "C" fn(*mut VersionedVs) -> bool,
    copy_geometry_info: unsafe extern "C" fn(P, u32, *mut VersionedGs) -> bool,
    copy_mesh_info: unsafe extern "C" fn(P, u32, *mut VersionedMs) -> bool,
    release_mesh_info: unsafe extern "C" fn(*mut VersionedMs) -> bool,
    copy_amplification_info: unsafe extern "C" fn(P, u32, *mut VersionedAs) -> bool,
    release_amplification_info: unsafe extern "C" fn(*mut VersionedAs) -> bool,
    release_geometry_info: unsafe extern "C" fn(*mut VersionedGs) -> bool,
    synthesize_stage_in: unsafe extern "C" fn(P, P, *const VersionedLayout, P) -> bool,
}

/// One element of a vertex input layout, owned (the conversion runs on
/// another thread than the ring's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub name: String,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub step_rate: u32,
    pub class: u32,
}

/// `IRInputElementDescriptor1`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InputElement {
    index: u32,
    format: u32,
    slot: u32,
    offset: u32,
    step_rate: u32,
    class: u32,
}

/// `IRInputLayoutDescriptor1` inside `IRVersionedInputLayoutDescriptor`.
#[repr(C)]
struct VersionedLayout {
    version: u32,
    names: [*const c_char; 31],
    elements: [InputElement; 31],
    count: u32,
}

/// `IRVersionedCSInfo` (version 1: `IRCSInfo_1_0`).
#[repr(C)]
struct VersionedCs {
    version: u32,
    tg_size: [u32; 3],
}

/// `IRVersionedMSInfo` (version 1: `IRMSInfo_1_0`).
#[repr(C)]
struct VersionedMs {
    version: u32,
    max_vertex_output_count: u32,
    max_primitive_output_count: u32,
    primitive_topology: u32,
    max_payload_size_in_bytes: u32,
    num_threads: [u32; 3],
}

/// `IRVersionedASInfo` (version 1: `IRASInfo_1_0`).
#[repr(C)]
struct VersionedAs {
    version: u32,
    num_threads: [u32; 3],
    max_payload_size_in_bytes: u32,
}

/// `IRVersionedVSInfo` (version 1.0): the parts of a vertex stage's
/// reflection that geometry emulation needs.
#[repr(C)]
struct VersionedVs {
    version: u32,
    instance_id_index: i32,
    vertex_id_index: i32,
    vertex_output_size_in_bytes: u32,
    needs_draw_params: bool,
    vertex_inputs: *mut c_void,
    num_vertex_inputs: usize,
}

/// `IRVersionedGSInfo` (version 1.0).
#[repr(C)]
struct VersionedGs {
    version: u32,
    vertex_outputs: *mut c_void,
    num_vertex_outputs: usize,
    is_passthrough: bool,
    rt_array_index_record_id: i32,
    viewport_array_index_record_id: i32,
    input_primitive: u32,
    max_input_primitives_per_mesh_threadgroup: u32,
    max_payload_size_in_bytes: u32,
    instance_count: u32,
}

/// What a converted vertex or geometry stage says about its emulation
/// pipeline (`IRRuntimeGeometryPipelineConfig`'s inputs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Emulation {
    /// A vertex stage's output size per vertex.
    pub vertex_output_bytes: u32,
    /// A geometry stage's most input primitives per mesh threadgroup.
    pub max_primitives: u32,
    /// A geometry stage's payload size.
    pub payload_bytes: u32,
    /// A geometry stage's input primitive (`IRInputPrimitive`).
    pub input_primitive: u32,
}

const _: () = assert!(std::mem::size_of::<InputElement>() == 24);
const STAGE_IN_SEPARATE: u32 = 1; // IRStageInCodeGenerationModeUseSeparateStageInFunction

/// `Dl_info`.
#[repr(C)]
struct DlInfo {
    fname: *const c_char,
    fbase: P,
    sname: *const c_char,
    saddr: P,
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> P;
    fn dlsym(handle: P, name: *const c_char) -> P;
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
}

#[allow(clippy::missing_transmute_annotations)] // each field names its signature
fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let mut handle = std::ptr::null_mut();
        for path in [
            c"libmetalirconverter.dylib",
            c"/usr/local/lib/libmetalirconverter.dylib",
        ] {
            // SAFETY: plain dlopen of Apple's library (RTLD_NOW | RTLD_LOCAL).
            handle = unsafe { dlopen(path.as_ptr(), 0x2 | 0x4) };
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return Err(
                "libmetalirconverter.dylib not found (install Metal Shader Converter)".into(),
            );
        }
        macro_rules! sym {
            ($name:literal) => {{
                // SAFETY: looks up a function of the library just opened.
                let f = unsafe { dlsym(handle, $name.as_ptr()) };
                if f.is_null() {
                    return Err(format!("{:?} missing from libmetalirconverter", $name));
                }
                // SAFETY: the symbol is that C function; the field's type is its signature.
                unsafe { std::mem::transmute::<P, _>(f) }
            }};
        }
        Ok(Api {
            object_from_dxil: sym!(c"IRObjectCreateFromDXIL"),
            object_destroy: sym!(c"IRObjectDestroy"),
            compiler_create: sym!(c"IRCompilerCreate"),
            compiler_destroy: sym!(c"IRCompilerDestroy"),
            set_root_signature: sym!(c"IRCompilerSetGlobalRootSignature"),
            set_gpu_family: sym!(c"IRCompilerSetMinimumGPUFamily"),
            set_deployment: sym!(c"IRCompilerSetMinimumDeploymentTarget"),
            set_entry: sym!(c"IRCompilerSetEntryPointName"),
            compile: sym!(c"IRCompilerAllocCompileAndLink"),
            root_signature: sym!(c"IRRootSignatureCreateFromDescriptor"),
            root_signature_destroy: sym!(c"IRRootSignatureDestroy"),
            resource_count: sym!(c"IRRootSignatureGetResourceCount"),
            resource_locations: sym!(c"IRRootSignatureGetResourceLocations"),
            metallib_create: sym!(c"IRMetalLibBinaryCreate"),
            metallib_destroy: sym!(c"IRMetalLibBinaryDestroy"),
            get_metallib: sym!(c"IRObjectGetMetalLibBinary"),
            metallib_size: sym!(c"IRMetalLibGetBytecodeSize"),
            metallib_bytes: sym!(c"IRMetalLibGetBytecode"),
            error_code: sym!(c"IRErrorGetCode"),
            error_destroy: sym!(c"IRErrorDestroy"),
            reflection_create: sym!(c"IRShaderReflectionCreate"),
            reflection_destroy: sym!(c"IRShaderReflectionDestroy"),
            get_reflection: sym!(c"IRObjectGetReflection"),
            set_stage_in_mode: sym!(c"IRCompilerSetStageInGenerationMode"),
            enable_emulation: sym!(c"IRCompilerEnableGeometryAndTessellationEmulation"),
            copy_vertex_info: sym!(c"IRShaderReflectionCopyVertexInfo"),
            copy_compute_info: sym!(c"IRShaderReflectionCopyComputeInfo"),
            release_compute_info: sym!(c"IRShaderReflectionReleaseComputeInfo"),
            release_vertex_info: sym!(c"IRShaderReflectionReleaseVertexInfo"),
            copy_geometry_info: sym!(c"IRShaderReflectionCopyGeometryInfo"),
            copy_mesh_info: sym!(c"IRShaderReflectionCopyMeshInfo"),
            release_mesh_info: sym!(c"IRShaderReflectionReleaseMeshInfo"),
            copy_amplification_info: sym!(c"IRShaderReflectionCopyAmplificationInfo"),
            release_amplification_info: sym!(c"IRShaderReflectionReleaseAmplificationInfo"),
            release_geometry_info: sym!(c"IRShaderReflectionReleaseGeometryInfo"),
            synthesize_stage_in: sym!(c"IRMetalLibSynthesizeStageInFunction"),
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The file of the converter library in use: in the game process, the copy
/// D3DMetal loaded (its install name matches the leaf `dlopen`), else the
/// standalone one in `/usr/local/lib`. `None` when none is loaded.
pub fn library_path() -> Option<String> {
    let api = api().ok()?;
    // SAFETY: `dladdr` on the address of a function of the loaded library;
    // the name it returns lives while the library is loaded, which is for
    // good (it is never closed).
    unsafe {
        let mut info: DlInfo = std::mem::zeroed();
        (dladdr(api.compile as *const c_void, &mut info) != 0 && !info.fname.is_null())
            .then(|| CStr::from_ptr(info.fname).to_string_lossy().into_owned())
    }
}

/// A converted shader: its metallib, and for a vertex stage with an input
/// layout the metallib of its synthesized stage-in function.
pub struct Converted {
    pub metallib: Vec<u8>,
    pub stage_in: Option<Vec<u8>>,
    /// With emulation on: the reflection values the emulation pipeline needs.
    pub emulation: Emulation,
    /// A compute, mesh or amplification stage's threadgroup size (its
    /// `numthreads`), from the converter's reflection: what a dispatch runs
    /// per group (a mesh draw's mesh or object threads).
    pub threads: Option<[u32; 3]>,
}

/// `IRResourceLocation`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ResourceLocation {
    kind: u32,
    space: u32,
    slot: u32,
    offset: u32,
    size: u64,
    name: *const c_char,
}

const _: () = assert!(std::mem::size_of::<ResourceLocation>() == 32);

/// One entry of a root signature's top-level argument buffer, as Metal
/// Shader Converter lays it out: `IRResourceType` (0 table, 1 constants,
/// 2 CBV, 3 SRV, 4 UAV, 5 sampler), DXIL space and register, byte offset
/// and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub kind: u32,
    pub space: u32,
    pub slot: u32,
    pub offset: u32,
    pub size: u64,
}

/// The top-level argument buffer of this root signature, entry by entry
/// (`IRRootSignatureGetResourceLocations`).
pub fn top_level_layout(
    flags: u32,
    params: impl Iterator<Item = RootParam>,
    samplers: &[u8],
) -> Result<Vec<Location>, String> {
    let api = api()?;
    let params: Vec<RootParameter1> = params
        .map(|p| RootParameter1 {
            kind: p.kind,
            _pad: 0,
            u: [p.register, p.space, p.value, 0],
            visibility: p.visibility,
            _pad2: 0,
        })
        .collect();
    let samplers: Vec<[u32; 13]> = samplers
        .as_chunks::<52>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|i| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let desc = Versioned {
        version: ROOT_SIGNATURE_1_1,
        desc: RootSignatureDescriptor1 {
            num_parameters: params.len() as u32,
            parameters: params.as_ptr(),
            num_static_samplers: samplers.len() as u32,
            static_samplers: samplers.as_ptr(),
            flags,
        },
    };
    // SAFETY: the converter's documented calls; the arrays outlive them, the
    // locations array holds the count asked for, the root signature is
    // destroyed once.
    unsafe {
        let mut err = std::ptr::null_mut();
        let root = (api.root_signature)(&desc, &mut err);
        if root.is_null() {
            if !err.is_null() {
                (api.error_destroy)(err);
            }
            return Err("root signature refused".into());
        }
        let n = (api.resource_count)(root);
        let mut out = vec![
            ResourceLocation {
                kind: 0,
                space: 0,
                slot: 0,
                offset: 0,
                size: 0,
                name: std::ptr::null(),
            };
            n
        ];
        (api.resource_locations)(root, out.as_mut_ptr());
        (api.root_signature_destroy)(root);
        Ok(out
            .iter()
            .map(|l| Location {
                kind: l.kind,
                space: l.space,
                slot: l.slot,
                offset: l.offset,
                size: l.size,
            })
            .collect())
    }
}

/// The metallib of shader `dxil` for `stage` (`IRShaderStage`) with this
/// root signature.
pub fn convert(
    dxil: &[u8],
    stage: u32,
    flags: u32,
    params: impl Iterator<Item = RootParam>,
    samplers: &[u8],
    inputs: &[Input],
    emulation: bool,
) -> Result<Converted, String> {
    let api = api()?;
    let names: Vec<std::ffi::CString> = inputs
        .iter()
        .take(31)
        .map(|i| std::ffi::CString::new(i.name.as_str()).unwrap_or_default())
        .collect();
    let mut layout = VersionedLayout {
        version: 1,
        names: [std::ptr::null(); 31],
        elements: [InputElement::default(); 31],
        count: names.len() as u32,
    };
    for (k, i) in inputs.iter().take(31).enumerate() {
        layout.names[k] = names[k].as_ptr();
        layout.elements[k] = InputElement {
            index: i.index,
            format: i.format,
            slot: i.slot,
            offset: i.offset,
            step_rate: i.step_rate,
            class: i.class,
        };
    }
    let stage_in = !inputs.is_empty() && stage == victory_metal_proto::STAGE_VERTEX;
    let params: Vec<RootParameter1> = params
        .map(|p| RootParameter1 {
            kind: p.kind,
            _pad: 0,
            u: [p.register, p.space, p.value, 0],
            visibility: p.visibility,
            _pad2: 0,
        })
        .collect();
    let samplers: Vec<[u32; 13]> = samplers
        .as_chunks::<52>()
        .0
        .iter()
        .map(|c| {
            std::array::from_fn(|i| u32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let desc = Versioned {
        version: ROOT_SIGNATURE_1_1,
        desc: RootSignatureDescriptor1 {
            num_parameters: params.len() as u32,
            parameters: params.as_ptr(),
            num_static_samplers: samplers.len() as u32,
            static_samplers: samplers.as_ptr(),
            flags,
        },
    };
    // SAFETY: the converter's documented calls, each result checked, each
    // object destroyed once; the input arrays outlive the calls using them.
    unsafe {
        let mut err = std::ptr::null_mut();
        let root = (api.root_signature)(&desc, &mut err);
        if root.is_null() {
            let code = if err.is_null() {
                0
            } else {
                (api.error_code)(err)
            };
            if !err.is_null() {
                (api.error_destroy)(err);
            }
            return Err(format!("root signature refused (error {code})"));
        }
        let input = (api.object_from_dxil)(dxil.as_ptr(), dxil.len(), 0);
        let compiler = (api.compiler_create)();
        // `flags == NO_ROOT_SIGNATURE`: MSC's automatic layout (probes).
        if flags != NO_ROOT_SIGNATURE {
            (api.set_root_signature)(compiler, root);
        }
        // Geometry and tessellation emulation: a vertex stage becomes an
        // object function, a geometry stage a mesh function.
        (api.enable_emulation)(compiler, emulation);
        (api.set_gpu_family)(compiler, GPU_APPLE9);
        (api.set_deployment)(compiler, OS_MACOS, c"26.0.0".as_ptr());
        (api.set_entry)(compiler, ENTRY_C.as_ptr());
        if stage_in {
            (api.set_stage_in_mode)(compiler, STAGE_IN_SEPARATE);
        }
        let mut err = std::ptr::null_mut();
        let out = (api.compile)(compiler, std::ptr::null(), input, &mut err);
        let result = if out.is_null() {
            let code = if err.is_null() {
                0
            } else {
                (api.error_code)(err)
            };
            Err(format!("conversion refused (error {code})"))
        } else {
            let lib = (api.metallib_create)();
            let r = if (api.get_metallib)(out, stage, lib) {
                let mut bytes = vec![0u8; (api.metallib_size)(lib)];
                (api.metallib_bytes)(lib, bytes.as_mut_ptr());
                // The vertex stage's own stage-in function, from its
                // reflection and the pipeline's input layout.
                let mut made = Converted {
                    metallib: bytes,
                    stage_in: None,
                    emulation: Emulation::default(),
                    threads: None,
                };
                if stage == victory_metal_proto::STAGE_COMPUTE {
                    let reflection = (api.reflection_create)();
                    if (api.get_reflection)(out, stage, reflection) {
                        let mut c: VersionedCs = std::mem::zeroed();
                        if (api.copy_compute_info)(reflection, 1, &mut c) {
                            made.threads = Some(c.tg_size);
                            (api.release_compute_info)(&mut c);
                        }
                    }
                    (api.reflection_destroy)(reflection);
                }
                if stage == victory_metal_proto::STAGE_AMPLIFICATION || stage == victory_metal_proto::STAGE_MESH {
                    let reflection = (api.reflection_create)();
                    if (api.get_reflection)(out, stage, reflection) {
                        if stage == victory_metal_proto::STAGE_MESH {
                            let mut m: VersionedMs = std::mem::zeroed();
                            if (api.copy_mesh_info)(reflection, 1, &mut m) {
                                made.threads = Some(m.num_threads);
                                made.emulation.payload_bytes = m.max_payload_size_in_bytes;
                                (api.release_mesh_info)(&mut m);
                            }
                        } else {
                            let mut a: VersionedAs = std::mem::zeroed();
                            if (api.copy_amplification_info)(reflection, 1, &mut a) {
                                made.threads = Some(a.num_threads);
                                made.emulation.payload_bytes = a.max_payload_size_in_bytes;
                                (api.release_amplification_info)(&mut a);
                            }
                        }
                    }
                    (api.reflection_destroy)(reflection);
                }
                if emulation {
                    let reflection = (api.reflection_create)();
                    if (api.get_reflection)(out, stage, reflection) {
                        if stage == victory_metal_proto::STAGE_VERTEX {
                            let mut v: VersionedVs = std::mem::zeroed();
                            if (api.copy_vertex_info)(reflection, 1, &mut v) {
                                made.emulation.vertex_output_bytes = v.vertex_output_size_in_bytes;
                                (api.release_vertex_info)(&mut v);
                            }
                        } else if stage == STAGE_GEOMETRY {
                            let mut g: VersionedGs = std::mem::zeroed();
                            if (api.copy_geometry_info)(reflection, 1, &mut g) {
                                made.emulation.max_primitives =
                                    g.max_input_primitives_per_mesh_threadgroup;
                                made.emulation.payload_bytes = g.max_payload_size_in_bytes;
                                made.emulation.input_primitive = g.input_primitive;
                                (api.release_geometry_info)(&mut g);
                            }
                        }
                    }
                    (api.reflection_destroy)(reflection);
                }
                if stage_in {
                    let reflection = (api.reflection_create)();
                    let stage_in_lib = (api.metallib_create)();
                    if (api.get_reflection)(out, stage, reflection)
                        && (api.synthesize_stage_in)(compiler, reflection, &layout, stage_in_lib)
                    {
                        let mut s = vec![0u8; (api.metallib_size)(stage_in_lib)];
                        (api.metallib_bytes)(stage_in_lib, s.as_mut_ptr());
                        made.stage_in = Some(s);
                    }
                    (api.metallib_destroy)(stage_in_lib);
                    (api.reflection_destroy)(reflection);
                }
                Ok(made)
            } else {
                Err(format!(
                    "no metallib for stage {stage} in the converted object"
                ))
            };
            (api.metallib_destroy)(lib);
            (api.object_destroy)(out);
            r
        };
        if !err.is_null() {
            (api.error_destroy)(err);
        }
        (api.compiler_destroy)(compiler);
        (api.object_destroy)(input);
        (api.root_signature_destroy)(root);
        result
    }
}

#[cfg(test)]
mod layout_check {
    use super::*;
    use victory_metal_proto::TopLevel;

    /// `D3D12_STATIC_SAMPLER_DESC` as 13 dwords (point filter, wrap).
    fn sampler(register: u32) -> Vec<u8> {
        let words: [u32; 13] = [0, 1, 1, 1, 0, 1, 1, 0, 0, 0x7f7f_ffff, register, 0, 0];
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// DXC's `profile` compile of HLSL `source` (an `ms_6_5` mesh shader, say), or
    /// `None` with a note where the compiler is not there: the front end
    /// `VICTORY_HELPER_DXC` names, else `target/dxc-d3dmetal` (what
    /// `tools/macos/dxc-d3dmetal.sh` builds and `tools/macos/victory.sh` makes), over
    /// D3DMetal's `libdxcompiler` (`DXC_LIB`, else the one next to the Wine `WINE`
    /// names, else CrossOver's cache). `VICTORY_REQUIRE_MSC=1` makes a missing
    /// converter or compiler a failure, not a note.
    fn dxc(profile: &str, source: &str) -> Option<Vec<u8>> {
        let missing = |why: &str| -> Option<Vec<u8>> {
            assert!(
                std::env::var_os("VICTORY_REQUIRE_MSC").is_none(),
                "VICTORY_REQUIRE_MSC is set and {why}"
            );
            eprintln!("{why}: not checked");
            None
        };
        if api().is_err() {
            return missing("Metal Shader Converter is not installed");
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let helper = std::env::var_os("VICTORY_HELPER_DXC")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("target/dxc-d3dmetal"));
        if !helper.is_file() {
            return missing("no DXC front end (VICTORY_HELPER_DXC, tools/macos/dxc-d3dmetal.sh)");
        }
        let resources = "lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib";
        let lib = std::env::var_os("DXC_LIB")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let wine = std::env::var_os("WINE").map(std::path::PathBuf::from);
                let cache = std::env::var_os("HOME").map(|h| {
                    std::path::Path::new(&h).join("Library/Caches/victory-macos/target/wine-cx/bin/wine")
                });
                [wine, cache]
                    .into_iter()
                    .flatten()
                    .filter_map(|w| Some(w.parent()?.parent()?.join(resources)))
                    .find(|p| p.is_file())
            });
        let Some(lib) = lib else {
            return missing("no libdxcompiler (DXC_LIB)");
        };
        // One folder for each compile: tests run in parallel.
        static COMPILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "victory-msc-dxc-{}-{}",
            std::process::id(),
            COMPILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, out) = (dir.join("shader.hlsl"), dir.join("shader.dxil"));
        std::fs::write(&src, source).unwrap();
        let run = std::process::Command::new(helper)
            .env("DXC_LIB", lib)
            .args(["-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&src)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "DXC refused the {profile} source: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let dxil = std::fs::read(&out).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Some(dxil)
    }

    /// A compute stage's threadgroup size comes from the converter's
    /// reflection (needs Metal Shader Converter and a DXC front end, see
    /// [`dxc`]; passes with a note where they are missing).
    #[test]
    fn the_threadgroup_size_comes_from_the_reflection() {
        let Some(dxil) = dxc(
            "cs_6_0",
            "RWByteAddressBuffer u : register(u0);\n[numthreads(8, 4, 2)] void main(uint3 i : SV_DispatchThreadID) { u.Store(4 * i.x, i.y); }\n",
        ) else {
            return;
        };
        let uav = RootParam { kind: 4, register: 0, space: 0, value: 0, visibility: 0 };
        let made = convert(&dxil, victory_metal_proto::STAGE_COMPUTE, 0xc00, std::iter::once(uav), &[], &[], false).unwrap();
        assert_eq!(made.threads, Some([8, 4, 2]));
    }

    /// A mesh stage's `numthreads` come from the converter's reflection too
    /// (same requirements): the size a mesh draw of size 0 runs. Counts of
    /// one, a wave, the most D3D12 allows, and the multi-dimensional forms;
    /// with the root signature flags of compute (0xc00) and those the game
    /// converts graphics stages with (0xc01).
    #[test]
    fn the_mesh_threadgroup_size_comes_from_the_reflection() {
        for threads in ["1, 1, 1", "32, 1, 1", "128, 1, 1", "8, 4, 2", "16, 2, 1"] {
            let source = format!(
                "struct V {{ float4 p : SV_Position; }};\n[numthreads({threads})] [outputtopology(\"triangle\")]\nvoid main(uint t : SV_GroupIndex, out vertices V v[3], out indices uint3 i[1]) {{ SetMeshOutputCounts(3, 1); if (t < 3) v[t].p = float4(t, 0, 0, 1); if (t == 0) i[0] = uint3(0, 1, 2); }}\n"
            );
            let Some(dxil) = dxc("ms_6_5", &source) else {
                return;
            };
            let want: Vec<u32> = threads.split(", ").map(|n| n.parse().unwrap()).collect();
            for flags in [0xc00, 0xc01] {
                let made = convert(&dxil, victory_metal_proto::STAGE_MESH, flags, std::iter::empty(), &[], &[], false)
                    .unwrap_or_else(|e| panic!("numthreads({threads}), flags {flags:#x}: {e}"));
                assert_eq!(made.threads, Some([want[0], want[1], want[2]]), "numthreads({threads}), flags {flags:#x}");
                assert_eq!(made.emulation.payload_bytes, 0, "numthreads({threads}): a mesh stage without a payload");
            }
        }
    }

    /// An amplification stage's `numthreads` and payload size, and the mesh
    /// stage that takes the payload: the sizes a pipeline with an object
    /// stage needs (the object threads of a dispatch, the payload memory of
    /// the pipeline).
    #[test]
    fn the_amplification_stage_reflects_its_threads_and_payload() {
        let payload = "struct Payload { uint count; float4 data[3]; };\n";
        let amplification = format!(
            "{payload}groupshared Payload shared_payload;\n[numthreads(16, 2, 1)] void main(uint t : SV_GroupIndex) {{ shared_payload.count = t; shared_payload.data[t % 3] = float4(t, 0, 0, 1); DispatchMesh(2, 1, 1, shared_payload); }}\n"
        );
        let mesh = format!(
            "{payload}struct V {{ float4 p : SV_Position; }};\n[numthreads(64, 1, 1)] [outputtopology(\"triangle\")]\nvoid main(uint t : SV_GroupIndex, in payload Payload pl, out vertices V v[3], out indices uint3 i[1]) {{ SetMeshOutputCounts(3, 1); if (t < 3) v[t].p = pl.data[t]; if (t == 0) i[0] = uint3(0, 1, 2); }}\n"
        );
        let (Some(a), Some(m)) = (dxc("as_6_5", &amplification), dxc("ms_6_5", &mesh)) else {
            return;
        };
        let a = convert(&a, victory_metal_proto::STAGE_AMPLIFICATION, 0xc01, std::iter::empty(), &[], &[], false).unwrap();
        assert_eq!(a.threads, Some([16, 2, 1]), "the amplification stage's numthreads");
        // The payload the stage declares (a dword and three float4s: 52 bytes), as the converter counts it.
        assert!(a.emulation.payload_bytes >= 52, "{} bytes", a.emulation.payload_bytes);
        let m = convert(&m, victory_metal_proto::STAGE_MESH, 0xc01, std::iter::empty(), &[], &[], false).unwrap();
        assert_eq!(m.threads, Some([64, 1, 1]), "the mesh stage's numthreads");
        assert_eq!(
            m.emulation.payload_bytes, a.emulation.payload_bytes,
            "the mesh stage reads the payload the amplification stage writes"
        );
    }

    /// A known limit (docs/metal/COMPATIBILITY.md): the converter refuses
    /// `WaveSize(64)` and takes 32, so a console wave of 64 lanes has to reach
    /// it as two waves of 32 (`Options::host_wave32`). Needs the same as the
    /// reflection tests.
    #[test]
    fn a_wave_size_of_64_is_refused_and_32_is_taken() {
        for (size, taken) in [(32, true), (64, false)] {
            let source = format!(
                "RWByteAddressBuffer u : register(u0);\n[WaveSize({size})] [numthreads(64, 1, 1)] void main(uint i : SV_DispatchThreadID) {{ u.Store(4 * i, WaveGetLaneIndex()); }}\n"
            );
            let Some(dxil) = dxc("cs_6_6", &source) else {
                return;
            };
            let uav = RootParam { kind: 4, register: 0, space: 0, value: 0, visibility: 0 };
            let made = convert(&dxil, victory_metal_proto::STAGE_COMPUTE, 0xc00, std::iter::once(uav), &[], &[], false);
            assert_eq!(made.is_ok(), taken, "WaveSize({size}): {:?}", made.map(|m| m.threads));
        }
    }

    /// `TopLevel::new` gives the offsets the converter gives, on root
    /// signatures of every mix of constants (odd and even dword counts),
    /// root views and static samplers (needs Metal Shader Converter; passes
    /// with a note where it is not installed).
    #[test]
    fn the_layout_rule_matches_the_converter() {
        if api().is_err() {
            eprintln!("Metal Shader Converter not installed: not checked");
            return;
        }
        // A small deterministic generator: 300 root signatures.
        let mut seed = 0x9e37_79b9_u32;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        for case in 0..300 {
            let count = next(7);
            let params: Vec<RootParam> = (0..count)
                .map(|i| {
                    let kind = 1 + next(4);
                    RootParam {
                        kind,
                        register: i,
                        space: kind,
                        value: if kind == RootParam::CONSTANTS {
                            1 + next(9)
                        } else {
                            0
                        },
                        visibility: 0,
                    }
                })
                .collect();
            let samplers: Vec<u8> = (0..next(3)).flat_map(sampler).collect();
            let got = top_level_layout(0xc00, params.iter().copied(), &samplers).unwrap();
            let ours = TopLevel::new(
                params.iter().map(|p| (p.kind, p.value)),
                !samplers.is_empty(),
            );
            let theirs: Vec<u32> = got
                .iter()
                .filter(|l| l.kind != 0)
                .map(|l| l.offset)
                .collect();
            let table = got.iter().find(|l| l.kind == 0).map(|l| l.offset);
            assert_eq!(
                (ours.offsets.clone(), ours.samplers),
                (theirs, table),
                "case {case}: {params:?}"
            );
            let end = got
                .iter()
                .map(|l| l.offset as u64 + l.size)
                .max()
                .unwrap_or(0);
            assert!(u64::from(ours.size) >= end, "case {case}");
        }
    }
}
