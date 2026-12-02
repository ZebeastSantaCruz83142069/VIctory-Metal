//! macOS port: the emitter's own DXIL through Apple's Metal Shader Converter
//! (`victory_metal_host::msc`, the code the native path converts with), where
//! the converter is installed (`/usr/local/lib/libmetalirconverter.dylib`, or
//! the copy D3DMetal ships on the library path); each test passes with a note
//! where it is not (`VICTORY_REQUIRE_MSC=1` makes that a failure, so a run
//! that has to check can say so). No game and no game data: the programs are
//! the emitter's own test fixtures.
//!
//! What the native path takes from the converter besides the metallib is its
//! reflection: a mesh draw whose group size the title recorded as 0 runs the
//! mesh stage's `numthreads` (`Converted::threads`, docs/metal/RENDER_PATH.md).
//! The emitter writes that number into its own hand-made DXIL metadata, so
//! the check is that the converter reads back what the emitter wrote.

use victory_metal_host::msc::{self, Converted};
use victory_metal_proto::{RootParam, STAGE_COMPUTE, STAGE_MESH};

/// The flags the game converts its graphics stages with
/// (`native_metal::send_stage`).
const GRAPHICS_FLAGS: u32 = 0xc01;

/// Whether the converter is installed; where it is not, a note, or with
/// `VICTORY_REQUIRE_MSC=1` a failure (a skipped test checks nothing).
fn installed() -> bool {
    let there = msc::library_path().is_some();
    if !there {
        assert!(
            std::env::var_os("VICTORY_REQUIRE_MSC").is_none(),
            "VICTORY_REQUIRE_MSC is set and Metal Shader Converter is not installed"
        );
        eprintln!("Metal Shader Converter is not installed: not checked");
    }
    there
}

/// Converts `dxil` as `stage` without root parameters, or `None` (and a
/// note) where the converter is not installed.
fn convert(dxil: &[u8], stage: u32) -> Option<Result<Converted, String>> {
    if !installed() {
        return None;
    }
    Some(msc::convert(
        dxil,
        stage,
        GRAPHICS_FLAGS,
        std::iter::empty(),
        &[],
        &[],
        false,
    ))
}

/// The converter reflects the emitter's mesh group size, whatever it is: the
/// native path draws a mesh dispatch of size 0 with it.
#[test]
fn the_converter_reflects_the_mesh_threads_the_emitter_wrote() {
    for threads in [32, 64, 96, 128] {
        let ms = super::tests::triangle_mesh_threads(super::tests::TRIANGLE, threads).unwrap();
        let Some(made) = convert(&ms.dxil, STAGE_MESH) else {
            return;
        };
        let made = made.unwrap_or_else(|e| panic!("{threads} threads: {e}"));
        assert_eq!(
            made.threads,
            Some([threads, 1, 1]),
            "{threads} threads: the converter's reflection"
        );
        assert!(!made.metallib.is_empty(), "{threads} threads: no metallib");
        // A mesh stage declares no payload (the amplification stage's).
        assert_eq!(made.emulation.payload_bytes, 0, "{threads} threads");
    }
}

/// The root parameters the host root signature declares for a translation
/// (`pipeline::host`, as `tools/metal/msc-smoke` lists them): its user data
/// as root constants, then its root SRVs, volatile.
fn root_params(l: &super::lower::Lowered) -> Vec<RootParam> {
    let dwords = l
        .user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .next_multiple_of(4);
    let mut params = Vec::new();
    if dwords > 0 {
        params.push(RootParam {
            kind: RootParam::CONSTANTS,
            register: 0,
            space: super::USER_DATA_SPACE,
            value: dwords,
            visibility: 0,
        });
    }
    for &slot in &l.root_srvs {
        params.push(RootParam {
            kind: RootParam::SRV,
            register: u32::from(slot),
            space: super::ROOT_CBV_SPACE,
            value: 2, // D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
            visibility: 0,
        });
    }
    params
}

/// The converter takes the programs `Options::typed_gap` makes (the table
/// reads, shifts, masks, adds and the size subtract are plain DXIL) and
/// reflects their group; the GPU run of the same programs on folded views is
/// `tools/metal/msc-probes/run.sh fold`.
#[test]
fn the_converter_takes_the_typed_gap_programs() {
    for (typed, size) in [(true, true), (true, false), (false, true)] {
        let l = super::typed_buffer_tests::read_lowered(typed, size, true);
        if !installed() {
            return;
        }
        let made = msc::convert(
            &l.dxil,
            STAGE_COMPUTE,
            0xc00,
            root_params(&l).into_iter(),
            &[],
            &[],
            false,
        )
        .unwrap_or_else(|e| panic!("typed {typed}, size {size}: {e}"));
        assert_eq!(made.threads, Some([32, 1, 1]), "typed {typed}, size {size}");
    }
}

/// With `VICTORY_DXIL_OUT=<folder>`: writes the emitter's one-triangle mesh
/// program (32 threads) as `emitted_ms.dxil`, for
/// `tools/metal/msc-smoke/run-mesh.sh`, which draws it through the native
/// path with the pixel stage of `tools/metal/msc-probes/hlsl/ps_flat.hlsl`. The triangle covers the
/// whole target. Without the variable the test checks nothing and passes.
#[test]
fn writes_the_emitters_mesh_program_for_the_wine_test() {
    let Some(dir) = std::env::var_os("VICTORY_DXIL_OUT") else {
        return;
    };
    let ms = super::tests::triangle_mesh_threads(super::tests::TRIANGLE, 32).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(std::path::Path::new(&dir).join("emitted_ms.dxil"), &ms.dxil).unwrap();
}
