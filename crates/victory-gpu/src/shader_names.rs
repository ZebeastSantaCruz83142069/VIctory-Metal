//! mac: `VICTORY_SHADER_NAMES=1` (diagnostics, log only): every shader container the title passes is logged once with
//! the name of its program, as `shader named stage=compute hash=<16 hex> program=CS_Foo name=CS_Foo_1a2b3c4d_Wrapped`.
//!
//! The title's containers hold their entry point's name: `<Program>_<8 hex digits>_Wrapped` (`CS_RaytracingResolve_..`,
//! `crate::render_size`, `crate::ray_skip` and `crate::uav_watch` already find single programs by it). The `GPU_TIMES`
//! and `PIPE_NAMES` reports name shaders by hash only, and a hash is what the next run needs too (a hash is the
//! container's BLAKE3, the same in every run and build), so one run with this switch gives a table
//! (`grep 'shader named'`) for reading any profile or fault line.

/// The name of the program in shader container `container`: the entry point's `<Program>_<8 hex>_Wrapped`, else the
/// first identifier that starts like one of the title's programs (`CS_`, `PS_`, `VS_`, `MS_`, `AS_`, ...).
/// Returns `(program, name)`: the program without its variant, and the whole name.
pub(crate) fn program_name(container: &[u8]) -> Option<(String, String)> {
    let part = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    // The span of the identifier around `at`.
    let around = |at: usize, len: usize| {
        let start = container[..at].iter().rposition(|&b| !part(b)).map_or(0, |i| i + 1);
        let end = container[at + len..].iter().position(|&b| !part(b)).map_or(container.len(), |i| at + len + i);
        String::from_utf8_lossy(&container[start..end]).into_owned()
    };
    const WRAPPED: &[u8] = b"_Wrapped";
    let name = match container.windows(WRAPPED.len()).position(|w| w == WRAPPED) {
        Some(at) => around(at, WRAPPED.len()),
        None => {
            const STARTS: [&[u8]; 8] = [b"CS_", b"PS_", b"VS_", b"MS_", b"AS_", b"GS_", b"HS_", b"DS_"];
            let at = container.windows(3).enumerate().find_map(|(i, w)| {
                let begins = i == 0 || !part(container[i - 1]);
                (begins && STARTS.contains(&w)).then_some(i)
            })?;
            around(at, 3)
        }
    };
    if name.len() < 4 {
        return None;
    }
    let base = name.strip_suffix("_Wrapped").unwrap_or(&name);
    let program = match base.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => head,
        _ => base,
    }
    .to_owned();
    Some((program, name))
}

/// Whether the switch is on.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SHADER_NAMES"))
}

/// A container seen the first time, `hash` as logged: its name is logged. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if !on() {
        return;
    }
    if let Some((program, name)) = program_name(container) {
        tracing::info!(stage, hash, program = %program, name = %name, "shader named");
    } else {
        tracing::info!(stage, hash, "shader named: no name in the container");
    }
}

#[cfg(test)]
mod tests {
    use super::program_name;

    #[test]
    fn the_entry_point_names_the_program_and_its_variant() {
        let mut c = vec![0u8, 1, 2, b'x'];
        c.extend_from_slice(b"\0CS_RaytracingResolve_0a1B2c3d_Wrapped\0tail");
        let (program, name) = program_name(&c).expect("a name");
        assert_eq!(program, "CS_RaytracingResolve");
        assert_eq!(name, "CS_RaytracingResolve_0a1B2c3d_Wrapped");
    }

    #[test]
    fn a_name_without_a_variant_is_its_own_program() {
        let (program, name) = program_name(b"junk\x01PS_Sky_Wrapped\x00").expect("a name");
        assert_eq!(program, "PS_Sky");
        assert_eq!(name, "PS_Sky_Wrapped");
    }

    #[test]
    fn without_the_wrapped_suffix_a_stage_prefix_finds_the_name() {
        let (program, _) = program_name(b"\x00\x00MS_Terrain_Chunk\x00zz").expect("a name");
        assert_eq!(program, "MS_Terrain_Chunk");
        // `CS_` inside a longer word is not a start.
        assert!(program_name(b"xxLOCS_here\x00 nothing").is_none());
    }

    #[test]
    fn a_container_with_no_name_has_none() {
        assert!(program_name(&[0u8, 1, 2, 3, 4, 5]).is_none());
        assert!(program_name(b"").is_none());
    }
}
