//! mac: what `VICTORY_ALPHA_LIGHT` (`crate::alpha_light`) is told, which
//! program it follows, and its pass's shader and constants. Plain std, so
//! its tests run everywhere.

// Used by `crate::alpha_light`, which is only built for Windows.
#![cfg_attr(not(windows), allow(dead_code))]

/// What is done to the alpha light volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    /// `0`: every texel cleared.
    Clear,
    /// `<scale>`: every texel multiplied (above 0 and not 1).
    Scale(f32),
}

impl Mode {
    /// The pass's scale: 0 clears.
    pub(crate) fn scale(self) -> f32 {
        match self {
            Mode::Clear => 0.0,
            Mode::Scale(s) => s,
        }
    }
}

/// The mode `value` of `VICTORY_ALPHA_LIGHT` asks for, and whether it was
/// understood. Unset or empty: off. `0`: [`Mode::Clear`]. A finite number
/// above 0: [`Mode::Scale`], except `1`, which changes nothing and so is
/// off. `off` is off too. Anything else is not understood (off).
pub(crate) fn mode(value: Option<&str>) -> (Option<Mode>, bool) {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() || value.eq_ignore_ascii_case("off") {
        return (None, true);
    }
    match value.parse::<f32>() {
        Ok(0.0) => (Some(Mode::Clear), true),
        Ok(1.0) => (None, true),
        Ok(s) if s.is_finite() && s > 0.0 => (Some(Mode::Scale(s)), true),
        _ => (None, false),
    }
}

/// The program after which the volume is cleared or scaled, by the start
/// of its name (shader containers hold their program's name, followed by a
/// part of their own and `_Wrapped`): the last of the alpha lighting chain
/// that writes the volume. In capture-8 (`notes/picture-next.md`, "Fog
/// indirect input") `CS_ShadeAlpha` writes the volume, only
/// `CS_VarianceFilterAlpha` reads it, into its own images, and
/// `CS_SpatialFilterAlpha` reads those and writes the volume again; the fog
/// gathers (`CS_Gather_Classified_*`), particles and the textured
/// transparent pass read it after that. So one pass after this program
/// leaves no reader with what the chain wrote.
pub(crate) const PROGRAM: &[u8] = b"CS_SpatialFilterAlpha";

/// Where that program writes the volume (32x16x64 R11G11B10_FLOAT, #3082
/// in capture-8): root parameter and place in its table, in dwords, as
/// its used-resource list names it (`shader-info`, capture-8's program
/// `CS_SpatialFilterAlpha_08e7839f`, hash 0b922bb75dab88ed). Its other
/// output, (1, 16), is an R8G8B8A8_UNORM volume of the same size, left
/// alone.
pub(crate) const VOLUME: (u8, u32) = (1, 24);

/// The DXGI format the volume is (R11G11B10_FLOAT): the pass reads its
/// texels as 32-bit integers in this layout.
pub(crate) const FORMAT: u32 = 26;

/// Whether the program of shader container `container` (compute) is the
/// one the pass follows.
pub(crate) fn follows(stage: &str, container: &[u8]) -> bool {
    stage == "compute" && container.windows(PROGRAM.len()).any(|w| w == PROGRAM)
}

/// The line said once when the host device is ready, while the switch is on.
pub(crate) fn start_line(mode: Mode) -> String {
    let what = match mode {
        Mode::Clear => "cleared".to_owned(),
        Mode::Scale(s) => format!("multiplied by {s}"),
    };
    format!(
        "VICTORY_ALPHA_LIGHT: the ray-traced alpha light volume is {what} after each dispatch of \
         CS_SpatialFilterAlpha (its fog, glass, hair and particles light without the sky light \
         missed rays leave there)"
    )
}

/// The line said the first time the pass records.
pub(crate) fn first_line(mode: Mode, size: [u32; 3], format: u32) -> String {
    let what = match mode {
        Mode::Clear => "clears".to_owned(),
        Mode::Scale(s) => format!("multiplies by {s}"),
    };
    let [w, h, d] = size;
    format!(
        "VICTORY_ALPHA_LIGHT: first pass after CS_SpatialFilterAlpha: {what} its volume at table place \
         {:?} ({w}x{h}x{d}, format {format})",
        VOLUME
    )
}

/// Dwords of the pass's constants: scale, width, height, depth.
pub(crate) const CONSTANTS: usize = 4;

/// The pass's root constants.
pub(crate) fn constants(scale: f32, size: [u32; 3]) -> [u32; CONSTANTS] {
    [scale.to_bits(), size[0], size[1], size[2]]
}

/// Threads of a group along each axis (`numthreads` in [`SOURCE`]).
pub(crate) const GROUP: u32 = 4;

/// The pass: each texel of the volume, read as a 32-bit integer
/// (R11G11B10_FLOAT: red in bits 0-10 and green in 11-21 with 6 mantissa
/// bits, blue in 22-31 with 5; 5 exponent bits, bias 15, no sign), cleared
/// or scaled. Kept to what Wine's HLSL compiler takes (`crate::ambient_set`
/// says what): sizes are constants, no `GetDimensions`, no `f32tof16`.
/// `unpack_part` and `pack_part` below are the same arithmetic in Rust, for
/// the tests.
pub(crate) const SOURCE: &str = r#"
cbuffer Alpha : register(b0) {
    float scale; uint width; uint height; uint depth;
};
RWTexture3D<uint> light : register(u0);
// One part, of `bits` mantissa bits under a 5-bit exponent.
float unpack_part(uint v, uint bits) {
    uint m = v & ((1u << bits) - 1u);
    uint e = v >> bits;
    if (e == 0u) return (float)m * exp2(-14.0 - (float)bits);
    if (e == 31u) {
        if (m == 0u) return 65000.0;
        return 0.0;
    }
    return (1.0 + (float)m / (float)(1u << bits)) * exp2((float)e - 15.0);
}
uint pack_part(float x, uint bits) {
    if (!(x > 0.0)) return 0u;
    x = min(x, (2.0 - exp2(-(float)bits)) * 32768.0);
    if (x < exp2(-14.0)) return min((uint)round(x * exp2(14.0 + (float)bits)), 1u << bits);
    uint r = asuint(x) + (1u << (22u - bits));
    return (((r >> 23) - 112u) << bits) | ((r >> (23u - bits)) & ((1u << bits) - 1u));
}
[numthreads(4, 4, 4)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height || at.z >= depth) return;
    if (scale <= 0.0) {
        light[at] = 0u;
        return;
    }
    uint v = light[at];
    float r = unpack_part(v & 2047u, 6u);
    float g = unpack_part((v >> 11) & 2047u, 6u);
    float b = unpack_part(v >> 22, 5u);
    light[at] = pack_part(r * scale, 6u) | (pack_part(g * scale, 6u) << 11) | (pack_part(b * scale, 5u) << 22);
}
"#;

/// [`SOURCE`]'s `unpack_part`.
#[cfg(test)]
fn unpack_part(v: u32, bits: u32) -> f32 {
    let m = v & ((1 << bits) - 1);
    let e = v >> bits;
    if e == 0 {
        return m as f32 * (-14.0 - bits as f32).exp2();
    }
    if e == 31 {
        return if m == 0 { 65000.0 } else { 0.0 };
    }
    (1.0 + m as f32 / (1u32 << bits) as f32) * (e as f32 - 15.0).exp2()
}

/// [`SOURCE`]'s `pack_part`.
// Written as the shader's `!(x > 0.0)`: zero, negative and NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
#[cfg(test)]
fn pack_part(x: f32, bits: u32) -> u32 {
    if !(x > 0.0) {
        return 0;
    }
    let x = x.min((2.0 - (-(bits as f32)).exp2()) * 32768.0);
    if x < (-14.0f32).exp2() {
        return ((x * (14.0 + bits as f32).exp2()).round() as u32).min(1 << bits);
    }
    let r = x.to_bits() + (1 << (22 - bits));
    (((r >> 23) - 112) << bits) | ((r >> (23 - bits)) & ((1 << bits) - 1))
}

/// [`SOURCE`]'s `main` for one texel.
#[cfg(test)]
fn texel(v: u32, scale: f32) -> u32 {
    if scale <= 0.0 {
        return 0;
    }
    let r = unpack_part(v & 2047, 6);
    let g = unpack_part((v >> 11) & 2047, 6);
    let b = unpack_part(v >> 22, 5);
    pack_part(r * scale, 6) | (pack_part(g * scale, 6) << 11) | (pack_part(b * scale, 5) << 22)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_empty_and_off_are_off() {
        for v in [None, Some(""), Some("  "), Some("off"), Some("OFF")] {
            assert_eq!(mode(v), (None, true), "{v:?}");
        }
    }

    #[test]
    fn zero_clears() {
        for v in ["0", " 0 ", "0.0", "-0"] {
            assert_eq!(mode(Some(v)), (Some(Mode::Clear), true), "{v}");
        }
        assert_eq!(Mode::Clear.scale(), 0.0);
    }

    #[test]
    fn a_number_scales() {
        assert_eq!(mode(Some("0.25")), (Some(Mode::Scale(0.25)), true));
        assert_eq!(mode(Some("2")), (Some(Mode::Scale(2.0)), true));
        assert_eq!(Mode::Scale(0.25).scale(), 0.25);
    }

    #[test]
    fn one_changes_nothing_so_is_off() {
        assert_eq!(mode(Some("1")), (None, true));
        assert_eq!(mode(Some("1.0")), (None, true));
    }

    #[test]
    fn others_are_not_understood() {
        for v in ["-0.5", "nan", "inf", "on", "yes", "0.25x"] {
            assert_eq!(mode(Some(v)), (None, false), "{v}");
        }
    }

    #[test]
    fn follows_only_the_spatial_filter_compute_program() {
        let mut container = b"\0\0PSV0....CS_SpatialFilterAlpha_08e7839f_Wrapped\0".to_vec();
        assert!(follows("compute", &container));
        assert!(!follows("pixel", &container));
        // The chain's other programs and look-alikes are not followed.
        for other in [
            &b"CS_ShadeAlpha_68a7b5b7_Wrapped"[..],
            b"CS_VarianceFilterAlpha_b92710bc_Wrapped",
            b"CS_GatherAndShadeAlpha_Fallback_2ac320bb_Wrapped",
            b"CS_SpatialFilterAlph",
        ] {
            container = other.to_vec();
            assert!(!follows("compute", &container), "{}", String::from_utf8_lossy(other));
        }
    }

    #[test]
    fn constants_in_declared_order() {
        assert_eq!(constants(0.25, [32, 16, 64]), [0.25f32.to_bits(), 32, 16, 64]);
        assert_eq!(constants(0.0, [1, 2, 3])[0], 0);
    }

    #[test]
    fn every_finite_part_round_trips() {
        for bits in [6, 5] {
            for v in 0..(31 << bits) {
                let x = unpack_part(v, bits);
                assert_eq!(pack_part(x, bits), v, "bits {bits} value {v:#x} = {x}");
            }
        }
    }

    #[test]
    fn parts_match_their_known_values() {
        // 1.0: exponent 15, mantissa 0.
        assert_eq!(unpack_part(15 << 6, 6), 1.0);
        assert_eq!(unpack_part(15 << 5, 5), 1.0);
        // The largest finite values.
        assert_eq!(unpack_part((30 << 6) | 63, 6), 65024.0);
        assert_eq!(unpack_part((30 << 5) | 31, 5), 64512.0);
        // The smallest normal and the largest subnormal.
        assert_eq!(unpack_part(1 << 6, 6), (-14.0f32).exp2());
        assert_eq!(unpack_part(63, 6), 63.0 * (-20.0f32).exp2());
        // Infinity holds a large value, NaN none.
        assert_eq!(unpack_part(31 << 6, 6), 65000.0);
        assert_eq!(unpack_part((31 << 6) | 1, 6), 0.0);
    }

    #[test]
    fn packing_clamps_and_rounds() {
        assert_eq!(pack_part(0.0, 6), 0);
        assert_eq!(pack_part(-3.0, 6), 0);
        assert_eq!(pack_part(f32::NAN, 6), 0);
        assert_eq!(pack_part(1e9, 6), (30 << 6) | 63);
        assert_eq!(pack_part(f32::INFINITY, 5), (30 << 5) | 31);
        // 1 + 1/128 is halfway between 1 and 1 + 1/64: rounds up.
        assert_eq!(pack_part(1.0 + 1.0 / 128.0, 6), (15 << 6) | 1);
        assert_eq!(pack_part(1.0 + 1.0 / 256.0, 6), 15 << 6);
        // A carry into the exponent: just under 2 rounds to 2.
        assert_eq!(pack_part(2.0 - 1.0 / 256.0, 6), 16 << 6);
        // Tiny values to the nearest subnormal, up to the smallest normal.
        assert_eq!(pack_part((-14.0f32).exp2() * 0.999, 6), 1 << 6);
        assert_eq!(pack_part(1.4 * (-20.0f32).exp2(), 6), 1);
    }

    #[test]
    fn texels_scale_each_part() {
        let one = (15 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22);
        let quarter = (13 << 6) | ((13 << 6) << 11) | ((13 << 5) << 22);
        assert_eq!(texel(one, 0.25), quarter);
        assert_eq!(texel(one, 0.0), 0);
        assert_eq!(texel(one, -1.0), 0);
        // Parts scale on their own: red 2, green 0, blue 0.5.
        let mixed = (16 << 6) | ((14 << 5) << 22);
        let halved = (15 << 6) | ((13 << 5) << 22);
        assert_eq!(texel(mixed, 0.5), halved);
    }
}
