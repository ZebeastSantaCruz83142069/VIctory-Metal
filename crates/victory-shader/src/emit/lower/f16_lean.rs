//! Exact, shorter f16 roundings (`Mac::f16_lean`, `emit::Options::f16_lean`,
//! `VICTORY_F16_LEAN=1`), from the M1 Max work on the VIctory-macOS line:
//!
//! * where the program rounds to nearest even, an f32 result narrows to f16
//!   with the f32 addition doing the rounding ([`Lower::narrow16_rne`], about
//!   20 operations instead of about 45);
//! * the fused `v_fma_f16` narrows a round-to-odd f32 sum once to nearest even
//!   ([`Lower::fma_f16_odd`]) instead of resolving midpoints by hand.
//!
//! Both give the exact forms' bits on every input: the first was read back on
//! the M1 Max's GPU for all 190,480 rounding boundaries (D3DMetal and a native
//! Metal route), the second checked against exact rational arithmetic on 433k
//! midpoint-biased triples and on the same GPU's semantics probes. Neither
//! needs the host's own f32-to-f16 conversion, which truncates on the M1 Max
//! (unlike `VICTORY_F16_HOST`).

use super::*;

impl Lower<'_> {
    /// Whether the shorter exact f16 roundings apply.
    pub(super) fn f16_lean(&self) -> bool {
        self.x.mac.f16_lean || super::host16::forced("VICTORY_F16_LEAN")
    }

    /// For a half subnormal, its mantissa counts units of 2^-24. Adding 0.5
    /// places the magnitude in a binade with precisely that f32 spacing, so
    /// the single f32 addition rounds to the required integer, ties to even.
    /// Even if the host flushes f32 denormals, all of them round to half zero.
    pub(super) fn narrow16_rne(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let m = &mut self.s.m;
        let abs_mask = m.i32(0x7FFF_FFFF);
        let magnitude = m.bin(c, Bin::And, bits, abs_mask);
        let shift = m.i32(13);
        let top = m.bin(c, Bin::LShr, magnitude, shift);
        let one = m.i32(1);
        let odd = m.bin(c, Bin::And, top, one);
        // Subtract the exponent bias difference and add half an ULP minus
        // one. The retained low bit rounds an exact midpoint to even.
        let bias = m.i32(0x0FFFu32.wrapping_sub(0x3800_0000));
        let normal = m.bin(c, Bin::Add, magnitude, bias);
        let normal = m.bin(c, Bin::Add, normal, odd);
        let normal = m.bin(c, Bin::LShr, normal, shift);
        let overflow_midpoint = m.i32(65_520.0_f32.to_bits());
        let overflow = m.cmp(c, pred::IUGE, magnitude, overflow_midpoint);
        let infinity = m.i32(0x7C00);
        let normal = m.select(c, overflow, infinity, normal);

        let abs = self.as_float(magnitude);
        let half = self.s.m.f32(0.5_f32.to_bits());
        let den = self.s.m.bin(c, Bin::Add, abs, half);
        let den = self.as_int(den);
        let m = &mut self.s.m;
        let half_bits = m.i32(0.5_f32.to_bits());
        let den = m.bin(c, Bin::Sub, den, half_bits);
        let min_normal = m.i32(0x3880_0000);
        let small = m.cmp(c, pred::IULT, magnitude, min_normal);
        let finite_or_inf = m.select(c, small, den, normal);

        let f32_infinity = m.i32(0x7F80_0000);
        let is_nan = m.cmp(c, pred::IUGT, magnitude, f32_infinity);
        let payload_mask = m.i32(0x3FF);
        let payload = m.bin(c, Bin::And, top, payload_mask);
        let quiet_nan = m.i32(0x7E00);
        let nan = m.bin(c, Bin::Or, quiet_nan, payload);
        let result = m.select(c, is_nan, nan, finite_or_inf);
        let k16 = m.i32(16);
        let sign = m.bin(c, Bin::LShr, bits, k16);
        let sign_mask = m.i32(0x8000);
        let sign = m.bin(c, Bin::And, sign, sign_mask);
        m.bin(c, Bin::Or, sign, result)
    }

    /// [`Self::fma_f16`] through a round-to-odd f32 sum: the exact product
    /// plus the addend rounded to f32, its last bit made odd toward the exact
    /// value when that addition was inexact (TwoSum's error, nonzero), then
    /// one nearest-even narrowing. Round-to-odd at 24 bits followed by
    /// nearest-even at 11 is the correctly rounded f16 (24 >= 11 + 2), so the
    /// bits equal the midpoint resolution's, in about half the instructions.
    /// From the f32 sum `s` (nearest even) and its error `e`: rounding toward
    /// zero is `s` less one unit where `e` points toward zero, and the
    /// sticky bit is `e != 0`, so the odd value is `(s - (differ & inexact)) |
    /// inexact`. A nonzero exact result is at least 2^-48 (a multiple of the
    /// smallest half's square), so it never steps into an f32 denormal.
    /// Checked against exact rational arithmetic on 433k f16 triples biased
    /// toward midpoints (0 mismatches; plain f32-then-f16 missed 14), and on
    /// the M1 Max through D3DMetal and the native Metal route
    /// (`fma16_odd_keeps_f16_results`).
    // The narrowing stays `narrow16_rne`'s: the host's `legacyF32ToF16`
    // rounds toward zero on the M1 Max (claude-odd182b, 2 December 2026:
    // 93,186 of 190,480 rounding boundaries wrong on both routes).
    pub(super) fn fma_f16_odd(&mut self, a: V, b: V, addend: V, clamp: bool) -> V {
        let c = self.cur;
        let m = &mut self.s.m;
        let product = m.bin(c, Bin::Mul, a, b);
        let sum = m.bin(c, Bin::Add, product, addend);
        let addend_hi = m.bin(c, Bin::Sub, sum, product);
        let product_hi = m.bin(c, Bin::Sub, sum, addend_hi);
        let product_lo = m.bin(c, Bin::Sub, product, product_hi);
        let addend_lo = m.bin(c, Bin::Sub, addend, addend_hi);
        let error = m.bin(c, Bin::Add, product_lo, addend_lo);
        let bits = self.as_int(sum);
        let error_bits = self.as_int(error);
        let m = &mut self.s.m;
        let abs_mask = m.i32(0x7FFF_FFFF);
        let magnitude = m.bin(c, Bin::And, bits, abs_mask);
        // Infinite or NaN sums (only from infinite or NaN halves) stay as
        // they are: their "error" is NaN.
        let infinity = m.i32(0x7F80_0000);
        let finite = m.cmp(c, pred::IULT, magnitude, infinity);
        let error_magnitude = m.bin(c, Bin::And, error_bits, abs_mask);
        let zero = m.i32(0);
        let inexact = m.cmp(c, pred::NE, error_magnitude, zero);
        let inexact = m.bin(c, Bin::And, inexact, finite);
        let inexact = m.cast(c, Cast::ZExt, inexact, self.s.t.i32);
        let m = &mut self.s.m;
        let signs = m.bin(c, Bin::Xor, bits, error_bits);
        let k31 = m.i32(31);
        let differ = m.bin(c, Bin::LShr, signs, k31);
        let toward_zero = m.bin(c, Bin::And, differ, inexact);
        let truncated = m.bin(c, Bin::Sub, bits, toward_zero);
        let odd = m.bin(c, Bin::Or, truncated, inexact);
        let sum = self.as_float(odd);
        // Saturation only moves the sum to an endpoint, which rounds to itself.
        let sum = if clamp { self.unary(7, sum) } else { sum };
        self.narrow16_rne(sum)
    }
}
