//! Native binary16 arithmetic (`Mac::native_f16`, `emit::Options::native_f16`,
//! `VICTORY_NATIVE_F16=1`).
//!
//! Without it an f16 addition, multiplication or multiply-add is computed in
//! f32 from operands widened with `legacyF16ToF32` and narrowed back with a
//! written nearest-even rounding ([`Lower::narrow16`], about 20 operations a
//! result), so a packed multiply-add costs about 60 to 80 operations. With
//! it the operands stay halves (`trunc` to i16, `bitcast` to `half`), the
//! arithmetic is the host's binary16 ALU, and the result's bits come back with
//! a `bitcast` and a `zext`: about 10 operations for the packed form.
//!
//! Exact where the host's binary16 arithmetic rounds once to nearest even and
//! keeps denormals, as the console's does with MODE's default 16-bit round
//! mode. Measured on the M1 Max (2 December 2026, 1M operand triples biased
//! toward rounding midpoints, compared with correctly rounded results): fused
//! multiply-add, product and sum 0 wrong, scalar and `half2`. The fused form is
//! `dx.op.tertiary.f16` (FMad); a host that does not fuse it would round the
//! product first, which the semantics tests show (`native_f16_*`). A program
//! point whose 16-bit round mode is toward zero keeps the written forms.
//!
//! The source modifiers act on the sign bit (abs clears it, neg flips it), as
//! the hardware's do, NaNs included.

use super::*;

impl Lower<'_> {
    /// Whether f16 arithmetic at this program point is the host's binary16.
    pub(super) fn native16(&self) -> bool {
        self.mode16 != Some(3) && (self.x.mac.native_f16 || super::host16::forced("VICTORY_NATIVE_F16"))
    }

    /// The f16 in the low 16 bits of `bits` as a `half`.
    pub(super) fn half_of(&mut self, bits: V) -> V {
        let c = self.cur;
        self.s.flags |= flags::LOW_PRECISION | flags::NATIVE_LOW_PRECISION;
        let i16t = self.s.m.int(16);
        let ht = self.s.m.half();
        let t = self.s.m.cast(c, Cast::Trunc, bits, i16t);
        self.s.m.cast(c, Cast::Bitcast, t, ht)
    }

    /// The bits of the `half` `h` in the low 16 bits of an i32, the rest zero.
    pub(super) fn bits_of(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let i32t = self.s.t.i32;
        let t = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, t, i32t)
    }

    /// `bits` (an f16 in the low 16 bits) with an abs and a neg modifier
    /// applied to its sign bit, as a `half`.
    pub(super) fn half_with(&mut self, bits: V, abs: bool, neg: bool) -> V {
        let c = self.cur;
        let mut x = bits;
        if abs {
            let m = self.s.m.i32(0x7FFF);
            x = self.s.m.bin(c, Bin::And, x, m);
        }
        if neg {
            let m = self.s.m.i32(0x8000);
            x = self.s.m.bin(c, Bin::Xor, x, m);
        }
        self.half_of(x)
    }

    /// `a * b + c` of three halves, fused (`dx.op.tertiary.f16`, FMad).
    pub(super) fn fma_half(&mut self, a: V, b: V, c: V) -> V {
        let ht = self.s.m.half();
        self.s.op(self.cur, "tertiary.f16", Attr::ReadNone, ht, 46, &[a, b, c])
    }
}
