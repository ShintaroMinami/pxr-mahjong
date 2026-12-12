//! 16-lane u8 vectors (NEON on aarch64, SSE2 on x86_64, arrays elsewhere) holding a suit's distances, and the lane
//! operations of the improving search.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(test)]
use crate::rules::shanten::Dist;
use crate::rules::shanten::{BIG, suit_packed};

/// 16 u8 lanes: a suit's distances (lane 8h + m = d[h][m], BIG-coded, pads BIG) or a budget.
pub(super) type V16 = [u8; 16];
/// The lanes of a kind that cannot be drawn (held 4 times, or no such kind in the suit): never below a budget.
pub(super) const NO_KIND: V16 = [u8::MAX; 16];

#[cfg(test)]
pub(super) fn v16(d: &Dist) -> V16 {
    std::array::from_fn(|l| if l & 7 < 5 { d[l >> 3][l & 7] } else { BIG })
}

/// The lanes of suit g with counts `code`, from the packed table entry (15 to BIG, pads BIG).
#[inline]
pub(super) fn suit_v16(g: usize, code: usize) -> V16 {
    const ONES: u64 = 0x01_0101_0101;
    const PADS: u64 = (BIG as u64) * 0x0101_0100_0000_0000;
    let x = suit_packed(g, code);
    let row = |y: u64| {
        let b = y & 0xF
            | (y & 0xF0) << 4
            | (y & 0xF00) << 8
            | (y & 0xF000) << 12
            | (y & 0xF_0000) << 16;
        (b + ((b + ONES) >> 4 & ONES) * u64::from(BIG - 15)) | PADS
    };
    let mut v = [0u8; 16];
    v[..8].copy_from_slice(&row(x & 0xF_FFFF).to_le_bytes());
    v[8..].copy_from_slice(&row(x >> 20 & 0xF_FFFF).to_le_bytes());
    v
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct V(uint8x16_t);
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct V(__m128i);
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[derive(Clone, Copy)]
pub(crate) struct V(V16);

/// The lanes (all ones / zero) as bits.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn movemask(x: uint8x16_t) -> u32 {
    const W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: see below (NEON baseline, a 16-byte load of a [u8; 16]).
    unsafe {
        let x = vandq_u8(x, vld1q_u8(W.as_ptr()));
        u32::from(vaddv_u8(vget_low_u8(x))) | u32::from(vaddv_u8(vget_high_u8(x))) << 8
    }
}

// SAFETY (every `unsafe` below): NEON is part of the aarch64 baseline and SSE2 of the x86_64 baseline; the
// loads and stores read / write exactly 16 bytes of a [u8; 16].
#[allow(unused_unsafe)]
impl V {
    #[inline(always)]
    pub(crate) fn load(a: &V16) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vld1q_u8(a.as_ptr())) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_loadu_si128(a.as_ptr().cast())) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(*a);
    }

    #[inline(always)]
    pub(crate) fn store(self) -> V16 {
        let mut o = [0u8; 16];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            vst1q_u8(o.as_mut_ptr(), self.0)
        };
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_storeu_si128(o.as_mut_ptr().cast(), self.0)
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            o = self.0;
        }
        o
    }

    #[inline(always)]
    pub(crate) fn splat(x: u8) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vdupq_n_u8(x)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_set1_epi8(x as i8)) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V([x; 16]);
    }

    /// Lane-wise saturating add.
    #[inline(always)]
    pub(crate) fn adds(self, o: V) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vqaddq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_adds_epu8(self.0, o.0)) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(std::array::from_fn(|l| self.0[l].saturating_add(o.0[l])));
    }

    #[inline(always)]
    pub(crate) fn min(self, o: V) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vminq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_min_epu8(self.0, o.0)) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(std::array::from_fn(|l| self.0[l].min(o.0[l])));
    }

    #[inline(always)]
    pub(crate) fn max(self, o: V) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vmaxq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_max_epu8(self.0, o.0)) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(std::array::from_fn(|l| self.0[l].max(o.0[l])));
    }

    /// The lanes (bit l) where self < o.
    #[inline(always)]
    pub(crate) fn lt_mask(self, o: V) -> u32 {
        #[cfg(target_arch = "aarch64")]
        return unsafe { movemask(vcltq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe {
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(self.0, o.0), self.0)) as u32 ^ 0xFFFF
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return (0..16).fold(0, |m, l| m | u32::from(self.0[l] < o.0[l]) << l);
    }

    /// The lanes (bit l) where self == o.
    #[inline(always)]
    pub(crate) fn eq_mask(self, o: V) -> u32 {
        #[cfg(target_arch = "aarch64")]
        return unsafe { movemask(vceqq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(self.0, o.0)) as u32 };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return (0..16).fold(0, |m, l| m | u32::from(self.0[l] == o.0[l]) << l);
    }

    /// Lane-wise saturating subtraction.
    #[inline(always)]
    pub(crate) fn subs(self, o: V) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vqsubq_u8(self.0, o.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe { V(_mm_subs_epu8(self.0, o.0)) };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(std::array::from_fn(|l| self.0[l].saturating_sub(o.0[l])));
    }

    /// The smallest lane.
    #[inline(always)]
    pub(crate) fn hmin(self) -> u8 {
        #[cfg(target_arch = "aarch64")]
        return unsafe { vminvq_u8(self.0) };
        #[cfg(target_arch = "x86_64")]
        return unsafe {
            let mut x = _mm_min_epu8(self.0, _mm_srli_si128::<8>(self.0));
            x = _mm_min_epu8(x, _mm_srli_si128::<4>(x));
            x = _mm_min_epu8(x, _mm_srli_si128::<2>(x));
            x = _mm_min_epu8(x, _mm_srli_si128::<1>(x));
            _mm_cvtsi128_si32(x) as u8
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return self.0.iter().copied().min().unwrap();
    }

    /// The lanes moved down by SH, lane l taking lane l + SH; `fill` (a splat) in the top SH lanes.
    #[inline(always)]
    pub(crate) fn shift_down<const SH: i32>(self, fill: V) -> V {
        #[cfg(target_arch = "aarch64")]
        return unsafe { V(vextq_u8::<SH>(self.0, fill.0)) };
        #[cfg(target_arch = "x86_64")]
        return unsafe {
            let high: V16 = std::array::from_fn(|l| if l as i32 >= 16 - SH { u8::MAX } else { 0 });
            let high = _mm_loadu_si128(high.as_ptr().cast());
            V(_mm_or_si128(
                _mm_srli_si128::<SH>(self.0),
                _mm_and_si128(high, fill.0),
            ))
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        return V(std::array::from_fn(|l| {
            if l as i32 + SH >= 16 {
                fill.0[l]
            } else {
                self.0[l + SH as usize]
            }
        }));
    }
}

/// A suit's rest reversed for `sets`: lane 8h + m = x[1 - h][sets - m] (m <= sets; BIG elsewhere), so that
/// rules::shanten `finish(a, x, sets)` is the smallest lane of a + reversed(x).
#[inline]
pub(super) fn reversed(x: &V16, sets: usize) -> V16 {
    std::array::from_fn(|l| {
        let (h, m) = (l >> 3, l & 7);
        if m <= sets {
            x[8 * (1 - h) + sets - m]
        } else {
            BIG
        }
    })
}

/// BIG in lane 8 (the (1, 0) entry), 0 elsewhere: kept out of row 0's m = 4 by a shift down of 4.
const LANE8: V16 = {
    let mut k = [0u8; 16];
    k[8] = BIG;
    k
};

/// reversed(conv(a, x)) from rb = reversed(x): the minimum over a's entries of rb shifted down plus the entry,
/// clamped to BIG (pad lanes may hold anything).
#[inline]
pub(super) fn corr16(a: &V16, rb: &V16) -> V16 {
    let big = V::splat(BIG);
    let r = V::load(rb);
    let r4 = r.max(V::load(&LANE8));
    let x = |l: usize| V::splat(a[l]);
    let mut out = r.adds(x(0));
    out = out.min(r.shift_down::<1>(big).adds(x(1)));
    out = out.min(r.shift_down::<2>(big).adds(x(2)));
    out = out.min(r.shift_down::<3>(big).adds(x(3)));
    out = out.min(r4.shift_down::<4>(big).adds(x(4)));
    out = out.min(r.shift_down::<8>(big).adds(x(8)));
    out = out.min(r.shift_down::<9>(big).adds(x(9)));
    out = out.min(r.shift_down::<10>(big).adds(x(10)));
    out = out.min(r.shift_down::<11>(big).adds(x(11)));
    out = out.min(r.shift_down::<12>(big).adds(x(12)));
    out.min(big).store()
}

/// rules::shanten `finish(a, x, sets)` from rx = reversed(x).
#[inline]
pub(super) fn finish_rev(a: &V16, rx: &V16) -> u8 {
    V::load(a).adds(V::load(rx)).hmin()
}

/// The draw budget of a suit with the rest x (rx = reversed(x)) and t1 = shanten + 1: a drawn kind lowers the
/// shanten iff some lane of its distances is below the budget's.
#[inline]
pub(super) fn budget_rev(rx: &V16, t1: u8) -> V {
    V::splat(t1).subs(V::load(rx))
}
