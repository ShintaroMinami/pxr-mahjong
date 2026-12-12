//! The improving kinds of a discard root's bases and the fast facts of a hand, on a per-root memo of suit codes.
//! Improving kind t of a base H (shanten S, unseen ukeire u0): held < 4 times and not effective, with some held
//! d != t keeping H + t - d at S with unseen ukeire above u0 (one copy of t taken out).

use crate::common::FastMap;
use crate::rules::shanten::{P5, code, group};
use crate::rules::tiles::{Counts, bits};

use super::facts::{Forms, below4, plane_sum, planes};
use super::simd::{NO_KIND, V, V16, budget_rev, corr16, finish_rev, reversed, suit_v16};

/// One suit's distances and, per kind j of the suit, the distances with one more copy of j (NO_KIND if not drawable).
///
/// One more tile lowers each distance by 0 or 1, so a kind passes a budget b iff base is below b in some lane, or
/// equal to a positive b in a lane the kind lowers.
pub(super) struct Suit {
    base: V16,
    rbase: V16,
    plus: [V16; 9],
    /// The drawable kinds (bit j: held < 4, in the suit).
    kinds: u64,
    /// Per lane, the drawable kinds whose draw lowers it.
    steps: [u16; 16],
}

impl Suit {
    /// The kinds (bit j) whose draw lowers the standard shanten under the budget b (`budget_rev`).
    #[inline]
    pub(super) fn lowering(&self, b: V) -> u64 {
        let base = V::load(&self.base);
        if base.lt_mask(b) != 0 {
            return self.kinds;
        }
        let mut eq = base.eq_mask(b) & !b.eq_mask(V::splat(0));
        let mut out = 0u16;
        while eq != 0 {
            out |= self.steps[eq.trailing_zeros() as usize];
            eq &= eq - 1;
        }
        u64::from(out)
    }
}

/// The suit codes met in one root's search (built once each; `sets`: the hand's).
pub(super) struct Suits {
    sets: usize,
    index: FastMap<u32, u32>,
    pub(super) all: Vec<Suit>,
}

thread_local! {
    /// One memo per thread, cleared per root (its allocations kept).
    pub(super) static SUITS: std::cell::RefCell<Suits> = std::cell::RefCell::new(Suits::new(4));
}

impl Suits {
    pub(super) fn new(sets: usize) -> Self {
        let mut index = FastMap::default();
        index.reserve(512);
        Suits {
            sets,
            index,
            all: Vec::with_capacity(512),
        }
    }

    /// Empty for a hand that must make `sets` sets.
    pub(super) fn reset(&mut self, sets: usize) {
        self.sets = sets;
        self.index.clear();
        self.all.clear();
    }

    pub(super) fn get(&mut self, g: usize, code: usize) -> usize {
        let key = (g as u32) << 24 | code as u32;
        if let Some(&i) = self.index.get(&key) {
            return i as usize;
        }
        let n = if g < 3 { 9 } else { 7 };
        let plus: [V16; 9] = std::array::from_fn(|j| {
            if j < n && code / P5[j] % 5 < 4 {
                suit_v16(g, code + P5[j])
            } else {
                NO_KIND
            }
        });
        let base = suit_v16(g, code);
        let mut kinds = 0u64;
        let mut steps = [0u16; 16];
        for (j, p) in plus.iter().enumerate().filter(|(_, p)| **p != NO_KIND) {
            kinds |= 1 << j;
            for l in 0..16 {
                debug_assert!(p[l] <= base[l] && p[l] + 1 >= base[l]);
                steps[l] |= u16::from(p[l] < base[l]) << j;
            }
        }
        self.all.push(Suit {
            base,
            rbase: reversed(&base, self.sets),
            plus,
            kinds,
            steps,
        });
        self.index.insert(key, self.all.len() as u32 - 1);
        self.all.len() - 1
    }
}

/// The improving kinds (bit t) of the bases hand - kinds[j] with their shanten `sh`, effective kinds `eff` and
/// unseen ukeire `u0`.
///
/// Each pair {a, c} of held tiles gives Z = hand - a - c, so the candidate hands of base a with discard c and of
/// base c with discard a are both Z + t and are evaluated once.
pub(super) fn improving_in(
    suits: &mut Suits,
    hand: &Counts,
    kinds: &[usize],
    sh: &[i8],
    eff: &[u64],
    u0: &[u32],
    unseen: &[u8; 34],
) -> Vec<u64> {
    let sets = suits.sets;
    let nb = kinds.len();
    let closed = sets == 4;
    let pl = planes(unseen);
    let codes14: [usize; 4] = std::array::from_fn(|g| code(hand, g));
    let si14: [usize; 4] = std::array::from_fn(|g| suits.get(g, codes14[g]));
    let forms14 = Forms::of(hand);
    let mut imp = vec![0u64; nb];
    for ja in 0..nb {
        for jc in ja..nb {
            let (a, c) = (kinds[ja], kinds[jc]);
            if ja == jc && hand[a] < 2 {
                continue;
            }
            let mut z = *hand;
            z[a] -= 1;
            z[c] -= 1;
            let room = below4(&z);
            // base a with the discard c, base c with the discard a: the draws still open
            let ta = room & !eff[ja] & !(1u64 << c) & !imp[ja];
            let tc = if ja == jc {
                0
            } else {
                room & !eff[jc] & !(1u64 << a) & !imp[jc]
            };
            if ta | tc == 0 {
                continue;
            }
            let mut codes = codes14;
            let mut si = si14;
            for x in [a, c] {
                let (g, i) = group(x);
                codes[g] -= P5[i];
            }
            for x in [a, c] {
                let g = group(x).0;
                si[g] = suits.get(g, codes[g]);
            }
            // reversed rests: rr1[g] of suit g (the other three suits), rr2[g1][g] of the pair {g1, g} (the other two)
            let d: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].base);
            let rd: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].rbase);
            let (q01, q23) = (corr16(d[2], rd[3]), corr16(d[0], rd[1]));
            let (q02, q03, q12, q13) = (
                corr16(d[1], rd[3]),
                corr16(d[1], rd[2]),
                corr16(d[0], rd[3]),
                corr16(d[0], rd[2]),
            );
            let rr2 = [
                [q01, q01, q02, q03],
                [q01, q01, q12, q13],
                [q02, q12, q23, q23],
                [q03, q13, q23, q23],
            ];
            let rr1 = [
                corr16(d[1], &q01),
                corr16(d[0], &q01),
                corr16(d[3], &q23),
                corr16(d[2], &q23),
            ];
            let forms = closed.then(|| {
                forms14
                    .minus(a, hand[a])
                    .minus(c, hand[c] - u8::from(a == c))
            });
            for t in bits(ta | tc) {
                let (g1, i) = group(t);
                let dt = suits.all[si[g1]].plus[i];
                let std = i32::from(finish_rev(&dt, &rr1[g1]));
                let fp = forms.map(|f| f.plus(t, z[t]));
                let s = fp.map_or(std - 1, |f| f.shanten(std));
                let need_a = ta >> t & 1 != 0 && s == i32::from(sh[ja]);
                let need_c = tc >> t & 1 != 0 && s == i32::from(sh[jc]);
                if !(need_a || need_c) {
                    continue;
                }
                let it = suits.get(g1, codes[g1] + P5[i]);
                let t1 = (s + 1) as u8;
                let mut e = suits.all[it].lowering(budget_rev(&rr1[g1], t1)) << (9 * g1);
                for g in (0..4).filter(|&g| g != g1) {
                    e |= suits.all[si[g]].lowering(budget_rev(&corr16(&dt, &rr2[g1][g]), t1))
                        << (9 * g);
                }
                if let Some(f) = fp {
                    e |= f.lowering(s);
                }
                let u = plane_sum(e, &pl) - i32::from(e >> t & 1 != 0 && unseen[t] > 0);
                if need_a && u > u0[ja] as i32 {
                    imp[ja] |= 1 << t;
                }
                if need_c && u > u0[jc] as i32 {
                    imp[jc] |= 1 << t;
                }
            }
        }
    }
    imp
}

/// `improving_in` for the single base hand - a, with the same result for it.
#[allow(clippy::too_many_arguments)]
pub(super) fn improving_one(
    suits: &mut Suits,
    hand: &Counts,
    a: usize,
    kinds: &[usize],
    sh: i8,
    eff: u64,
    u0: u32,
    unseen: &[u8; 34],
) -> u64 {
    let closed = suits.sets == 4;
    let pl = planes(unseen);
    let codes14: [usize; 4] = std::array::from_fn(|g| code(hand, g));
    let forms14 = Forms::of(hand);
    let mut imp = 0u64;
    for &c in kinds {
        if c == a && hand[a] < 2 {
            continue;
        }
        let mut z = *hand;
        z[a] -= 1;
        z[c] -= 1;
        let ta = below4(&z) & !eff & !(1u64 << c) & !imp;
        if ta == 0 {
            continue;
        }
        let mut codes = codes14;
        let mut si: [usize; 4] = [0; 4];
        for x in [a, c] {
            let (g, i) = group(x);
            codes[g] -= P5[i];
        }
        for (g, s) in si.iter_mut().enumerate() {
            *s = suits.get(g, codes[g]);
        }
        let d: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].base);
        let rd: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].rbase);
        let (q01, q23) = (corr16(d[2], rd[3]), corr16(d[0], rd[1]));
        let (q02, q03, q12, q13) = (
            corr16(d[1], rd[3]),
            corr16(d[1], rd[2]),
            corr16(d[0], rd[3]),
            corr16(d[0], rd[2]),
        );
        let rr2 = [
            [q01, q01, q02, q03],
            [q01, q01, q12, q13],
            [q02, q12, q23, q23],
            [q03, q13, q23, q23],
        ];
        let rr1 = [
            corr16(d[1], &q01),
            corr16(d[0], &q01),
            corr16(d[3], &q23),
            corr16(d[2], &q23),
        ];
        let forms = closed.then(|| {
            forms14
                .minus(a, hand[a])
                .minus(c, hand[c] - u8::from(a == c))
        });
        for t in bits(ta) {
            let (g1, i) = group(t);
            let dt = suits.all[si[g1]].plus[i];
            let std = i32::from(finish_rev(&dt, &rr1[g1]));
            let fp = forms.map(|f| f.plus(t, z[t]));
            let s = fp.map_or(std - 1, |f| f.shanten(std));
            if s != i32::from(sh) {
                continue;
            }
            let it = suits.get(g1, codes[g1] + P5[i]);
            let t1 = (s + 1) as u8;
            let mut e = suits.all[it].lowering(budget_rev(&rr1[g1], t1)) << (9 * g1);
            for g in (0..4).filter(|&g| g != g1) {
                e |=
                    suits.all[si[g]].lowering(budget_rev(&corr16(&dt, &rr2[g1][g]), t1)) << (9 * g);
            }
            if let Some(f) = fp {
                e |= f.lowering(s);
            }
            let u = plane_sum(e, &pl) - i32::from(e >> t & 1 != 0 && unseen[t] > 0);
            if u > u0 as i32 {
                imp |= 1 << t;
            }
        }
    }
    imp
}

/// The shanten and effective kinds of a 3n+1 hand from its suit codes (and `Forms` for a closed hand).
pub(super) fn eff_fast(suits: &mut Suits, codes: &[usize; 4], forms: Option<Forms>) -> (i8, u64) {
    let si: [usize; 4] = std::array::from_fn(|g| suits.get(g, codes[g]));
    let d: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].base);
    let rd: [&V16; 4] = std::array::from_fn(|g| &suits.all[si[g]].rbase);
    let (q01, q23) = (corr16(d[2], rd[3]), corr16(d[0], rd[1]));
    let rr1 = [
        corr16(d[1], &q01),
        corr16(d[0], &q01),
        corr16(d[3], &q23),
        corr16(d[2], &q23),
    ];
    let std = i32::from(finish_rev(d[0], &rr1[0]));
    let s = forms.map_or(std - 1, |f| f.shanten(std));
    let t1 = (s + 1) as u8;
    let mut e = (0..4).fold(0, |e, g| {
        e | suits.all[si[g]].lowering(budget_rev(&rr1[g], t1)) << (9 * g)
    });
    if let Some(f) = forms {
        e |= f.lowering(s);
    }
    (s as i8, e)
}
