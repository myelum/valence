//! Unified 184-feature pure-integer (`Q10 i16`) VALENCE v1.0 diff extractor and math helpers.
//!
//! Layout of `features_q10[0..184]` (100% deterministic, zero RNG, zero floats, zero `unsafe`):
//! - `[0..28]`   : `core_geo28` (`extract_v05.cpp` `dense_v04[0..28]`)
//! - `[28..56]`  : `s15[:,1,:]` (`extract_stage4.cpp` exact set overlap + test coherence)
//! - `[56..88]`  : `extra_geo32` (`extract_v05.cpp` keywords + guard FHRR + Clifford bivectors)
//! - `[88..116]` : `struct_s4[0..28]` (`ext_area` x4, Gram graph x8, hunk control-flow/charge x16)
//! - `[116..152]`: `struct_s4[40..76]` (Levy areas x6, Riesz/gaps x5, 5x5 class bigram deltas x25)
//! - `[152..184]`: `novel_q10` (Pillar A Bonds x16 + Pillar C Atom256 JSD/H1/H2/LZ4/LineEnt x16)

use crate::extract::{
    MAX_DIFF_SCAN_BYTES, ValenceExtraction, extract_valence_diff_with_featureset,
};
use crate::lang::FeatureSet;
use crate::math::{CHANNELS, cos_u8, sin_u8};
use crate::math::{Q12, SCALE_UNIT, log1p_q10, log1p_q12};
use crate::s4_hunk::extract_s4_with_featureset;
use crate::stats::{TRUNC_ATOM_SEQ, TRUNC_DIFF_BYTES, clamp_i16, truncate_utf8};
use crate::v05_geo::extract_v05_geo_with_featureset;
use crate::wave::{Bitset16K, PHASOR_SEED, Wave64, Wave64Sum};

/// Total deterministic zero-vocab feature dimension for production VALENCE v1.0 models (`184`).
pub const VALENCE_FULL_DIM: usize = 184;

/// Exact sorted 41-token guard table matching `GUARD_TOK` in `extract_v05.cpp` and `extract_stage4.cpp`.
pub(crate) const V05_GUARD_TOKENS: &[&str] = &[
    "AtomicBoolean",
    "AtomicInteger",
    "AtomicLong",
    "AtomicReference",
    "CompletableFuture",
    "ConcurrentHashMap",
    "CountDownLatch",
    "ExecutorService",
    "Future",
    "Lock",
    "Objects",
    "Optional",
    "Preconditions",
    "ReentrantLock",
    "Semaphore",
    "assert",
    "await",
    "break",
    "case",
    "catch",
    "close",
    "continue",
    "else",
    "finally",
    "for",
    "if",
    "instanceof",
    "lock",
    "new",
    "notify",
    "null",
    "return",
    "signal",
    "switch",
    "synchronized",
    "throw",
    "throws",
    "try",
    "unlock",
    "volatile",
    "wait",
    "while",
];

#[inline]
pub(crate) fn is_v05_guard_tok(tok: &str) -> bool {
    V05_GUARD_TOKENS.binary_search(&tok).is_ok()
}

/// Pure-integer `round(1024 * ln(1 + x_q12 / 4096))` clamped to `i16`.
#[inline]
pub(crate) fn log1p_q12_to_q10(x_q12: u64) -> i16 {
    clamp_i16(i64::from(log1p_q10(x_q12)))
}

/// Pure-integer `round(1024 * ln(1 + n))` for arbitrary `u128` counts without overflow.
#[inline]
pub(crate) fn log1p_u128_q10(n: u128) -> i16 {
    if n <= u128::from(u64::MAX >> 12) {
        return log1p_q12_to_q10((n as u64) << 12);
    }
    let v = n.saturating_add(1);
    let bit_pos = 127 - v.leading_zeros();
    // Scale v into [4096..8192) by shifting right so `log1p_q12` interpolates the mantissa.
    let shift = bit_pos.saturating_sub(12);
    let frac_q12 = ((v >> shift) as u64).saturating_sub(4096);
    // `ln(v) = shift * ln(2) + ln(1 + frac_q12 / 4096)`
    // LN2 in Q20 = 726_817; shift * LN2_Q20 >> 8 = Q12.
    let exp_q12 = (u64::from(shift) * 726_817 + 128) >> 8;
    let mant_q12 = log1p_q12(frac_q12) as u64;
    clamp_i16(((exp_q12 + mant_q12 + 2) >> 2) as i64)
}

/// Pure-integer `round(1024 * ln(1 + x_2x / 2))` for non-negative half-integers (`x_2x = 2*x`).
#[inline]
pub(crate) fn slog1p_half_u64_q10(x_2x: u64) -> i16 {
    log1p_q12_to_q10(x_2x.saturating_mul(2048))
}

/// Pure-integer signed `sign(x_2x) * round(1024 * ln(1 + |x_2x| / 2))` for half-integers.
#[inline]
pub(crate) fn slog1p_half_q10(x_2x: i64) -> i16 {
    let mag = slog1p_half_u64_q10(x_2x.unsigned_abs());
    if x_2x < 0 { mag.saturating_neg() } else { mag }
}

/// Pure-integer rounded division `(num << 10) / den` clamped to `i16`.
#[inline]
pub(crate) fn div_round_q10(num: u128, den: u128) -> i16 {
    if den == 0 {
        return 0;
    }
    let val = (num.saturating_mul(1024).saturating_add(den >> 1)) / den;
    val.min(i16::MAX as u128) as i16
}

/// Pure-integer rounded signed division `(num << 10) / den` clamped to `i16`.
#[inline]
pub(crate) fn div_round_signed_q10(num: i128, den: u128) -> i16 {
    if den == 0 {
        return 0;
    }
    let mag = (num
        .unsigned_abs()
        .saturating_mul(1024)
        .saturating_add(den >> 1))
        / den;
    let mag_i64 = mag.min(i16::MAX as u128) as i64;
    if num < 0 {
        clamp_i16(-mag_i64)
    } else {
        clamp_i16(mag_i64)
    }
}

/// Pure-integer rounded division `(num << 12) / den` clamped to `u64`.
#[inline]
pub(crate) fn div_round_q12(num: u128, den: u128) -> u64 {
    if den == 0 {
        return 0;
    }
    let val = (num.saturating_mul(4096).saturating_add(den >> 1)) / den;
    val.min(u128::from(u64::MAX)) as u64
}

/// Pure-integer rounded signed division `num / den` (`den > 0`).
#[inline]
pub(crate) fn div_round_signed_i128(num: i128, den: i128) -> i128 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num.saturating_add(den >> 1)) / den
    } else {
        -((num.unsigned_abs().saturating_add((den as u128) >> 1) / (den as u128)) as i128)
    }
}

/// Pure-integer `round(1024 * num / sqrt(prod))` clamped to `i16`.
#[inline]
pub(crate) fn isqrt_ratio_q10(num: u128, prod: u128) -> i16 {
    if num == 0 || prod == 0 {
        return 0;
    }
    let denom_q12 = if prod <= (u128::MAX >> 24) {
        (prod << 24).isqrt()
    } else {
        prod.isqrt() << 12
    };
    if denom_q12 == 0 {
        return 0;
    }
    div_round_q10(num.saturating_mul(4096), denom_q12)
}

/// Complete 184-feature pure-integer VALENCE v1.0 diff extraction ready for direct model scoring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Full184Extraction {
    /// Complete 184-dimensional feature vector in `Q10 i16` (`1.0 == 1024`).
    pub features_q10: [i16; VALENCE_FULL_DIM],
    /// Underlying Pillar A/C extraction (atom sequence, subwords, file/hunk counts).
    pub novel: ValenceExtraction,
    /// Union of `TRUNC_*` flags across `v05_geo`, `s4`, and `novel` extractors (`0` = clean).
    pub truncated_flags: u8,
}

impl Full184Extraction {
    pub const fn is_truncated(&self) -> bool {
        self.truncated_flags != 0
    }

    pub const fn is_feature_truncated(&self) -> bool {
        (self.truncated_flags & !TRUNC_ATOM_SEQ) != 0
    }
}

/// Extracts the full 184-dimensional pure-integer `Q10 i16` feature vector under [`FeatureSet::V10`].
pub fn extract_full184_diff(diff: &str) -> Full184Extraction {
    extract_full184_diff_with_featureset(diff, FeatureSet::V10)
}

/// Extracts the full 184-dimensional pure-integer `Q10 i16` feature vector under `fs`.
pub fn extract_full184_diff_with_featureset(diff: &str, fs: FeatureSet) -> Full184Extraction {
    let mut trunc = 0u8;
    let scan = if diff.len() > MAX_DIFF_SCAN_BYTES {
        trunc |= TRUNC_DIFF_BYTES;
        truncate_utf8(diff, MAX_DIFF_SCAN_BYTES)
    } else {
        diff
    };
    let v05 = extract_v05_geo_with_featureset(scan, fs);
    let s4 = extract_s4_with_featureset(scan, fs);
    let novel = extract_valence_diff_with_featureset(scan, fs);

    let mut features_q10 = [0i16; VALENCE_FULL_DIM];
    features_q10[0..28].copy_from_slice(&v05.core_geo28);
    features_q10[28..56].copy_from_slice(&s4.s15_exact28);
    features_q10[56..88].copy_from_slice(&v05.extra_geo32);
    features_q10[88..116].copy_from_slice(&s4.struct_lo28);
    features_q10[116..152].copy_from_slice(&s4.struct_hi36);
    features_q10[152..184].copy_from_slice(&novel.novel_q10);

    let truncated_flags = trunc | v05.truncated_flags | s4.truncated_flags | novel.truncated_flags;
    Full184Extraction {
        features_q10,
        novel,
        truncated_flags,
    }
}

#[inline]
const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn add_v05_phasor(wave: &mut Wave64, slot: u16) {
    let mut st = PHASOR_SEED ^ u64::from(slot & 0x3FFF);
    for blk in 0..(CHANNELS / 8) {
        for (k, &ph) in splitmix64_next(&mut st).to_le_bytes().iter().enumerate() {
            wave.re[blk * 8 + k] += cos_u8(ph);
            wave.im[blk * 8 + k] += sin_u8(ph);
        }
    }
}

#[derive(Default)]
pub(crate) struct WaveChannelPair {
    pub wp: Wave64,
    pub wn: Wave64,
    bp: Bitset16K,
    bn: Bitset16K,
}

impl WaveChannelPair {
    pub fn clear(&mut self) {
        (self.wp, self.wn) = (Wave64::ZERO, Wave64::ZERO);
        self.bp.clear();
        self.bn.clear();
    }

    #[inline]
    pub fn insert(&mut self, is_add: bool, slot: u16) {
        let (bs, w) = if is_add {
            (&mut self.bp, &mut self.wp)
        } else {
            (&mut self.bn, &mut self.wn)
        };
        if bs.insert(slot) {
            add_v05_phasor(w, slot);
        }
    }
}

#[derive(Default)]
pub(crate) struct GuardFieldAcc {
    tot_p: Wave64Sum,
    tot_n: Wave64Sum,
    e_add_wf_raw: i128,
    e_del_wf_raw: i128,
    c_wf_raw: i128,
}

impl GuardFieldAcc {
    pub fn push_file(&mut self, ch: &WaveChannelPair) {
        self.tot_p.add_wave(&ch.wp);
        self.tot_n.add_wave(&ch.wn);
        self.e_add_wf_raw += ch.wp.norm2_i128();
        self.e_del_wf_raw += ch.wn.norm2_i128();
        self.c_wf_raw += ch.wp.dot_i128(&ch.wn);
    }

    pub fn finalize_q10(&self) -> [i16; 6] {
        let scale = i128::from(Q12);
        let e_add_q12 = div_round_signed_i128(self.e_add_wf_raw.saturating_mul(scale), SCALE_UNIT);
        let e_del_q12 = div_round_signed_i128(self.e_del_wf_raw.saturating_mul(scale), SCALE_UNIT);
        let cw_q12 = if e_add_q12 >= 0 {
            div_round_signed_i128(self.c_wf_raw.saturating_mul(scale), SCALE_UNIT)
        } else {
            0
        };
        let c_tot_q12 = div_round_signed_i128(
            self.tot_p.dot_i128(&self.tot_n).saturating_mul(scale),
            SCALE_UNIT,
        );
        let c_wf_pos = cw_q12.max(0) as u64;
        let c_tot_pos = c_tot_q12.max(0) as u64;
        let u_add_wf = (e_add_q12 - cw_q12).max(0) as u64;
        let u_del_wf = (e_del_q12 - cw_q12).max(0) as u64;
        let cr_den = (e_add_q12.max(0) as u128)
            .saturating_add(e_del_q12.max(0) as u128)
            .saturating_add(Q12 as u128);
        let dr_num = i128::from(u_add_wf) - i128::from(u_del_wf);
        let dr_den = u128::from(u_add_wf)
            .saturating_add(u128::from(u_del_wf))
            .saturating_add(Q12 as u128);
        [
            log1p_q12_to_q10(c_wf_pos),
            log1p_q12_to_q10(c_tot_pos),
            log1p_q12_to_q10(u_add_wf),
            log1p_q12_to_q10(u_del_wf),
            div_round_q10(u128::from(c_wf_pos), cr_den),
            div_round_signed_q10(dr_num, dr_den),
        ]
    }
}

pub(crate) struct BivectorAcc {
    raw: [i64; CHANNELS],
}

impl Default for BivectorAcc {
    fn default() -> Self {
        Self { raw: [0; CHANNELS] }
    }
}

impl BivectorAcc {
    pub fn push_file(&mut self, ch: &WaveChannelPair) {
        for c in 0..CHANNELS {
            let (pr, pi) = (i64::from(ch.wp.re[c]), i64::from(ch.wp.im[c]));
            let (nr, ni) = (i64::from(ch.wn.re[c]), i64::from(ch.wn.im[c]));
            self.raw[c] = self.raw[c].saturating_add(pr * ni - pi * nr);
        }
    }

    pub fn norm_log1p_q10(&self) -> i16 {
        let mut sum_sq: u128 = 0;
        for &v in &self.raw {
            let a = u128::from(v.unsigned_abs());
            sum_sq = sum_sq.saturating_add(a.saturating_mul(a));
        }
        if sum_sq == 0 {
            return 0;
        }
        let sc = SCALE_UNIT as u128;
        let x_q12 = if sum_sq <= (u128::MAX >> 24) {
            (((sum_sq << 24).isqrt()) + (sc >> 1)) / sc
        } else {
            ((sum_sq.isqrt() << 12) + (sc >> 1)) / sc
        };
        log1p_q12_to_q10(x_q12.min(u128::from(u64::MAX)) as u64)
    }
}
