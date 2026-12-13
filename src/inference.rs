//! Pure-integer (`i8/i16/i32/i64`) VALENCE v1.0 inference kernels, vocab, calibration, and fusion.
//!
//! Bit-exact by construction with `cuda/valence_sm89.cu` (`__dp4a` + branchless depth-6 ODT).
//! Zero floating-point types or operations anywhere in this module.

use crate::codec::ValenceError;
use crate::math::log1p_count_q12;
pub use crate::model::{
    ActMode, MAX_FEATURES, MAX_MLP_HIDDEN, MAX_MLP_LAYERS, MAX_ODT_DEPTH, MAX_ODT_TREES,
    MAX_VOCAB_SLOTS, MlpI8, MlpLayerI8, OdtForestI8, OdtTreeI8, ValenceModel,
};

/// Validated power-of-2 fold-strict cross-repo `i8` signed hash table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabI8 {
    pub(crate) scale_q16: i32,
    pub(crate) weights_i8: Vec<i8>,
}

impl VocabI8 {
    pub fn try_new(scale_q16: i32, weights_i8: Vec<i8>) -> Result<Self, ValenceError> {
        let len = weights_i8.len();
        if len == 0 || len > MAX_VOCAB_SLOTS || !len.is_power_of_two() {
            return Err(ValenceError::InvalidDimension(
                "vocab len must be power of 2",
            ));
        }
        Ok(Self {
            scale_q16,
            weights_i8,
        })
    }

    pub const fn scale_q16(&self) -> i32 {
        self.scale_q16
    }
    pub fn weights_i8(&self) -> &[i8] {
        &self.weights_i8
    }
}

/// Calibration lookup mode mapping fused `Q16` logits to `u16` probabilities (`0..=65535`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CalibMode {
    /// Legacy v1.0 256-bin step function with hard `[lo_q16, lo_q16 + span_q16]` clamping.
    #[default]
    Step = 0,
    /// Sub-bin integer linear interpolation with monotone saturating hyperbolic/Pade tails.
    Interp = 1,
}

impl CalibMode {
    /// Stable wire identifier emitted in `valence.risk.v1`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Interp => "interp",
        }
    }

    /// Parses CLI `--calib` flag (`step` or `interp`).
    #[must_use]
    pub fn parse_cli(raw: &str) -> Option<Self> {
        match raw {
            "step" => Some(Self::Step),
            "interp" => Some(Self::Interp),
            _ => None,
        }
    }
}

/// Validated 256-entry monotone isotonic calibration lookup table (`u16` in `0..=65535`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibLut256 {
    pub(crate) lo_q16: i32,
    pub(crate) span_q16: i32,
    pub(crate) lut_u16: [u16; 256],
}

impl CalibLut256 {
    pub fn try_new(lo_q16: i32, span_q16: i32, lut_u16: [u16; 256]) -> Result<Self, ValenceError> {
        if span_q16 <= 0 {
            return Err(ValenceError::InvalidSpan(span_q16));
        }
        for (idx, pair) in lut_u16.windows(2).enumerate() {
            if pair[0] > pair[1] {
                return Err(ValenceError::NonMonotoneCalibLut {
                    idx: idx + 1,
                    prev: pair[0],
                    next: pair[1],
                });
            }
        }
        Ok(Self {
            lo_q16,
            span_q16,
            lut_u16,
        })
    }

    /// Identity linear ramp spanning `[-4.0, +4.0]` in `Q16`.
    pub fn linear_default() -> Self {
        let mut lut_u16 = [0u16; 256];
        for (i, slot) in lut_u16.iter_mut().enumerate() {
            *slot = ((i as u32 * 65_535) / 255) as u16;
        }
        Self {
            lo_q16: -4 * 65_536,
            span_q16: 8 * 65_536,
            lut_u16,
        }
    }

    /// Exact integer `Q16` knot coordinate `lo_q16 + ceil(idx * span_q16 / 255)` for `idx in 0..=255`.
    #[inline]
    #[must_use]
    pub const fn knot_q16(&self, idx: u8) -> i64 {
        let lo = self.lo_q16 as i64;
        let span = if self.span_q16 > 0 {
            self.span_q16 as i64
        } else {
            0
        };
        lo + ((idx as i64) * span + 254) / 255
    }

    /// Legacy v1.0 step lookup mapping a `Q16` logit to `0..=65535` (pure integer).
    #[inline]
    pub fn lookup(&self, score_q16: i32) -> u16 {
        if self.span_q16 <= 0 {
            return self.lut_u16[128];
        }
        let hi = i64::from(self.lo_q16) + i64::from(self.span_q16);
        let clamped = i64::from(score_q16).clamp(i64::from(self.lo_q16), hi);
        let num = clamped - i64::from(self.lo_q16);
        let idx = (num.saturating_mul(255) / i64::from(self.span_q16)).clamp(0, 255) as usize;
        self.lut_u16[idx]
    }

    /// Pure-integer sub-bin linear interpolation with monotone saturating hyperbolic/Pade tails.
    ///
    /// Bit-identical to [`Self::lookup`] at all 256 integer knots [`Self::knot_q16`], monotone
    /// across `i32::MIN..=i32::MAX`, zero overflow, and `0 LSB` matched to `cuda/valence_sm89.cu`.
    #[inline]
    pub fn lookup_interp(&self, score_q16: i32) -> u16 {
        if self.span_q16 <= 0 {
            return self.lut_u16[128];
        }
        let lo = i64::from(self.lo_q16);
        let span = i64::from(self.span_q16);
        let hi = lo + span;
        let s = i64::from(score_q16);
        let first = i64::from(self.lut_u16[0]);
        let last = i64::from(self.lut_u16[255]);
        let k = (span / 8).max(1);
        if s >= hi {
            let cap = (last + 65_535) / 2;
            let d = s - hi;
            return (last + ((cap - last) * d) / (d + k)) as u16;
        }
        if s <= lo {
            let floor = first / 2;
            let d = lo - s;
            return (first - ((first - floor) * d) / (d + k)) as u16;
        }
        let num = (s - lo) * 255;
        let idx = (num / span) as usize;
        let x0 = lo + ((idx as i64) * span + 254) / 255;
        let x1 = lo + (((idx as i64) + 1) * span + 254) / 255;
        let dx = (x1 - x0).max(1);
        let ds = (s - x0).clamp(0, dx);
        let a = i64::from(self.lut_u16[idx]);
        let b = i64::from(self.lut_u16[idx + 1]);
        (a + ((b - a) * ds + (dx >> 1)) / dx) as u16
    }

    /// Dispatches [`Self::lookup`] (`Step`) or [`Self::lookup_interp`] (`Interp`).
    #[inline]
    pub fn lookup_mode(&self, score_q16: i32, mode: CalibMode) -> u16 {
        match mode {
            CalibMode::Step => self.lookup(score_q16),
            CalibMode::Interp => self.lookup_interp(score_q16),
        }
    }

    /// Returns `true` when `score_q16` sits on the LUT's terminal plateau or outside `[lo, hi]`,
    /// indicating callers should rank commits by raw `logit_q16` rather than `prob_u16`.
    #[inline]
    #[must_use]
    pub fn is_tail_saturated(&self, score_q16: i32) -> bool {
        if self.span_q16 <= 0 {
            return true;
        }
        let lo = i64::from(self.lo_q16);
        let span = i64::from(self.span_q16);
        let hi = lo + span;
        let s = i64::from(score_q16);
        if s <= lo || s >= hi {
            return true;
        }
        let idx = (((s - lo) * 255) / span).clamp(0, 254) as usize;
        self.lut_u16[idx] == self.lut_u16[255] || self.lut_u16[idx + 1] == self.lut_u16[0]
    }

    pub const fn lo_q16(&self) -> i32 {
        self.lo_q16
    }
    pub const fn span_q16(&self) -> i32 {
        self.span_q16
    }
    pub const fn lut_u16(&self) -> &[u16; 256] {
        &self.lut_u16
    }
}

/// Nested residual anchor fusion parameters (all `Q16` fixed-point).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusionQ16 {
    pub bias_q16: i32,
    pub mlp_mu_q16: i32,
    pub mlp_w_q16: i32,
    pub odt_mu_q16: i32,
    pub odt_w_q16: i32,
    pub voc_mu_q16: i32,
    pub voc_w_q16: i32,
}

impl Default for FusionQ16 {
    fn default() -> Self {
        Self {
            bias_q16: 0,
            mlp_mu_q16: 0,
            mlp_w_q16: 65_536,
            odt_mu_q16: 0,
            odt_w_q16: 0,
            voc_mu_q16: 0,
            voc_w_q16: 0,
        }
    }
}

/// Pure-integer inference output from [`score_features_q10`] or [`score_prestd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValenceScore {
    pub mlp_raw_i32: i32,
    pub mlp_q16: i32,
    pub odt_raw_i32: i32,
    pub odt_q16: i32,
    pub vocab_q16: i32,
    pub total_q16: i32,
    pub prob_u16: u16,
    pub buggy_decision: bool,
    pub tail_saturated: bool,
}

impl ValenceScore {
    /// Raw fused `Q16` log-odds score for tie-free ranking across saturated LUT tails.
    #[inline]
    #[must_use]
    pub const fn logit_q16(&self) -> i32 {
        self.total_q16
    }
}

/// Standardizes raw `Q10 i16` features into `Q8 i16` in `[-2048, +2047]` (pure integer).
///
/// Fails closed if slice lengths disagree.
pub fn standardize_q10_to_q8(
    x_q10: &[i16],
    mu_q10: &[i16],
    inv_sd_q16: &[i32],
    out: &mut [i16],
) -> Result<(), ValenceError> {
    let expected = mu_q10.len();
    if inv_sd_q16.len() != expected || out.len() != expected {
        return Err(ValenceError::InvalidDimension(
            "standardize parameter/output slice length mismatch",
        ));
    }
    if x_q10.len() != expected {
        return Err(ValenceError::FeatureDimMismatch {
            expected,
            got: x_q10.len(),
        });
    }
    for i in 0..expected {
        let diff = i64::from(x_q10[i]) - i64::from(mu_q10[i]);
        let prod = diff.saturating_mul(i64::from(inv_sd_q16[i]));
        let rounded = prod.saturating_add(1i64 << 17) >> 18;
        out[i] = rounded.clamp(-2048, 2047) as i16;
    }
    Ok(())
}

/// Evaluates a validated quantized `MlpI8` on pre-standardized `Q8 i16` inputs.
///
/// Bit-exact across all `i16` values (`-32768..=32767`) with CUDA `sm_89` `__dp4a` kernel.
/// Fails closed if `x_std_q8.len() != mlp.in_dim()`.
pub fn eval_mlp_prestd(x_std_q8: &[i16], mlp: &MlpI8) -> Result<(i32, i32), ValenceError> {
    let expected = usize::from(mlp.in_dim);
    if x_std_q8.len() != expected {
        return Err(ValenceError::FeatureDimMismatch {
            expected,
            got: x_std_q8.len(),
        });
    }
    let mut cur: Vec<i16> = x_std_q8.to_vec();
    let mut next: Vec<i16> = Vec::new();
    for layer in &mlp.layers {
        let in_d = usize::from(layer.in_dim);
        let out_d = usize::from(layer.out_dim);
        next.clear();
        next.resize(out_d, 0);
        let shift = layer.req_shift.min(62);
        let half = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
        for (j, slot) in next.iter_mut().enumerate() {
            let Some(start) = j.checked_mul(in_d) else {
                break;
            };
            let Some(end) = start.checked_add(in_d) else {
                break;
            };
            let Some(row) = layer.w_i8.get(start..end) else {
                break;
            };
            let mut acc: i32 = layer.b_i32.get(j).copied().unwrap_or(0);
            for (&a, &w) in cur.iter().zip(row.iter()) {
                acc = acc.wrapping_add(i32::from(a) * i32::from(w));
            }
            let relu = i64::from(acc.max(0));
            let scaled = relu
                .saturating_mul(i64::from(layer.req_mul))
                .saturating_add(half)
                >> shift;
            let mut q = scaled.clamp(0, 255) as i16;
            if layer.act_mode == ActMode::Relu2 {
                q = ((i32::from(q) * i32::from(q)) >> 8).clamp(0, 255) as i16;
            }
            *slot = q;
        }
        std::mem::swap(&mut cur, &mut next);
    }
    let mut raw: i32 = mlp.out_b_i32;
    for (&a, &w) in cur.iter().zip(mlp.out_w_i8.iter()) {
        raw = raw.wrapping_add(i32::from(a) * i32::from(w));
    }
    let out_shift = mlp.out_shift.min(62);
    let half_o = if out_shift > 0 {
        1i64 << (out_shift - 1)
    } else {
        0
    };
    let q16 = (i64::from(raw)
        .saturating_mul(i64::from(mlp.out_mul))
        .saturating_add(half_o)
        >> out_shift)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    Ok((raw, q16))
}

/// Evaluates a validated branchless oblivious decision table forest in pure integer arithmetic.
///
/// Fails closed if any tree references a feature column `>= x_q10.len()`.
pub fn eval_odt_forest(x_q10: &[i16], forest: &OdtForestI8) -> Result<(i32, i32), ValenceError> {
    let depth = usize::from(forest.depth).min(MAX_ODT_DEPTH);
    let mut raw: i32 = 0;
    for tree in &forest.trees {
        let mut leaf_idx: usize = 0;
        for (&fc, &th) in tree.fcols.iter().zip(tree.thr_q10.iter()).take(depth) {
            let Some(&val) = x_q10.get(usize::from(fc)) else {
                return Err(ValenceError::InvalidFeatureIndex {
                    fcol: fc,
                    n_features: x_q10.len().min(usize::from(u16::MAX)) as u16,
                });
            };
            leaf_idx = (leaf_idx << 1) | usize::from(val > th);
        }
        let leaf = tree.leaves_i8.get(leaf_idx).copied().unwrap_or(0);
        raw = raw.saturating_add(i32::from(leaf));
    }
    let scale_shift = forest.scale_shift.min(62);
    let half = if scale_shift > 0 {
        1i64 << (scale_shift - 1)
    } else {
        0
    };
    let scaled = i64::from(raw)
        .saturating_mul(i64::from(forest.scale_mul))
        .saturating_add(half)
        >> scale_shift;
    let q16 = i64::from(forest.base_q16)
        .saturating_add(scaled)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    Ok((raw, q16))
}

/// Integer square root of a non-negative `u128` via exact binary Newton method.
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n <= 1 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Evaluates an optional signed-hash cross-repo `i8` vocabulary table in pure integer arithmetic.
pub fn eval_vocab_i8(entries: &[(u64, u16)], vocab: &VocabI8) -> i32 {
    let len = vocab.weights_i8.len();
    if len == 0 || !len.is_power_of_two() || entries.is_empty() {
        return 0;
    }
    let mask = (len - 1) as u64;
    let mut raw_dot: i128 = 0;
    let mut norm_sq: u128 = 0;
    for &(hash, count) in entries {
        let slot = (hash & mask) as usize;
        let sign: i128 = if (hash >> 63) == 0 { 1 } else { -1 };
        let tf = i128::from(log1p_count_q12(u64::from(count)));
        let w = i128::from(vocab.weights_i8[slot]);
        raw_dot = raw_dot.saturating_add(w * tf * sign);
        norm_sq = norm_sq.saturating_add((tf as u128) * (tf as u128));
    }
    let norm = isqrt_u128(norm_sq);
    if norm == 0 {
        return 0;
    }
    let scaled = (raw_dot.saturating_mul(i128::from(vocab.scale_q16))) / (norm as i128);
    scaled.clamp(i128::from(i32::MIN), i128::from(i32::MAX)) as i32
}

/// Scores pre-standardized MLP features (`Q8 i16`) + raw `Q10 i16` ODT features + optional vocab
/// under [`CalibMode::Step`] (bit-exact v1.0 default).
pub fn score_prestd(
    model: &ValenceModel,
    x_q10: &[i16],
    x_std_q8: &[i16],
    vocab_entries: &[(u64, u16)],
) -> Result<ValenceScore, ValenceError> {
    score_prestd_with_calib(model, x_q10, x_std_q8, vocab_entries, CalibMode::Step)
}

/// Scores pre-standardized MLP features (`Q8 i16`) + raw `Q10 i16` ODT features + optional vocab
/// with an explicit [`CalibMode`].
///
/// Fails closed if `x_q10.len() != model.n_features()` or `x_std_q8.len() != model.n_features()`.
pub fn score_prestd_with_calib(
    model: &ValenceModel,
    x_q10: &[i16],
    x_std_q8: &[i16],
    vocab_entries: &[(u64, u16)],
    calib_mode: CalibMode,
) -> Result<ValenceScore, ValenceError> {
    let expected = usize::from(model.n_features);
    if x_q10.len() != expected {
        return Err(ValenceError::FeatureDimMismatch {
            expected,
            got: x_q10.len(),
        });
    }
    if x_std_q8.len() != expected {
        return Err(ValenceError::FeatureDimMismatch {
            expected,
            got: x_std_q8.len(),
        });
    }
    let (mlp_raw_i32, mlp_q16) = match model.mlp.as_ref() {
        Some(m) => eval_mlp_prestd(x_std_q8, m)?,
        None => (0, 0),
    };
    let (odt_raw_i32, odt_q16) = match model.odt.as_ref() {
        Some(o) => eval_odt_forest(x_q10, o)?,
        None => (0, 0),
    };
    let vocab_q16 = model
        .vocab
        .as_ref()
        .map_or(0, |v| eval_vocab_i8(vocab_entries, v));

    let f = &model.fusion;
    let t_mlp = ((i64::from(mlp_q16) - i64::from(f.mlp_mu_q16))
        .saturating_mul(i64::from(f.mlp_w_q16)))
        >> 16;
    let t_odt = ((i64::from(odt_q16) - i64::from(f.odt_mu_q16))
        .saturating_mul(i64::from(f.odt_w_q16)))
        >> 16;
    let t_voc = ((i64::from(vocab_q16) - i64::from(f.voc_mu_q16))
        .saturating_mul(i64::from(f.voc_w_q16)))
        >> 16;
    let total_q16 = i64::from(f.bias_q16)
        .saturating_add(t_mlp)
        .saturating_add(t_odt)
        .saturating_add(t_voc)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let prob_u16 = model.calib.lookup_mode(total_q16, calib_mode);
    let tail_saturated = model.calib.is_tail_saturated(total_q16);
    Ok(ValenceScore {
        mlp_raw_i32,
        mlp_q16,
        odt_raw_i32,
        odt_q16,
        vocab_q16,
        total_q16,
        prob_u16,
        buggy_decision: prob_u16 >= 32_768,
        tail_saturated,
    })
}

/// Scores raw `Q10 i16` feature vector under [`CalibMode::Step`] (bit-exact v1.0 default).
pub fn score_features_q10(
    model: &ValenceModel,
    x_q10: &[i16],
    vocab_entries: &[(u64, u16)],
) -> Result<ValenceScore, ValenceError> {
    score_features_q10_with_calib(model, x_q10, vocab_entries, CalibMode::Step)
}

/// Scores raw `Q10 i16` feature vector with an explicit [`CalibMode`].
///
/// Fails closed if `x_q10.len() != model.n_features()`.
pub fn score_features_q10_with_calib(
    model: &ValenceModel,
    x_q10: &[i16],
    vocab_entries: &[(u64, u16)],
    calib_mode: CalibMode,
) -> Result<ValenceScore, ValenceError> {
    let expected = usize::from(model.n_features);
    if x_q10.len() != expected {
        return Err(ValenceError::FeatureDimMismatch {
            expected,
            got: x_q10.len(),
        });
    }
    let mut x_std = vec![0i16; expected];
    if let Some(mlp) = &model.mlp {
        standardize_q10_to_q8(x_q10, &mlp.mu_q10, &mlp.inv_sd_q16, &mut x_std)?;
    }
    score_prestd_with_calib(model, x_q10, &x_std, vocab_entries, calib_mode)
}
