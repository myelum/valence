#![forbid(unsafe_code)]

//! Pure-integer (`i8/i16/i32/i64`) zero-dependency VALENCE v1.0 commit defect risk engine.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external dependencies, zero floating-point math,
//! zero filesystem or network access, and bounded input scanning (`MAX_GUARD_STDIN_BYTES = 2 MiB`).

pub mod atoms;
pub mod bonds;
pub mod codec;
pub mod extract;
pub mod full184;
pub mod inference;
pub mod lang;
pub mod math;
pub mod model;
pub mod s4_atoms;
pub mod s4_exact;
pub mod s4_hunk;
pub mod scan;
pub mod stats;
pub mod v05_geo;
pub mod wave;
pub mod weights;

use std::borrow::Cow;

pub use atoms::{
    ATOM_FILE_BOUNDARY, ATOM_HUNK_BOUNDARY, AtomMeta, AtomPolarity, AtomToken, MAX_SEQ_TOKENS,
    ident_to_atom, ident_to_atom_for_lang, is_guard_word, keyword_atom, keyword_atom_for_lang,
    number_atom, op_atom, split_camel_lower, verb_atom,
};
pub use codec::{VALENCE1_MAGIC, VALENCE1_VERSION, ValenceError, decode_model, encode_model};
pub use extract::{
    MAX_DIFF_SCAN_BYTES, MAX_LINE_BYTES, MAX_PROD_FILES_TRACKED, MAX_TOTAL_SCAN_LINES,
    MAX_VALENCE_DIFF_LINES, ValenceExtraction, extract_valence_diff,
    extract_valence_diff_with_featureset,
};
pub use full184::{
    Full184Extraction, VALENCE_FULL_DIM, extract_full184_diff, extract_full184_diff_with_featureset,
};
pub use inference::{
    ActMode, CalibLut256, CalibMode, FusionQ16, MAX_FEATURES, MAX_MLP_HIDDEN, MAX_MLP_LAYERS,
    MAX_ODT_DEPTH, MAX_ODT_TREES, MAX_VOCAB_SLOTS, MlpI8, MlpLayerI8, OdtForestI8, OdtTreeI8,
    ValenceModel, ValenceScore, VocabI8, eval_mlp_prestd, eval_odt_forest, eval_vocab_i8,
    isqrt_u128, score_features_q10, score_features_q10_with_calib, score_prestd,
    score_prestd_with_calib, standardize_q10_to_q8,
};
pub use lang::{FeatureSet, FileInfo, LangId, classify_file};
pub use model::FLAG_FEATSET_V11;
pub use stats::{
    MAX_DISTINCT_KEYS, TRUNC_ATOM_SEQ, TRUNC_CHANGED_LINES, TRUNC_DIFF_BYTES, TRUNC_DISTINCT_KEYS,
    TRUNC_LINE_BYTES, TRUNC_PROD_FILES, TRUNC_TOTAL_LINES, VALENCE_ATOMC_DIM, VALENCE_BONDS_DIM,
    VALENCE_NOVEL_DIM, entropy_h1_h2_q10, jsd_l1_q10, ln_u64_q12, ratio_q10, slog1p_i64_q10,
    slog1p_u64_q10,
};
pub use weights::{
    NANO_V11_WEIGHTS_BYTES, NANO_V11_WEIGHTS_SHA256, NANO_WEIGHTS_BYTES, NANO_WEIGHTS_SHA256,
    SMALL_V11_WEIGHTS_BYTES, SMALL_V11_WEIGHTS_SHA256, SMALL_WEIGHTS_BYTES, SMALL_WEIGHTS_SHA256,
    embedded_model, embedded_weight_bytes, expected_weight_sha256, sha256_hex,
};

/// Maximum unified diff byte budget scanned by [`score_unified_diff`] (`2 MiB`).
pub const MAX_GUARD_STDIN_BYTES: usize = 2 * 1024 * 1024;

/// Default high-risk warning threshold in integer basis points (`6500` = `0.6500`).
pub const DEFAULT_WARN_THRESHOLD_BPS: u16 = 6_500;

/// Embedded VALENCE v1.0 and v1.1 Polyglot weight profiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ValenceProfile {
    /// Frozen v1.0 51.6 KiB MLP + 512x6 ODT model (`small_52kb`, `FeatureSet::V10`).
    #[default]
    Small,
    /// Frozen v1.0 7.6 KiB MLP-only model (`nano_8kb`, `FeatureSet::V10`).
    Nano,
    /// Retrained v1.1 Polyglot 51.6 KiB MLP + 512x6 ODT model (`small_v11_52kb`, `FeatureSet::V11`).
    SmallV11,
    /// Retrained v1.1 Polyglot 7.6 KiB MLP-only model (`nano_v11_8kb`, `FeatureSet::V11`).
    NanoV11,
}

impl ValenceProfile {
    /// Stable wire identifier emitted in `valence.risk.v1`.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Small => "small_52kb",
            Self::Nano => "nano_8kb",
            Self::SmallV11 => "small_v11_52kb",
            Self::NanoV11 => "nano_v11_8kb",
        }
    }

    /// Parses CLI `--model` flag (`small`, `nano`, `small-v11`, `nano-v11`, plus canonical wire names).
    #[must_use]
    pub fn parse_cli(raw: &str) -> Option<Self> {
        match raw {
            "small" | "small_52kb" => Some(Self::Small),
            "nano" | "nano_8kb" => Some(Self::Nano),
            "small-v11" | "small_v11" | "small_v11_52kb" => Some(Self::SmallV11),
            "nano-v11" | "nano_v11" | "nano_v11_8kb" => Some(Self::NanoV11),
            _ => None,
        }
    }
}

/// Three-way Stage-0 risk triage band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiskBand {
    /// Confidently clean: safe to skip Stage-1 LLM review.
    Low,
    /// Ambiguous band around decision boundary: candidate for Stage-0 cascade escalation.
    Uncertain,
    /// Above warning threshold: high defect risk.
    High,
}

impl RiskBand {
    /// Stable wire identifier emitted in `valence.risk.v1`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Uncertain => "uncertain",
            Self::High => "high",
        }
    }
}

/// Complete pure-integer risk report returned by [`score_unified_diff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiskReport {
    pub profile: ValenceProfile,
    pub calib_mode: CalibMode,
    pub logit_q16: i32,
    pub mlp_q16: i32,
    pub odt_q16: i32,
    pub prob_q16: u16,
    pub prob_bps: u16,
    pub band: RiskBand,
    pub recommend_escalate: bool,
    pub tail_saturated: bool,
    pub truncation_flags: u32,
    pub files_seen: u32,
    pub hunks_seen: u32,
}

impl RiskReport {
    /// Tie-free ranking key `(logit_q16, prob_q16)` preserving strict ordering on saturated tails.
    #[inline]
    #[must_use]
    pub const fn ranking_key(&self) -> (i32, u16) {
        (self.logit_q16, self.prob_q16)
    }
}

/// Converts a calibrated `Q16` probability (`0..=65535`) into rounded integer basis points (`0..=10000`).
#[inline]
#[must_use]
pub const fn prob_q16_to_bps(prob_q16: u16) -> u16 {
    (((prob_q16 as u32) * 10_000 + 32_767) / 65_535) as u16
}

/// Classifies `prob_bps` (`0..=10000`) into [`RiskBand`] using `high_threshold_bps` (`0..=10000`).
///
/// For `high_threshold_bps > 5000`, the lower boundary is symmetric (`10000 - high_threshold_bps`),
/// yielding `[0.35, 0.65)` as the default uncertain band around `0.50`.
#[inline]
#[must_use]
pub const fn classify_band(prob_bps: u16, high_threshold_bps: u16) -> RiskBand {
    let high = if high_threshold_bps > 10_000 {
        10_000
    } else {
        high_threshold_bps
    };
    if prob_bps >= high {
        return RiskBand::High;
    }
    let low = if high > 5_000 {
        10_000 - high
    } else {
        high.saturating_sub(1_500)
    };
    if prob_bps < low {
        RiskBand::Low
    } else {
        RiskBand::Uncertain
    }
}

/// Parses a decimal threshold string in `[0, 1]` into integer basis points (`0..=10000`) with zero floats.
pub fn parse_threshold_bps(raw: &str) -> Result<u16, String> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('-') || s.starts_with('+') {
        return Err(format!(
            "invalid threshold '{raw}': expected decimal in [0.0, 1.0]"
        ));
    }
    let (int_part, frac_part) = match s.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') {
                return Err(format!(
                    "invalid threshold '{raw}': multiple decimal points"
                ));
            }
            (i, f)
        }
        None => (s, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(format!("invalid threshold '{raw}': missing digits"));
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "invalid threshold '{raw}': expected ASCII decimal digits in [0.0, 1.0]"
        ));
    }
    let whole: u32 = if int_part.is_empty() {
        0
    } else {
        int_part
            .parse::<u32>()
            .map_err(|_| format!("invalid threshold '{raw}': integer part out of range"))?
    };
    if whole > 1 {
        return Err(format!("invalid threshold '{raw}': must be <= 1.0"));
    }
    let fb = frac_part.as_bytes();
    let mut bps: u32 = whole * 10_000;
    let weights = [1_000u32, 100, 10, 1];
    for (idx, &w) in weights.iter().enumerate() {
        if let Some(&ch) = fb.get(idx) {
            bps += u32::from(ch - b'0') * w;
        }
    }
    if let Some(&fifth) = fb.get(4)
        && fifth >= b'5'
    {
        bps += 1;
    }
    if bps > 10_000 {
        return Err(format!("invalid threshold '{raw}': must be <= 1.0"));
    }
    Ok(bps as u16)
}

fn bounded_diff_text(diff: &[u8]) -> (Cow<'_, str>, u8) {
    let (slice, input_trunc) = if diff.len() > MAX_GUARD_STDIN_BYTES {
        let mut end = MAX_GUARD_STDIN_BYTES;
        // Back up at most 3 bytes if the 2 MiB cut landed inside a UTF-8 codepoint.
        let floor = end.saturating_sub(3);
        while end > floor && (diff[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        (&diff[..end], TRUNC_DIFF_BYTES)
    } else {
        (diff, 0u8)
    };
    let text = match std::str::from_utf8(slice) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => String::from_utf8_lossy(slice),
    };
    (text, input_trunc)
}

/// Scores a raw unified diff byte slice using the embedded VALENCE v1.0 model at default thresholds.
///
/// Inputs larger than [`MAX_GUARD_STDIN_BYTES`] (`2 MiB`) are truncated safely at a UTF-8 boundary
/// with [`TRUNC_DIFF_BYTES`] recorded in [`RiskReport::truncation_flags`].
pub fn score_unified_diff(
    diff: &[u8],
    profile: ValenceProfile,
) -> Result<RiskReport, ValenceError> {
    score_unified_diff_with_threshold(diff, profile, DEFAULT_WARN_THRESHOLD_BPS)
}

/// Scores a raw unified diff byte slice with an explicit high-risk threshold in basis points (`0..=10000`).
pub fn score_unified_diff_with_threshold(
    diff: &[u8],
    profile: ValenceProfile,
    high_threshold_bps: u16,
) -> Result<RiskReport, ValenceError> {
    score_unified_diff_with_options(diff, profile, high_threshold_bps, CalibMode::Step)
}

/// Scores a raw unified diff byte slice with explicit threshold and [`CalibMode`].
pub fn score_unified_diff_with_options(
    diff: &[u8],
    profile: ValenceProfile,
    high_threshold_bps: u16,
    calib_mode: CalibMode,
) -> Result<RiskReport, ValenceError> {
    let model = embedded_model(profile)?;
    let (text, input_trunc) = bounded_diff_text(diff);
    let ext = extract_full184_diff_with_featureset(text.as_ref(), model.feature_set());
    let score = score_features_q10_with_calib(
        model,
        &ext.features_q10,
        &ext.novel.code_subwords,
        calib_mode,
    )?;
    let prob_bps = prob_q16_to_bps(score.prob_u16);
    let band = classify_band(prob_bps, high_threshold_bps);
    Ok(RiskReport {
        profile,
        calib_mode,
        logit_q16: score.total_q16,
        mlp_q16: score.mlp_q16,
        odt_q16: score.odt_q16,
        prob_q16: score.prob_u16,
        prob_bps,
        band,
        recommend_escalate: band == RiskBand::Uncertain,
        tail_saturated: score.tail_saturated,
        truncation_flags: u32::from(ext.truncated_flags | input_trunc),
        files_seen: ext.novel.files_seen,
        hunks_seen: ext.novel.hunks_seen,
    })
}
