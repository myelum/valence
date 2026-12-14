#![deny(unsafe_code)]

//! Pure-integer zero-dependency VALENCE diff defect-risk scoring engine (`v1.0` & `v1.1`).

pub mod compat;
pub mod diff;
pub mod infer;
pub mod intern;
pub mod math;
pub mod model;
pub mod novel;
pub mod s4;
mod simd_x86;
pub mod tables;
pub mod v05;
pub mod weights;

use std::sync::atomic::{AtomicUsize, Ordering};

pub use compat::{
    Full184Extraction, VALENCE_FULL_DIM, extract_full184_diff,
    extract_full184_diff_with_featureset, extract_valence_diff,
    extract_valence_diff_with_featureset, ident_to_atom, ident_to_atom_for_lang, scan,
    split_camel_lower,
};
pub use diff::{MAX_GUARD_STDIN_BYTES, classify_file};
pub use infer::{
    LOW_BAND_MAX_BPS, PROB_SCALE, TriageBand, TriageMode, TriageScore, ValenceScore,
    eval_mlp_prestd, eval_odt_forest, eval_vocab_i8, low_band_threshold_bps, prob_q16_to_bps,
    score_features_q10, score_features_q10_with_calib, score_prestd, score_prestd_with_calib,
    standardize_q10_to_q8, triage_features_q10,
};
pub use intern::Workspace;
pub use math::{
    CHANNELS, COS_LUT, FNV_OFFSET_BASIS, LN2_Q16, Q12, SCALE_UNIT, clamp_i16, cos_u8,
    entropy_h1_h2_q10, fnv64_finish, fnv64_mix, fnv64_pair, fnv64_step, isqrt_u128, jsd_l1_q10,
    ln_u64_q12, log1p_count_q10, log1p_count_q12, log1p_q10, log1p_q12, log2_count_q12, ratio_q10,
    shannon_entropy_q12, sin_u8, slog1p_i64_q10, slog1p_u64_q10, splitmix64,
};
pub use model::{
    ActMode, CalibLut256, CalibMode, FLAG_FEATSET_V11, FLAG_HAS_MLP, FLAG_HAS_ODT, FLAG_HAS_VOCAB,
    FusionQ16, MAX_FEATURES, MAX_MLP_HIDDEN, MAX_MLP_LAYERS, MAX_ODT_DEPTH, MAX_ODT_TREES,
    MAX_VOCAB_SLOTS, MlpI8, MlpLayerI8, OdtBounds, OdtForestI8, OdtTreeI8, VALENCE1_MAGIC,
    VALENCE1_VERSION, ValenceError, ValenceModel, VocabI8, decode_model, encode_model,
};
pub use novel::{
    ATOM_FILE_BOUNDARY, ATOM_HUNK_BOUNDARY, AtomMeta, AtomPolarity, AtomToken, MAX_DIFF_SCAN_BYTES,
    MAX_DISTINCT_KEYS, MAX_LINE_BYTES, MAX_PROD_FILES_TRACKED, MAX_SEQ_TOKENS,
    MAX_TOTAL_SCAN_LINES, MAX_VALENCE_DIFF_LINES, TRUNC_ATOM_SEQ, TRUNC_CHANGED_LINES,
    TRUNC_DIFF_BYTES, TRUNC_DISTINCT_KEYS, TRUNC_LINE_BYTES, TRUNC_PROD_FILES, TRUNC_TOTAL_LINES,
    VALENCE_ATOMC_DIM, VALENCE_BONDS_DIM, VALENCE_NOVEL_DIM, ValenceExtraction,
};
pub use tables::{
    FeatureSet, FileInfo, FileRole, JAVA_KEYWORDS, LangId, char_literal_end, is_comment_line,
    is_guard_word, is_import_line, is_lang_guard, is_lang_keyword, keyword_atom,
    keyword_atom_for_lang, line_is_sig, number_atom, op_atom, verb_atom,
};
pub use v05::{Wave64, Wave64Sum};
pub use weights::{
    NANO_V11_WEIGHTS_BYTES, NANO_V11_WEIGHTS_SHA256, NANO_WEIGHTS_BYTES, NANO_WEIGHTS_SHA256,
    SMALL_V11_WEIGHTS_BYTES, SMALL_V11_WEIGHTS_SHA256, SMALL_WEIGHTS_BYTES, SMALL_WEIGHTS_SHA256,
    embedded_model, embedded_weight_bytes, expected_weight_sha256, sha256_hex,
};

pub const DEFAULT_WARN_THRESHOLD_BPS: u16 = 6_500;
pub const SCHEMA_RISK_V1: &str = "valence.risk.v1";
pub const SCHEMA_TRIAGE_V1: &str = "valence.triage.v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ValenceProfile {
    #[default]
    Small,
    Nano,
    SmallV11,
    NanoV11,
}

impl ValenceProfile {
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Small => "small_52kb",
            Self::Nano => "nano_8kb",
            Self::SmallV11 => "small_v11_52kb",
            Self::NanoV11 => "nano_v11_8kb",
        }
    }
    #[must_use]
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Nano => "nano",
            Self::SmallV11 => "small-v11",
            Self::NanoV11 => "nano-v11",
        }
    }
    #[must_use]
    pub const fn feature_set(self) -> FeatureSet {
        match self {
            Self::Small | Self::Nano => FeatureSet::V10,
            Self::SmallV11 | Self::NanoV11 => FeatureSet::V11,
        }
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiskBand {
    Low,
    Uncertain,
    High,
}

impl RiskBand {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Uncertain => "uncertain",
            Self::High => "high",
        }
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriageReport {
    pub profile: ValenceProfile,
    pub calib_mode: CalibMode,
    pub mode: TriageMode,
    pub score: TriageScore,
    pub truncation_flags: u32,
    pub files_seen: u32,
    pub hunks_seen: u32,
}

#[inline]
#[must_use]
pub const fn classify_band(prob_bps: u16, high_threshold_bps: u16) -> RiskBand {
    let high = if high_threshold_bps > 10_000 {
        10_000
    } else {
        high_threshold_bps
    };
    if prob_bps >= high {
        RiskBand::High
    } else if prob_bps < low_band_threshold_bps(high) {
        RiskBand::Low
    } else {
        RiskBand::Uncertain
    }
}

pub fn parse_threshold_bps(raw: &str) -> Result<u16, String> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('-') {
        return Err(format!("invalid threshold '{raw}'"));
    }
    let (ip, fp) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s, ""),
    };
    if (ip.is_empty() && fp.is_empty())
        || !ip.bytes().all(|b| b.is_ascii_digit())
        || !fp.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!("invalid threshold '{raw}'"));
    }
    let whole: u32 = if ip.is_empty() {
        0
    } else {
        ip.parse()
            .map_err(|_| format!("invalid threshold '{raw}'"))?
    };
    let mut frac: u32 = 0;
    for (idx, b) in fp.bytes().take(4).enumerate() {
        frac += u32::from(b - b'0') * [1000, 100, 10, 1][idx];
    }
    if fp.as_bytes().get(4).is_some_and(|&b| b >= b'5') {
        frac += 1;
    }
    let bps = whole.saturating_mul(10_000).saturating_add(frac);
    if bps > 10_000 {
        return Err(format!("threshold '{raw}' out of range [0.0, 1.0]"));
    }
    Ok(bps as u16)
}

pub fn extract_full184_q10_with(
    ws: &mut Workspace,
    diff: &str,
    fs: FeatureSet,
) -> ([i16; VALENCE_FULL_DIM], u8, u32, u32) {
    compat::extract_full184_into(ws, diff, fs, false)
}

pub fn score_unified_diff(
    diff: &[u8],
    profile: ValenceProfile,
) -> Result<RiskReport, ValenceError> {
    score_unified_diff_with_threshold(diff, profile, DEFAULT_WARN_THRESHOLD_BPS)
}

pub fn score_unified_diff_with_threshold(
    diff: &[u8],
    profile: ValenceProfile,
    high_threshold_bps: u16,
) -> Result<RiskReport, ValenceError> {
    score_unified_diff_with_options(diff, profile, high_threshold_bps, CalibMode::Step)
}

pub fn score_unified_diff_with_options(
    diff: &[u8],
    profile: ValenceProfile,
    high_bps: u16,
    calib: CalibMode,
) -> Result<RiskReport, ValenceError> {
    score_diff_bytes_with_calib(diff, profile, high_bps, calib)
}

pub fn score_with(
    ws: &mut Workspace,
    diff: &[u8],
    profile: ValenceProfile,
    high_bps: u16,
    calib: CalibMode,
) -> Result<RiskReport, ValenceError> {
    let model = embedded_model(profile)?;
    let (text, in_t) = diff::bounded_diff_text(diff);
    let (feats, ext_t, files_seen, hunks_seen) =
        compat::extract_full184_into(ws, text.as_ref(), model.feature_set(), false);
    let sc = score_features_q10_with_calib(model, &feats, &[], calib)?;
    let prob_bps = prob_q16_to_bps(sc.prob_u16);
    let band = classify_band(prob_bps, high_bps);
    Ok(RiskReport {
        profile,
        calib_mode: calib,
        logit_q16: sc.total_q16,
        mlp_q16: sc.mlp_q16,
        odt_q16: sc.odt_q16,
        prob_q16: sc.prob_u16,
        prob_bps,
        band,
        recommend_escalate: band == RiskBand::Uncertain,
        tail_saturated: sc.tail_saturated,
        truncation_flags: u32::from(ext_t | in_t),
        files_seen,
        hunks_seen,
    })
}

pub fn score_raw_with(
    ws: &mut Workspace,
    diff: &[u8],
    profile: ValenceProfile,
    calib: CalibMode,
) -> Result<ValenceScore, ValenceError> {
    let model = embedded_model(profile)?;
    let (text, _) = diff::bounded_diff_text(diff);
    let (feats, _, _, _) =
        compat::extract_full184_into(ws, text.as_ref(), model.feature_set(), false);
    score_features_q10_with_calib(model, &feats, &[], calib)
}

pub fn triage_with(
    ws: &mut Workspace,
    diff: &[u8],
    profile: ValenceProfile,
    calib: CalibMode,
    mode: TriageMode,
) -> Result<TriageReport, ValenceError> {
    let model = embedded_model(profile)?;
    let (text, in_t) = diff::bounded_diff_text(diff);
    let (feats, ext_t, files_seen, hunks_seen) =
        compat::extract_full184_into(ws, text.as_ref(), model.feature_set(), false);
    let score = triage_features_q10(model, &feats, &[], calib, mode)?;
    Ok(TriageReport {
        profile,
        calib_mode: calib,
        mode,
        score,
        truncation_flags: u32::from(ext_t | in_t),
        files_seen,
        hunks_seen,
    })
}

pub fn score_diff_bytes_with_calib(
    diff: &[u8],
    profile: ValenceProfile,
    high_bps: u16,
    calib: CalibMode,
) -> Result<RiskReport, ValenceError> {
    compat::with_tls_workspace(|ws| score_with(ws, diff, profile, high_bps, calib))
}

pub fn score_diff_bytes(
    diff: &[u8],
    profile: ValenceProfile,
    high_bps: u16,
) -> Result<RiskReport, ValenceError> {
    score_diff_bytes_with_calib(diff, profile, high_bps, CalibMode::Step)
}

/// Lightweight online-CPU count without pulling `std::sys::thread::unix::cgroups` (~10 KiB).
#[must_use]
pub fn default_thread_count() -> usize {
    if let Ok(s) = std::fs::read_to_string("/sys/devices/system/cpu/online") {
        let mut n = 0usize;
        for part in s.trim().split(',') {
            n += match part.split_once('-') {
                Some((a, b)) => match (a.parse::<usize>(), b.parse::<usize>()) {
                    (Ok(x), Ok(y)) if y >= x => y - x + 1,
                    _ => 0,
                },
                None => usize::from(part.parse::<usize>().is_ok()),
            };
        }
        if n > 0 {
            return n;
        }
    }
    4
}

fn run_parallel_batch<T: Send>(
    diffs: &[&[u8]],
    threads: usize,
    work: &(impl Fn(&mut Workspace, &[u8]) -> Result<T, ValenceError> + Sync),
) -> Result<Vec<T>, ValenceError> {
    let n = diffs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let nt = (if threads == 0 {
        default_thread_count()
    } else {
        threads
    })
    .max(1)
    .min(n);
    if nt == 1 {
        let mut ws = Workspace::new();
        let mut out = Vec::with_capacity(n);
        for &d in diffs {
            out.push(work(&mut ws, d)?);
        }
        return Ok(out);
    }
    let cursor = AtomicUsize::new(0);
    let mut chunks: Vec<Vec<(usize, Result<T, ValenceError>)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for _ in 0..nt {
            let cur = &cursor;
            handles.push(s.spawn(move || {
                let (mut ws, mut local) = (Workspace::new(), Vec::with_capacity((n / nt) + 4));
                loop {
                    let i = cur.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    local.push((i, work(&mut ws, diffs[i])));
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(part) => part,
                Err(payload) => std::panic::resume_unwind(payload),
            })
            .collect()
    });
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for part in chunks.drain(..) {
        for (i, r) in part {
            slots[i] = Some(r?);
        }
    }
    Ok(slots.into_iter().flatten().collect())
}

pub fn score_batch(
    diffs: &[&[u8]],
    profile: ValenceProfile,
    calib: CalibMode,
    threads: usize,
) -> Result<Vec<RiskReport>, ValenceError> {
    let _ = embedded_model(profile)?;
    run_parallel_batch(diffs, threads, &|ws, d| {
        score_with(ws, d, profile, DEFAULT_WARN_THRESHOLD_BPS, calib)
    })
}

pub fn score_batch_raw(
    diffs: &[&[u8]],
    profile: ValenceProfile,
    calib: CalibMode,
    threads: usize,
) -> Result<Vec<ValenceScore>, ValenceError> {
    let _ = embedded_model(profile)?;
    run_parallel_batch(diffs, threads, &|ws, d| {
        score_raw_with(ws, d, profile, calib)
    })
}

pub fn triage_batch(
    diffs: &[&[u8]],
    profile: ValenceProfile,
    calib: CalibMode,
    mode: TriageMode,
    threads: usize,
) -> Result<Vec<TriageReport>, ValenceError> {
    let _ = embedded_model(profile)?;
    run_parallel_batch(diffs, threads, &|ws, d| {
        triage_with(ws, d, profile, calib, mode)
    })
}
