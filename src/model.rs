//! Validated pure-integer VALENCE1 model structures, binary codec, and swing-sorted ODT bounds.

use std::fmt;

use crate::intern::heapsort_by_u64;
use crate::tables::FeatureSet;

pub const VALENCE1_MAGIC: [u8; 8] = *b"VALENCE1";
pub const VALENCE1_VERSION: u32 = 1;
pub const FLAG_HAS_MLP: u32 = 1 << 0;
pub const FLAG_HAS_ODT: u32 = 1 << 1;
pub const FLAG_HAS_VOCAB: u32 = 1 << 2;
pub const FLAG_FEATSET_V11: u32 = 1 << 3;
const KNOWN_FLAGS_MASK: u32 = FLAG_HAS_MLP | FLAG_HAS_ODT | FLAG_HAS_VOCAB | FLAG_FEATSET_V11;

pub const MAX_FEATURES: usize = 1024;
pub const MAX_MLP_LAYERS: usize = 4;
pub const MAX_MLP_HIDDEN: usize = 512;
pub const MAX_ODT_TREES: usize = 8192;
pub const MAX_ODT_DEPTH: usize = 8;
pub const MAX_VOCAB_SLOTS: usize = 1_048_576;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValenceError {
    InvalidMagic,
    UnsupportedVersion(u32),
    UnknownFlags(u32),
    Truncated { need: usize, remaining: usize },
    TrailingBytes(usize),
    InvalidDimension(&'static str),
    InvalidFeatureIndex { fcol: u16, n_features: u16 },
    InvalidShift(u8),
    InvalidActMode(u8),
    InvalidSpan(i32),
    NonMonotoneCalibLut { idx: usize, prev: u16, next: u16 },
    FeatureDimMismatch { expected: usize, got: usize },
}

impl fmt::Display for ValenceError {
    #[cold]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid VALENCE1 header magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported VALENCE1 version: {v}"),
            Self::UnknownFlags(fl) => write!(f, "unknown VALENCE1 flags: 0x{fl:08x}"),
            Self::Truncated { need, remaining } => {
                write!(
                    f,
                    "truncated VALENCE1 payload: need {need}B, have {remaining}B"
                )
            }
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in VALENCE1"),
            Self::InvalidDimension(msg) => write!(f, "invalid VALENCE1 dimension: {msg}"),
            Self::InvalidFeatureIndex { fcol, n_features } => {
                write!(
                    f,
                    "ODT feature index {fcol} out of bounds for n_features={n_features}"
                )
            }
            Self::InvalidShift(s) => write!(f, "invalid fixed-point right shift: {s}"),
            Self::InvalidActMode(a) => write!(f, "invalid MLP activation mode: {a}"),
            Self::InvalidSpan(sp) => write!(f, "invalid calibration LUT span_q16: {sp}"),
            Self::NonMonotoneCalibLut { idx, prev, next } => write!(
                f,
                "non-monotone calibration LUT at index {idx}: {prev} > {next}"
            ),
            Self::FeatureDimMismatch { expected, got } => {
                write!(f, "feature length mismatch: expected {expected}, got {got}")
            }
        }
    }
}
impl std::error::Error for ValenceError {}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActMode {
    Relu = 0,
    Relu2 = 1,
}
impl ActMode {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Relu),
            1 => Some(Self::Relu2),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CalibMode {
    #[default]
    Step = 0,
    Interp = 1,
}
impl CalibMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Interp => "interp",
        }
    }
    #[must_use]
    pub fn parse_cli(raw: &str) -> Option<Self> {
        match raw {
            "step" => Some(Self::Step),
            "interp" => Some(Self::Interp),
            _ => None,
        }
    }
}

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
        for i in 1..256 {
            if lut_u16[i - 1] > lut_u16[i] {
                return Err(ValenceError::NonMonotoneCalibLut {
                    idx: i,
                    prev: lut_u16[i - 1],
                    next: lut_u16[i],
                });
            }
        }
        Ok(Self {
            lo_q16,
            span_q16,
            lut_u16,
        })
    }
    pub fn linear_default() -> Self {
        Self {
            lo_q16: -4 * 65_536,
            span_q16: 8 * 65_536,
            lut_u16: std::array::from_fn(|i| ((i as u32 * 65_535) / 255) as u16),
        }
    }
    #[inline]
    #[must_use]
    pub const fn knot_q16(&self, idx: u8) -> i64 {
        let span = if self.span_q16 > 0 {
            self.span_q16 as i64
        } else {
            0
        };
        (self.lo_q16 as i64) + ((idx as i64) * span + 254) / 255
    }
    #[inline]
    pub fn lookup(&self, score_q16: i32) -> u16 {
        if self.span_q16 <= 0 {
            return self.lut_u16[128];
        }
        let lo = i64::from(self.lo_q16);
        let span = i64::from(self.span_q16);
        let clamped = i64::from(score_q16).clamp(lo, lo + span);
        self.lut_u16[(((clamped - lo).saturating_mul(255) / span).clamp(0, 255)) as usize]
    }
    #[inline]
    pub fn lookup_interp(&self, score_q16: i32) -> u16 {
        if self.span_q16 <= 0 {
            return self.lut_u16[128];
        }
        let (lo, span, s) = (
            i64::from(self.lo_q16),
            i64::from(self.span_q16),
            i64::from(score_q16),
        );
        let (hi, first, last, k) = (
            lo + span,
            i64::from(self.lut_u16[0]),
            i64::from(self.lut_u16[255]),
            (span / 8).max(1),
        );
        if s >= hi {
            let d = s - hi;
            return (last + (((last + 65_535) / 2 - last) * d) / (d + k)) as u16;
        }
        if s <= lo {
            let d = lo - s;
            return (first - ((first - first / 2) * d) / (d + k)) as u16;
        }
        let idx = (((s - lo) * 255) / span) as usize;
        let x0 = lo + ((idx as i64) * span + 254) / 255;
        let x1 = lo + (((idx as i64) + 1) * span + 254) / 255;
        let dx = (x1 - x0).max(1);
        let ds = (s - x0).clamp(0, dx);
        let (a, b) = (
            i64::from(self.lut_u16[idx]),
            i64::from(self.lut_u16[idx + 1]),
        );
        (a + ((b - a) * ds + (dx >> 1)) / dx) as u16
    }
    #[inline]
    pub fn lookup_mode(&self, score_q16: i32, mode: CalibMode) -> u16 {
        match mode {
            CalibMode::Step => self.lookup(score_q16),
            CalibMode::Interp => self.lookup_interp(score_q16),
        }
    }
    #[inline]
    #[must_use]
    pub fn is_tail_saturated(&self, score_q16: i32) -> bool {
        if self.span_q16 <= 0 {
            return true;
        }
        let (lo, span, s) = (
            i64::from(self.lo_q16),
            i64::from(self.span_q16),
            i64::from(score_q16),
        );
        if s <= lo || s >= lo + span {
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlpLayerI8 {
    pub(crate) in_dim: u16,
    pub(crate) out_dim: u16,
    pub(crate) act_mode: ActMode,
    pub(crate) req_shift: u8,
    pub(crate) req_mul: i32,
    pub(crate) w_i8: Vec<i8>,
    pub(crate) b_i32: Vec<i32>,
}
impl MlpLayerI8 {
    pub fn try_new(
        in_dim: u16,
        out_dim: u16,
        act_mode: ActMode,
        req_shift: u8,
        req_mul: i32,
        w_i8: Vec<i8>,
        b_i32: Vec<i32>,
    ) -> Result<Self, ValenceError> {
        let (ind, outd) = (usize::from(in_dim), usize::from(out_dim));
        if ind == 0 || ind > MAX_FEATURES || outd == 0 || outd > MAX_MLP_HIDDEN {
            return Err(ValenceError::InvalidDimension(
                "mlp layer dims out of bounds",
            ));
        }
        if req_shift > 31 {
            return Err(ValenceError::InvalidShift(req_shift));
        }
        if w_i8.len() != ind * outd || b_i32.len() != outd {
            return Err(ValenceError::InvalidDimension(
                "mlp layer buffer length mismatch",
            ));
        }
        Ok(Self {
            in_dim,
            out_dim,
            act_mode,
            req_shift,
            req_mul,
            w_i8,
            b_i32,
        })
    }
    pub const fn in_dim(&self) -> u16 {
        self.in_dim
    }
    pub const fn out_dim(&self) -> u16 {
        self.out_dim
    }
    pub const fn act_mode(&self) -> ActMode {
        self.act_mode
    }
    pub const fn req_shift(&self) -> u8 {
        self.req_shift
    }
    pub const fn req_mul(&self) -> i32 {
        self.req_mul
    }
    pub fn w_i8(&self) -> &[i8] {
        &self.w_i8
    }
    pub fn b_i32(&self) -> &[i32] {
        &self.b_i32
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlpI8 {
    pub(crate) in_dim: u16,
    pub(crate) mu_q10: Vec<i16>,
    pub(crate) inv_sd_q16: Vec<i32>,
    pub(crate) layers: Vec<MlpLayerI8>,
    pub(crate) out_w_i8: Vec<i8>,
    pub(crate) out_b_i32: i32,
    pub(crate) out_mul: i32,
    pub(crate) out_shift: u8,
}
impl MlpI8 {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        in_dim: u16,
        mu_q10: Vec<i16>,
        inv_sd_q16: Vec<i32>,
        layers: Vec<MlpLayerI8>,
        out_w_i8: Vec<i8>,
        out_b_i32: i32,
        out_mul: i32,
        out_shift: u8,
    ) -> Result<Self, ValenceError> {
        let n = usize::from(in_dim);
        if n == 0
            || n > MAX_FEATURES
            || mu_q10.len() != n
            || inv_sd_q16.len() != n
            || layers.is_empty()
            || layers.len() > MAX_MLP_LAYERS
        {
            return Err(ValenceError::InvalidDimension("mlp dims"));
        }
        if out_shift > 31 {
            return Err(ValenceError::InvalidShift(out_shift));
        }
        let mut prev = in_dim;
        for l in &layers {
            if l.in_dim != prev {
                return Err(ValenceError::InvalidDimension("mlp chain"));
            }
            prev = l.out_dim;
        }
        if out_w_i8.len() != usize::from(prev) {
            return Err(ValenceError::InvalidDimension("mlp out_w"));
        }
        Ok(Self {
            in_dim,
            mu_q10,
            inv_sd_q16,
            layers,
            out_w_i8,
            out_b_i32,
            out_mul,
            out_shift,
        })
    }
    pub const fn in_dim(&self) -> u16 {
        self.in_dim
    }
    pub fn mu_q10(&self) -> &[i16] {
        &self.mu_q10
    }
    pub fn inv_sd_q16(&self) -> &[i32] {
        &self.inv_sd_q16
    }
    pub fn layers(&self) -> &[MlpLayerI8] {
        &self.layers
    }
    pub fn out_w_i8(&self) -> &[i8] {
        &self.out_w_i8
    }
    pub const fn out_b_i32(&self) -> i32 {
        self.out_b_i32
    }
    pub const fn out_mul(&self) -> i32 {
        self.out_mul
    }
    pub const fn out_shift(&self) -> u8 {
        self.out_shift
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OdtTreeI8 {
    pub(crate) fcols: Vec<u16>,
    pub(crate) thr_q10: Vec<i16>,
    pub(crate) leaves_i8: Vec<i8>,
}
impl OdtTreeI8 {
    pub fn try_new(
        fcols: Vec<u16>,
        thr_q10: Vec<i16>,
        leaves_i8: Vec<i8>,
    ) -> Result<Self, ValenceError> {
        let d = fcols.len();
        if d == 0 || d > MAX_ODT_DEPTH || thr_q10.len() != d || leaves_i8.len() != (1usize << d) {
            return Err(ValenceError::InvalidDimension("odt tree"));
        }
        Ok(Self {
            fcols,
            thr_q10,
            leaves_i8,
        })
    }
    pub fn fcols(&self) -> &[u16] {
        &self.fcols
    }
    pub fn thr_q10(&self) -> &[i16] {
        &self.thr_q10
    }
    pub fn leaves_i8(&self) -> &[i8] {
        &self.leaves_i8
    }
}

#[derive(Clone, Debug, Default)]
pub struct OdtBounds {
    pub(crate) fcols: Box<[u16]>,
    pub(crate) thr: Box<[i16]>,
    pub(crate) blk8_fcols: Box<[u16]>,
    pub(crate) blk8_thr: Box<[i16]>,
    pub(crate) leaves: Box<[i8]>,
    pub(crate) suf_lo: Box<[i32]>,
    pub(crate) suf_hi: Box<[i32]>,
}
impl OdtBounds {
    #[cold]
    fn build(depth: usize, trees: &[OdtTreeI8]) -> Self {
        let (nt, nl) = (trees.len(), 1usize << depth);
        let mut order: Vec<(u64, u16)> = trees
            .iter()
            .enumerate()
            .map(|(t, tr)| {
                let (mut lo, mut hi) = (i8::MAX, i8::MIN);
                for &v in &tr.leaves_i8 {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                (
                    ((u64::from(u16::MAX) - (i32::from(hi) - i32::from(lo)) as u64) << 16)
                        | (t as u64),
                    t as u16,
                )
            })
            .collect();
        heapsort_by_u64(&mut order, |e| e.0);
        let (mut fcols, mut thr, mut leaves) = (
            Vec::with_capacity(nt * depth),
            Vec::with_capacity(nt * depth),
            Vec::with_capacity(nt * nl),
        );
        let (mut lo_a, mut hi_a) = (vec![0i32; nt], vec![0i32; nt]);
        for (i, &(_, ti)) in order.iter().enumerate() {
            let tr = &trees[usize::from(ti)];
            fcols.extend_from_slice(&tr.fcols);
            thr.extend_from_slice(&tr.thr_q10);
            leaves.extend_from_slice(&tr.leaves_i8);
            let (mut lo, mut hi) = (i8::MAX, i8::MIN);
            for &v in &tr.leaves_i8 {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo_a[i], hi_a[i]) = (i32::from(lo), i32::from(hi));
        }
        let (mut suf_lo, mut suf_hi) = (vec![0i32; nt + 1], vec![0i32; nt + 1]);
        for i in (0..nt).rev() {
            suf_lo[i] = suf_lo[i + 1].saturating_add(lo_a[i]);
            suf_hi[i] = suf_hi[i + 1].saturating_add(hi_a[i]);
        }
        let (mut blk8_fcols, mut blk8_thr) = (Vec::new(), Vec::new());
        if depth == 6 && nt >= 8 {
            let nb = nt / 8;
            blk8_fcols.reserve(nb * 48);
            blk8_thr.reserve(nb * 48);
            for b in 0..nb {
                for d in 0..6 {
                    for k in 0..8 {
                        let idx = (b * 8 + k) * 6 + d;
                        blk8_fcols.push(fcols[idx]);
                        blk8_thr.push(thr[idx]);
                    }
                }
            }
        }
        Self {
            fcols: fcols.into_boxed_slice(),
            thr: thr.into_boxed_slice(),
            blk8_fcols: blk8_fcols.into_boxed_slice(),
            blk8_thr: blk8_thr.into_boxed_slice(),
            leaves: leaves.into_boxed_slice(),
            suf_lo: suf_lo.into_boxed_slice(),
            suf_hi: suf_hi.into_boxed_slice(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct OdtForestI8 {
    pub(crate) depth: u8,
    pub(crate) base_q16: i32,
    pub(crate) scale_mul: i32,
    pub(crate) scale_shift: u8,
    pub(crate) trees: Vec<OdtTreeI8>,
    pub(crate) bounds: OdtBounds,
}
impl PartialEq for OdtForestI8 {
    fn eq(&self, o: &Self) -> bool {
        self.depth == o.depth
            && self.base_q16 == o.base_q16
            && self.scale_mul == o.scale_mul
            && self.scale_shift == o.scale_shift
            && self.trees == o.trees
    }
}
impl Eq for OdtForestI8 {}
impl OdtForestI8 {
    pub fn try_new(
        depth: u8,
        base_q16: i32,
        scale_mul: i32,
        scale_shift: u8,
        trees: Vec<OdtTreeI8>,
    ) -> Result<Self, ValenceError> {
        let d = usize::from(depth);
        if d == 0 || d > MAX_ODT_DEPTH || trees.is_empty() || trees.len() > MAX_ODT_TREES {
            return Err(ValenceError::InvalidDimension("odt"));
        }
        if scale_shift > 31 {
            return Err(ValenceError::InvalidShift(scale_shift));
        }
        if trees.iter().any(|t| t.fcols.len() != d) {
            return Err(ValenceError::InvalidDimension("odt tree depth"));
        }
        let bounds = OdtBounds::build(d, &trees);
        Ok(Self {
            depth,
            base_q16,
            scale_mul,
            scale_shift,
            trees,
            bounds,
        })
    }
    pub const fn depth(&self) -> u8 {
        self.depth
    }
    pub const fn base_q16(&self) -> i32 {
        self.base_q16
    }
    pub const fn scale_mul(&self) -> i32 {
        self.scale_mul
    }
    pub const fn scale_shift(&self) -> u8 {
        self.scale_shift
    }
    pub fn trees(&self) -> &[OdtTreeI8] {
        &self.trees
    }
    pub const fn bounds(&self) -> &OdtBounds {
        &self.bounds
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabI8 {
    pub(crate) scale_q16: i32,
    pub(crate) weights_i8: Vec<i8>,
}
impl VocabI8 {
    pub fn try_new(scale_q16: i32, weights_i8: Vec<i8>) -> Result<Self, ValenceError> {
        if weights_i8.is_empty()
            || weights_i8.len() > MAX_VOCAB_SLOTS
            || !weights_i8.len().is_power_of_two()
        {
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValenceModel {
    pub(crate) feature_set: FeatureSet,
    pub(crate) n_features: u16,
    pub(crate) fusion: FusionQ16,
    pub(crate) mlp: Option<MlpI8>,
    pub(crate) odt: Option<OdtForestI8>,
    pub(crate) vocab: Option<VocabI8>,
    pub(crate) calib: CalibLut256,
}
impl ValenceModel {
    pub fn try_new(
        n_features: u16,
        fusion: FusionQ16,
        mlp: Option<MlpI8>,
        odt: Option<OdtForestI8>,
        vocab: Option<VocabI8>,
        calib: CalibLut256,
    ) -> Result<Self, ValenceError> {
        Self::try_new_with_featureset(FeatureSet::V10, n_features, fusion, mlp, odt, vocab, calib)
    }
    pub fn try_new_with_featureset(
        feature_set: FeatureSet,
        n_features: u16,
        fusion: FusionQ16,
        mlp: Option<MlpI8>,
        odt: Option<OdtForestI8>,
        vocab: Option<VocabI8>,
        calib: CalibLut256,
    ) -> Result<Self, ValenceError> {
        if n_features == 0 || usize::from(n_features) > MAX_FEATURES {
            return Err(ValenceError::InvalidDimension("n_features"));
        }
        if let Some(m) = &mlp
            && m.in_dim != n_features
        {
            return Err(ValenceError::InvalidDimension("mlp in_dim != n_features"));
        }
        if let Some(o) = &odt {
            for tr in &o.trees {
                for &fcol in &tr.fcols {
                    if fcol >= n_features {
                        return Err(ValenceError::InvalidFeatureIndex { fcol, n_features });
                    }
                }
            }
        }
        Ok(Self {
            feature_set,
            n_features,
            fusion,
            mlp,
            odt,
            vocab,
            calib,
        })
    }
    pub const fn feature_set(&self) -> FeatureSet {
        self.feature_set
    }
    pub const fn n_features(&self) -> u16 {
        self.n_features
    }
    pub const fn fusion(&self) -> FusionQ16 {
        self.fusion
    }
    pub const fn mlp(&self) -> Option<&MlpI8> {
        self.mlp.as_ref()
    }
    pub const fn odt(&self) -> Option<&OdtForestI8> {
        self.odt.as_ref()
    }
    pub const fn vocab(&self) -> Option<&VocabI8> {
        self.vocab.as_ref()
    }
    pub const fn calib(&self) -> &CalibLut256 {
        &self.calib
    }
    pub const fn flags(&self) -> u32 {
        (if self.mlp.is_some() { FLAG_HAS_MLP } else { 0 })
            | (if self.odt.is_some() { FLAG_HAS_ODT } else { 0 })
            | (if self.vocab.is_some() {
                FLAG_HAS_VOCAB
            } else {
                0
            })
            | (if matches!(self.feature_set, FeatureSet::V11) {
                FLAG_FEATSET_V11
            } else {
                0
            })
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn rem(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], ValenceError> {
        if self.rem() < n {
            return Err(ValenceError::Truncated {
                need: n,
                remaining: self.rem(),
            });
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, ValenceError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, ValenceError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, ValenceError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, ValenceError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn vi8(&mut self, n: usize) -> Result<Vec<i8>, ValenceError> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }
    fn vi16(&mut self, n: usize) -> Result<Vec<i16>, ValenceError> {
        Ok(self
            .take(n * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect())
    }
    fn vu16(&mut self, n: usize) -> Result<Vec<u16>, ValenceError> {
        Ok(self
            .take(n * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect())
    }
    fn vi32(&mut self, n: usize) -> Result<Vec<i32>, ValenceError> {
        Ok(self
            .take(n * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect())
    }
}

#[cold]
#[allow(clippy::too_many_lines)]
pub fn decode_model(bytes: &[u8]) -> Result<ValenceModel, ValenceError> {
    let mut r = Reader { buf: bytes, pos: 0 };
    if r.take(8).map_err(|_| ValenceError::InvalidMagic)? != VALENCE1_MAGIC {
        return Err(ValenceError::InvalidMagic);
    }
    let ver = r.u32()?;
    if ver != VALENCE1_VERSION {
        return Err(ValenceError::UnsupportedVersion(ver));
    }
    let flags = r.u32()?;
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(ValenceError::UnknownFlags(flags));
    }
    let n_features = r.u16()?;
    if n_features == 0 || usize::from(n_features) > MAX_FEATURES {
        return Err(ValenceError::InvalidDimension("n_features"));
    }
    if r.u16()? != 0 {
        return Err(ValenceError::InvalidDimension("non-zero reserved"));
    }
    let fusion = FusionQ16 {
        bias_q16: r.i32()?,
        mlp_mu_q16: r.i32()?,
        mlp_w_q16: r.i32()?,
        odt_mu_q16: r.i32()?,
        odt_w_q16: r.i32()?,
        voc_mu_q16: r.i32()?,
        voc_w_q16: r.i32()?,
    };
    let (lo_q16, span_q16) = (r.i32()?, r.i32()?);
    let mut lut = [0u16; 256];
    for (slot, &c) in lut.iter_mut().zip(r.take(512)?.as_chunks::<2>().0) {
        *slot = u16::from_le_bytes(c);
    }
    let calib = CalibLut256::try_new(lo_q16, span_q16, lut)?;

    let mlp = if (flags & FLAG_HAS_MLP) != 0 {
        let (in_dim, nl, out_shift) = (r.u16()?, usize::from(r.u8()?), r.u8()?);
        if in_dim != n_features || nl == 0 || nl > MAX_MLP_LAYERS {
            return Err(ValenceError::InvalidDimension("mlp"));
        }
        if out_shift > 31 {
            return Err(ValenceError::InvalidShift(out_shift));
        }
        let (out_mul, out_b) = (r.i32()?, r.i32()?);
        let (mu, inv) = (r.vi16(usize::from(in_dim))?, r.vi32(usize::from(in_dim))?);
        let (mut layers, mut prev) = (Vec::with_capacity(nl), in_dim);
        for _ in 0..nl {
            let (li, lo) = (r.u16()?, r.u16()?);
            if li != prev || lo == 0 || usize::from(lo) > MAX_MLP_HIDDEN {
                return Err(ValenceError::InvalidDimension("mlp layer"));
            }
            let raw_act = r.u8()?;
            let act = ActMode::from_u8(raw_act).ok_or(ValenceError::InvalidActMode(raw_act))?;
            let sh = r.u8()?;
            if sh > 31 {
                return Err(ValenceError::InvalidShift(sh));
            }
            let mul = r.i32()?;
            let (w, b) = (
                r.vi8(usize::from(li) * usize::from(lo))?,
                r.vi32(usize::from(lo))?,
            );
            layers.push(MlpLayerI8::try_new(li, lo, act, sh, mul, w, b)?);
            prev = lo;
        }
        let ow = r.vi8(usize::from(prev))?;
        Some(MlpI8::try_new(
            in_dim, mu, inv, layers, ow, out_b, out_mul, out_shift,
        )?)
    } else {
        None
    };

    let odt = if (flags & FLAG_HAS_ODT) != 0 {
        let (nt, depth, sh) = (usize::from(r.u16()?), r.u8()?, r.u8()?);
        if nt == 0 || nt > MAX_ODT_TREES || depth == 0 || usize::from(depth) > MAX_ODT_DEPTH {
            return Err(ValenceError::InvalidDimension("odt"));
        }
        if sh > 31 {
            return Err(ValenceError::InvalidShift(sh));
        }
        let (base, mul) = (r.i32()?, r.i32()?);
        let (d, nl) = (usize::from(depth), 1usize << depth);
        let mut trees = Vec::with_capacity(nt);
        for _ in 0..nt {
            let fc = r.vu16(d)?;
            for &c in &fc {
                if c >= n_features {
                    return Err(ValenceError::InvalidFeatureIndex {
                        fcol: c,
                        n_features,
                    });
                }
            }
            let (th, lv) = (r.vi16(d)?, r.vi8(nl)?);
            trees.push(OdtTreeI8::try_new(fc, th, lv)?);
        }
        Some(OdtForestI8::try_new(depth, base, mul, sh, trees)?)
    } else {
        None
    };

    let vocab = if (flags & FLAG_HAS_VOCAB) != 0 {
        let len = r.u32()? as usize;
        let sc = r.i32()?;
        if len == 0 || len > MAX_VOCAB_SLOTS || !len.is_power_of_two() {
            return Err(ValenceError::InvalidDimension("vocab"));
        }
        Some(VocabI8::try_new(sc, r.vi8(len)?)?)
    } else {
        None
    };

    if r.rem() != 0 {
        return Err(ValenceError::TrailingBytes(r.rem()));
    }
    let fs = if (flags & FLAG_FEATSET_V11) != 0 {
        FeatureSet::V11
    } else {
        FeatureSet::V10
    };
    ValenceModel::try_new_with_featureset(fs, n_features, fusion, mlp, odt, vocab, calib)
}

#[cold]
pub fn encode_model(m: &ValenceModel) -> Vec<u8> {
    let mut b = Vec::with_capacity(1024);
    b.extend_from_slice(&VALENCE1_MAGIC);
    b.extend_from_slice(&VALENCE1_VERSION.to_le_bytes());
    b.extend_from_slice(&m.flags().to_le_bytes());
    b.extend_from_slice(&m.n_features.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    let f = m.fusion;
    for v in [
        f.bias_q16,
        f.mlp_mu_q16,
        f.mlp_w_q16,
        f.odt_mu_q16,
        f.odt_w_q16,
        f.voc_mu_q16,
        f.voc_w_q16,
        m.calib.lo_q16,
        m.calib.span_q16,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for u in m.calib.lut_u16 {
        b.extend_from_slice(&u.to_le_bytes());
    }
    if let Some(mlp) = &m.mlp {
        b.extend_from_slice(&mlp.in_dim.to_le_bytes());
        b.extend_from_slice(&[mlp.layers.len() as u8, mlp.out_shift]);
        b.extend_from_slice(&mlp.out_mul.to_le_bytes());
        b.extend_from_slice(&mlp.out_b_i32.to_le_bytes());
        for &v in &mlp.mu_q10 {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &mlp.inv_sd_q16 {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for l in &mlp.layers {
            b.extend_from_slice(&l.in_dim.to_le_bytes());
            b.extend_from_slice(&l.out_dim.to_le_bytes());
            b.extend_from_slice(&[l.act_mode as u8, l.req_shift]);
            b.extend_from_slice(&l.req_mul.to_le_bytes());
            b.extend(l.w_i8.iter().map(|&x| x as u8));
            for &x in &l.b_i32 {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
        b.extend(mlp.out_w_i8.iter().map(|&x| x as u8));
    }
    if let Some(odt) = &m.odt {
        b.extend_from_slice(&(odt.trees.len() as u16).to_le_bytes());
        b.extend_from_slice(&[odt.depth, odt.scale_shift]);
        b.extend_from_slice(&odt.base_q16.to_le_bytes());
        b.extend_from_slice(&odt.scale_mul.to_le_bytes());
        for tr in &odt.trees {
            for &c in &tr.fcols {
                b.extend_from_slice(&c.to_le_bytes());
            }
            for &t in &tr.thr_q10 {
                b.extend_from_slice(&t.to_le_bytes());
            }
            b.extend(tr.leaves_i8.iter().map(|&x| x as u8));
        }
    }
    if let Some(v) = &m.vocab {
        b.extend_from_slice(&(v.weights_i8.len() as u32).to_le_bytes());
        b.extend_from_slice(&v.scale_q16.to_le_bytes());
        b.extend(v.weights_i8.iter().map(|&x| x as u8));
    }
    b
}
