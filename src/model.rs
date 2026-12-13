//! Validated pure-integer (`i8/i16/i32`) core model structures for VALENCE v1.0.
//!
//! All structural invariants are enforced at construction time via `try_new`, making malformed
//! models unrepresentable across the public API.

use crate::codec::ValenceError;
use crate::inference::{CalibLut256, FusionQ16, VocabI8};
use crate::lang::FeatureSet;

/// Hard structural bounds for fail-closed `VALENCE1` model validation.
pub const MAX_FEATURES: usize = 1024;
pub const MAX_MLP_LAYERS: usize = 4;
pub const MAX_MLP_HIDDEN: usize = 512;
pub const MAX_ODT_TREES: usize = 8192;
pub const MAX_ODT_DEPTH: usize = 8;
pub const MAX_VOCAB_SLOTS: usize = 1_048_576;

pub(crate) const FLAG_HAS_MLP: u32 = 1 << 0;
pub(crate) const FLAG_HAS_ODT: u32 = 1 << 1;
pub(crate) const FLAG_HAS_VOCAB: u32 = 1 << 2;
/// `VALENCE1` header flag binding model weights to [`FeatureSet::V11`] polyglot extraction.
pub const FLAG_FEATSET_V11: u32 = 1 << 3;

/// Activation function supported by quantized integer MLP layers.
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

/// Validated quantized hidden layer (`i8` weights, `i32` bias, requantization to `[0, 255]`).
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
        if in_dim == 0
            || usize::from(in_dim) > MAX_FEATURES
            || out_dim == 0
            || usize::from(out_dim) > MAX_MLP_HIDDEN
        {
            return Err(ValenceError::InvalidDimension(
                "mlp layer dims out of bounds",
            ));
        }
        if req_shift > 31 {
            return Err(ValenceError::InvalidShift(req_shift));
        }
        let need_w = usize::from(in_dim).saturating_mul(usize::from(out_dim));
        if w_i8.len() != need_w || b_i32.len() != usize::from(out_dim) {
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

/// Validated pure-integer quantized MLP with standardization table and linear readout.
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
        let d = usize::from(in_dim);
        if d == 0 || d > MAX_FEATURES || mu_q10.len() != d || inv_sd_q16.len() != d {
            return Err(ValenceError::InvalidDimension("mlp input dims mismatch"));
        }
        if layers.is_empty() || layers.len() > MAX_MLP_LAYERS {
            return Err(ValenceError::InvalidDimension("mlp n_layers out of bounds"));
        }
        if out_shift > 31 {
            return Err(ValenceError::InvalidShift(out_shift));
        }
        let mut prev = in_dim;
        for ly in &layers {
            if ly.in_dim != prev {
                return Err(ValenceError::InvalidDimension("mlp layer chain mismatch"));
            }
            prev = ly.out_dim;
        }
        if out_w_i8.len() != usize::from(prev) {
            return Err(ValenceError::InvalidDimension(
                "mlp out_w_i8 length mismatch",
            ));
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

/// Validated single branchless symmetric Oblivious Decision Table (up to depth 8).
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
        let depth = fcols.len();
        if depth == 0 || depth > MAX_ODT_DEPTH {
            return Err(ValenceError::InvalidDimension(
                "odt tree depth out of bounds",
            ));
        }
        if thr_q10.len() != depth || leaves_i8.len() != (1usize << depth) {
            return Err(ValenceError::InvalidDimension(
                "odt tree buffer length mismatch",
            ));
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

/// Validated ensemble of branchless depth-`D` oblivious decision tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OdtForestI8 {
    pub(crate) depth: u8,
    pub(crate) base_q16: i32,
    pub(crate) scale_mul: i32,
    pub(crate) scale_shift: u8,
    pub(crate) trees: Vec<OdtTreeI8>,
}

impl OdtForestI8 {
    pub fn try_new(
        depth: u8,
        base_q16: i32,
        scale_mul: i32,
        scale_shift: u8,
        trees: Vec<OdtTreeI8>,
    ) -> Result<Self, ValenceError> {
        if trees.is_empty() || trees.len() > MAX_ODT_TREES {
            return Err(ValenceError::InvalidDimension("odt n_trees out of bounds"));
        }
        let d = usize::from(depth);
        if d == 0 || d > MAX_ODT_DEPTH {
            return Err(ValenceError::InvalidDimension("odt depth out of bounds"));
        }
        if scale_shift > 31 {
            return Err(ValenceError::InvalidShift(scale_shift));
        }
        for t in &trees {
            if t.fcols.len() != d || t.thr_q10.len() != d || t.leaves_i8.len() != (1usize << d) {
                return Err(ValenceError::InvalidDimension("odt tree depth mismatch"));
            }
        }
        Ok(Self {
            depth,
            base_q16,
            scale_mul,
            scale_shift,
            trees,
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
}

/// Validated deployable `VALENCE1` pure-integer model across all tiers (`Tiny`..`Medium`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValenceModel {
    pub(crate) flags: u32,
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

    #[allow(clippy::too_many_arguments)]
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
            return Err(ValenceError::InvalidDimension("n_features out of bounds"));
        }
        if let Some(m) = &mlp
            && m.in_dim != n_features
        {
            return Err(ValenceError::InvalidDimension("mlp in_dim != n_features"));
        }
        if let Some(o) = &odt {
            for t in &o.trees {
                for &fcol in &t.fcols {
                    if fcol >= n_features {
                        return Err(ValenceError::InvalidFeatureIndex { fcol, n_features });
                    }
                }
            }
        }
        let mut flags = 0u32;
        if mlp.is_some() {
            flags |= FLAG_HAS_MLP;
        }
        if odt.is_some() {
            flags |= FLAG_HAS_ODT;
        }
        if vocab.is_some() {
            flags |= FLAG_HAS_VOCAB;
        }
        if feature_set == FeatureSet::V11 {
            flags |= FLAG_FEATSET_V11;
        }
        Ok(Self {
            flags,
            feature_set,
            n_features,
            fusion,
            mlp,
            odt,
            vocab,
            calib,
        })
    }

    pub const fn flags(&self) -> u32 {
        self.flags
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
    pub fn mlp(&self) -> Option<&MlpI8> {
        self.mlp.as_ref()
    }
    pub fn odt(&self) -> Option<&OdtForestI8> {
        self.odt.as_ref()
    }
    pub fn vocab(&self) -> Option<&VocabI8> {
        self.vocab.as_ref()
    }
    pub const fn calib(&self) -> &CalibLut256 {
        &self.calib
    }
}
