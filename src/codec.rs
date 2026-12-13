//! Fail-closed little-endian binary codec for the `VALENCE1` model format.
//!
//! Validates header magic, format version, dimension caps, feature-column bounds,
//! power-of-two vocab sizes, and exact payload length (zero trailing bytes, zero panics).

use std::fmt;

use crate::inference::{CalibLut256, FusionQ16, VocabI8};
use crate::lang::FeatureSet;
use crate::model::{
    ActMode, FLAG_FEATSET_V11, FLAG_HAS_MLP, FLAG_HAS_ODT, FLAG_HAS_VOCAB, MAX_FEATURES,
    MAX_MLP_HIDDEN, MAX_MLP_LAYERS, MAX_ODT_DEPTH, MAX_ODT_TREES, MAX_VOCAB_SLOTS, MlpI8,
    MlpLayerI8, OdtForestI8, OdtTreeI8, ValenceModel,
};

/// 8-byte binary header magic for VALENCE v1.0 models.
pub const VALENCE1_MAGIC: [u8; 8] = *b"VALENCE1";

/// Binary format version for VALENCE v1.0.
pub const VALENCE1_VERSION: u32 = 1;

const KNOWN_FLAGS_MASK: u32 = FLAG_HAS_MLP | FLAG_HAS_ODT | FLAG_HAS_VOCAB | FLAG_FEATSET_V11;

/// Errors returned while decoding or validating a `VALENCE1` payload.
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

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], ValenceError> {
        if self.remaining() < n {
            return Err(ValenceError::Truncated {
                need: n,
                remaining: self.remaining(),
            });
        }
        let sl = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(sl)
    }

    fn u8(&mut self) -> Result<u8, ValenceError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, ValenceError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, ValenceError> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, ValenceError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, ValenceError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn write_mlp(out: &mut Vec<u8>, mlp: &MlpI8) {
    out.extend_from_slice(&mlp.in_dim.to_le_bytes());
    out.push(mlp.layers.len() as u8);
    out.push(mlp.out_shift);
    out.extend_from_slice(&mlp.out_mul.to_le_bytes());
    out.extend_from_slice(&mlp.out_b_i32.to_le_bytes());
    for &m in &mlp.mu_q10 {
        out.extend_from_slice(&m.to_le_bytes());
    }
    for &s in &mlp.inv_sd_q16 {
        out.extend_from_slice(&s.to_le_bytes());
    }
    for layer in &mlp.layers {
        out.extend_from_slice(&layer.in_dim.to_le_bytes());
        out.extend_from_slice(&layer.out_dim.to_le_bytes());
        out.push(layer.act_mode as u8);
        out.push(layer.req_shift);
        out.extend_from_slice(&layer.req_mul.to_le_bytes());
        for &w in &layer.w_i8 {
            out.push(w as u8);
        }
        for &b in &layer.b_i32 {
            out.extend_from_slice(&b.to_le_bytes());
        }
    }
    for &w in &mlp.out_w_i8 {
        out.push(w as u8);
    }
}

fn read_mlp(r: &mut Reader<'_>, n_features: u16) -> Result<MlpI8, ValenceError> {
    let in_dim = r.u16()?;
    if in_dim != n_features || usize::from(in_dim) > MAX_FEATURES {
        return Err(ValenceError::InvalidDimension("mlp in_dim != n_features"));
    }
    let n_layers = usize::from(r.u8()?);
    if n_layers == 0 || n_layers > MAX_MLP_LAYERS {
        return Err(ValenceError::InvalidDimension("mlp n_layers out of bounds"));
    }
    let out_shift = r.u8()?;
    if out_shift > 31 {
        return Err(ValenceError::InvalidShift(out_shift));
    }
    let out_mul = r.i32()?;
    let out_b_i32 = r.i32()?;
    let mut mu_q10 = Vec::with_capacity(usize::from(in_dim));
    for _ in 0..in_dim {
        mu_q10.push(r.i16()?);
    }
    let mut inv_sd_q16 = Vec::with_capacity(usize::from(in_dim));
    for _ in 0..in_dim {
        inv_sd_q16.push(r.i32()?);
    }
    let mut layers = Vec::with_capacity(n_layers);
    let mut prev_dim = in_dim;
    for _ in 0..n_layers {
        let l_in = r.u16()?;
        let l_out = r.u16()?;
        if l_in != prev_dim || l_out == 0 || usize::from(l_out) > MAX_MLP_HIDDEN {
            return Err(ValenceError::InvalidDimension("mlp layer dims mismatch"));
        }
        let act_raw = r.u8()?;
        let act_mode = ActMode::from_u8(act_raw).ok_or(ValenceError::InvalidActMode(act_raw))?;
        let req_shift = r.u8()?;
        if req_shift > 31 {
            return Err(ValenceError::InvalidShift(req_shift));
        }
        let req_mul = r.i32()?;
        let w_cnt = usize::from(l_in) * usize::from(l_out);
        let w_bytes = r.take(w_cnt)?;
        let w_i8: Vec<i8> = w_bytes.iter().map(|&b| b as i8).collect();
        let mut b_i32 = Vec::with_capacity(usize::from(l_out));
        for _ in 0..l_out {
            b_i32.push(r.i32()?);
        }
        layers.push(MlpLayerI8::try_new(
            l_in, l_out, act_mode, req_shift, req_mul, w_i8, b_i32,
        )?);
        prev_dim = l_out;
    }
    let ow_bytes = r.take(usize::from(prev_dim))?;
    let out_w_i8: Vec<i8> = ow_bytes.iter().map(|&b| b as i8).collect();
    MlpI8::try_new(
        in_dim, mu_q10, inv_sd_q16, layers, out_w_i8, out_b_i32, out_mul, out_shift,
    )
}

fn write_odt(out: &mut Vec<u8>, odt: &OdtForestI8) {
    out.extend_from_slice(&(odt.trees.len() as u16).to_le_bytes());
    out.push(odt.depth);
    out.push(odt.scale_shift);
    out.extend_from_slice(&odt.base_q16.to_le_bytes());
    out.extend_from_slice(&odt.scale_mul.to_le_bytes());
    for t in &odt.trees {
        for &fc in &t.fcols {
            out.extend_from_slice(&fc.to_le_bytes());
        }
        for &th in &t.thr_q10 {
            out.extend_from_slice(&th.to_le_bytes());
        }
        for &lv in &t.leaves_i8 {
            out.push(lv as u8);
        }
    }
}

fn read_odt(r: &mut Reader<'_>, n_features: u16) -> Result<OdtForestI8, ValenceError> {
    let n_trees = usize::from(r.u16()?);
    let depth = r.u8()?;
    let scale_shift = r.u8()?;
    if n_trees == 0 || n_trees > MAX_ODT_TREES {
        return Err(ValenceError::InvalidDimension("odt n_trees out of bounds"));
    }
    if depth == 0 || usize::from(depth) > MAX_ODT_DEPTH {
        return Err(ValenceError::InvalidDimension("odt depth out of bounds"));
    }
    if scale_shift > 31 {
        return Err(ValenceError::InvalidShift(scale_shift));
    }
    let base_q16 = r.i32()?;
    let scale_mul = r.i32()?;
    let n_leaves = 1usize << depth;
    let d_us = usize::from(depth);
    let mut trees = Vec::with_capacity(n_trees);
    for _ in 0..n_trees {
        let mut fcols = Vec::with_capacity(d_us);
        for _ in 0..d_us {
            let fc = r.u16()?;
            if fc >= n_features {
                return Err(ValenceError::InvalidFeatureIndex {
                    fcol: fc,
                    n_features,
                });
            }
            fcols.push(fc);
        }
        let mut thr_q10 = Vec::with_capacity(d_us);
        for _ in 0..d_us {
            thr_q10.push(r.i16()?);
        }
        let lv_bytes = r.take(n_leaves)?;
        let leaves_i8: Vec<i8> = lv_bytes.iter().map(|&b| b as i8).collect();
        trees.push(OdtTreeI8::try_new(fcols, thr_q10, leaves_i8)?);
    }
    OdtForestI8::try_new(depth, base_q16, scale_mul, scale_shift, trees)
}

/// Serializes a [`ValenceModel`] to the little-endian `VALENCE1` binary format.
pub fn encode_model(model: &ValenceModel) -> Vec<u8> {
    let mut flags: u32 = 0;
    if model.mlp.is_some() {
        flags |= FLAG_HAS_MLP;
    }
    if model.odt.is_some() {
        flags |= FLAG_HAS_ODT;
    }
    if model.vocab.is_some() {
        flags |= FLAG_HAS_VOCAB;
    }
    if model.feature_set == FeatureSet::V11 {
        flags |= FLAG_FEATSET_V11;
    }
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(&VALENCE1_MAGIC);
    out.extend_from_slice(&VALENCE1_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&model.n_features.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    let f = &model.fusion;
    for v in [
        f.bias_q16,
        f.mlp_mu_q16,
        f.mlp_w_q16,
        f.odt_mu_q16,
        f.odt_w_q16,
        f.voc_mu_q16,
        f.voc_w_q16,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&model.calib.lo_q16.to_le_bytes());
    out.extend_from_slice(&model.calib.span_q16.to_le_bytes());
    for &u in &model.calib.lut_u16 {
        out.extend_from_slice(&u.to_le_bytes());
    }
    if let Some(mlp) = &model.mlp {
        write_mlp(&mut out, mlp);
    }
    if let Some(odt) = &model.odt {
        write_odt(&mut out, odt);
    }
    if let Some(voc) = &model.vocab {
        out.extend_from_slice(&(voc.weights_i8.len() as u32).to_le_bytes());
        out.extend_from_slice(&voc.scale_q16.to_le_bytes());
        for &w in &voc.weights_i8 {
            out.push(w as u8);
        }
    }
    out
}

/// Decodes and strictly validates a `VALENCE1` binary model payload.
pub fn decode_model(bytes: &[u8]) -> Result<ValenceModel, ValenceError> {
    let mut r = Reader::new(bytes);
    let magic = r.take(8).map_err(|_| ValenceError::InvalidMagic)?;
    if magic != VALENCE1_MAGIC {
        return Err(ValenceError::InvalidMagic);
    }
    let version = r.u32()?;
    if version != VALENCE1_VERSION {
        return Err(ValenceError::UnsupportedVersion(version));
    }
    let flags = r.u32()?;
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(ValenceError::UnknownFlags(flags));
    }
    let n_features = r.u16()?;
    if n_features == 0 || usize::from(n_features) > MAX_FEATURES {
        return Err(ValenceError::InvalidDimension("n_features out of bounds"));
    }
    let reserved = r.u16()?;
    if reserved != 0 {
        return Err(ValenceError::InvalidDimension(
            "non-zero reserved header bytes",
        ));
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
    let lo_q16 = r.i32()?;
    let span_q16 = r.i32()?;
    if span_q16 <= 0 {
        return Err(ValenceError::InvalidSpan(span_q16));
    }
    let mut lut_u16 = [0u16; 256];
    for slot in &mut lut_u16 {
        *slot = r.u16()?;
    }
    let calib = CalibLut256::try_new(lo_q16, span_q16, lut_u16)?;
    let mlp = if (flags & FLAG_HAS_MLP) != 0 {
        Some(read_mlp(&mut r, n_features)?)
    } else {
        None
    };
    let odt = if (flags & FLAG_HAS_ODT) != 0 {
        Some(read_odt(&mut r, n_features)?)
    } else {
        None
    };
    let vocab = if (flags & FLAG_HAS_VOCAB) != 0 {
        let len = r.u32()? as usize;
        if len == 0 || len > MAX_VOCAB_SLOTS || !len.is_power_of_two() {
            return Err(ValenceError::InvalidDimension(
                "vocab len must be power of 2",
            ));
        }
        let scale_q16 = r.i32()?;
        let w_bytes = r.take(len)?;
        let weights_i8: Vec<i8> = w_bytes.iter().map(|&b| b as i8).collect();
        Some(VocabI8::try_new(scale_q16, weights_i8)?)
    } else {
        None
    };
    if r.remaining() != 0 {
        return Err(ValenceError::TrailingBytes(r.remaining()));
    }
    let feature_set = if (flags & FLAG_FEATSET_V11) != 0 {
        FeatureSet::V11
    } else {
        FeatureSet::V10
    };
    ValenceModel::try_new_with_featureset(feature_set, n_features, fusion, mlp, odt, vocab, calib)
}
