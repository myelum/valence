//! Pure-integer (`Q10 i16`) information-theory and Atom256 aggregation math for VALENCE v1.0.
//!
//! Computes natural-log Shannon entropy (`H1`), Renyi-2 collision entropy (`H2`),
//! Jensen-Shannon divergence (`JSD`), total variation (`L1`), LZ-4gram novelty, and
//! bounded map/set utilities with zero floating-point operations.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::atoms::{AtomPolarity, split_camel_lower};
use crate::math::{
    FNV_OFFSET_BASIS, fnv64_byte, fnv64_finish, fnv64_step, log1p_count_q10, log1p_count_q12,
    log2_count_q12, shannon_entropy_q12,
};

/// Number of Pillar A orphaned def-use & call-arity bond features (`novel_q10[0..16]`).
pub const VALENCE_BONDS_DIM: usize = 16;

/// Number of Pillar C Atom256 entropy/JSD/LZ-4gram/line-entropy features (`novel_q10[16..32]`).
pub const VALENCE_ATOMC_DIM: usize = 16;

/// Total VALENCE v1.0 novel zero-vocab features extracted per commit (`16 + 16 = 32`).
pub const VALENCE_NOVEL_DIM: usize = VALENCE_BONDS_DIM + VALENCE_ATOMC_DIM;

/// Maximum distinct entries retained in per-commit sets/maps (DoS cap).
pub const MAX_DISTINCT_KEYS: usize = 16_384;

/// Bitmask flags describing extraction limits hit during `extract_valence_diff`.
pub const TRUNC_DIFF_BYTES: u8 = 1 << 0;
pub const TRUNC_TOTAL_LINES: u8 = 1 << 1;
pub const TRUNC_CHANGED_LINES: u8 = 1 << 2;
pub const TRUNC_LINE_BYTES: u8 = 1 << 3;
pub const TRUNC_DISTINCT_KEYS: u8 = 1 << 4;
pub const TRUNC_PROD_FILES: u8 = 1 << 5;
pub const TRUNC_ATOM_SEQ: u8 = 1 << 6;

/// `round(ln(2) * 65536)` for pure-integer bits-to-nats conversion.
pub const LN2_Q16: i64 = 45_426;

#[inline]
pub fn clamp_i16(v: i64) -> i16 {
    v.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

#[derive(Default)]
pub(crate) struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

pub(crate) type U64HashSet = HashSet<u64, BuildHasherDefault<IdentityU64Hasher>>;
pub(crate) type U64HashMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityU64Hasher>>;

#[inline]
pub(crate) fn cap_insert<T: Ord>(set: &mut BTreeSet<T>, val: T, trunc: &mut u8) {
    if set.contains(&val) {
        return;
    }
    if set.len() < MAX_DISTINCT_KEYS {
        set.insert(val);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

#[inline]
pub(crate) fn cap_insert_u64(set: &mut U64HashSet, val: u64, trunc: &mut u8) {
    if set.contains(&val) {
        return;
    }
    if set.len() < MAX_DISTINCT_KEYS {
        set.insert(val);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

#[inline]
pub(crate) fn cap_bump<K: Ord>(map: &mut BTreeMap<K, u32>, key: K, trunc: &mut u8) {
    if let Some(v) = map.get_mut(&key) {
        *v = v.saturating_add(1);
    } else if map.len() < MAX_DISTINCT_KEYS {
        map.insert(key, 1);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

#[inline]
pub(crate) fn cap_bump_u64(map: &mut U64HashMap<u32>, key: u64, trunc: &mut u8) {
    if let Some(v) = map.get_mut(&key) {
        *v = v.saturating_add(1);
    } else if map.len() < MAX_DISTINCT_KEYS {
        map.insert(key, 1);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

#[inline]
pub(crate) fn count_if<T>(it: impl Iterator<Item = T>, f: impl FnMut(&T) -> bool) -> u64 {
    it.filter(f).count() as u64
}

#[inline]
pub(crate) fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub(crate) fn parse_hunk_counts(line: &str) -> (u32, u32) {
    let parse_span = |tok: &str, pfx: char| -> Option<u32> {
        let rest = tok.strip_prefix(pfx)?;
        match rest.split_once(',') {
            Some((_, cnt)) => cnt.parse::<u32>().ok(),
            None => Some(1),
        }
    };
    let mut parts = line.split_whitespace();
    let _ = parts.next(); // "@@"
    match (
        parts.next().and_then(|t| parse_span(t, '-')),
        parts.next().and_then(|t| parse_span(t, '+')),
    ) {
        (Some(o), Some(n)) => (o, n),
        _ => (u32::MAX, u32::MAX),
    }
}

#[inline]
pub(crate) fn fnv64_pair_lower(prefix: &[u8], token: &[u8]) -> u64 {
    let mut h = fnv64_byte(fnv64_step(FNV_OFFSET_BASIS, prefix), b':');
    for &b in token {
        h = fnv64_byte(h, b.to_ascii_lowercase());
    }
    fnv64_finish(h)
}

#[inline]
pub(crate) fn line_indent_depth(s: &str) -> u8 {
    let mut sp = 0u32;
    for b in s.bytes() {
        match b {
            b' ' => sp = sp.saturating_add(1),
            b'\t' => sp = sp.saturating_add(4),
            _ => break,
        }
    }
    (sp / 4).min(12) as u8
}

pub(crate) fn bump_subwords(
    map: &mut BTreeMap<u64, u32>,
    prefix: &[u8],
    parts: &[String],
    trunc: &mut u8,
) {
    for p in parts.iter().filter(|p| p.len() >= 2) {
        let k = fnv64_pair_lower(prefix, p.as_bytes());
        if let Some(v) = map.get_mut(&k) {
            *v = v.saturating_add(1);
        } else if map.len() < MAX_DISTINCT_KEYS {
            map.insert(k, 1);
        } else {
            *trunc |= TRUNC_DISTINCT_KEYS;
        }
    }
}

pub(crate) fn bump_path_subwords(
    path: &str,
    tmp_parts: &mut Vec<String>,
    path_sw: &mut BTreeMap<u64, u32>,
    trunc: &mut u8,
) {
    let mut parts_iter = path.split('/').peekable();
    while let Some(seg) = parts_iter.next() {
        let trimmed = if parts_iter.peek().is_none() {
            seg.rsplit_once('.').map_or(seg, |(stem, _)| stem)
        } else {
            seg
        };
        split_camel_lower(trimmed, tmp_parts);
        bump_subwords(path_sw, b"pw", tmp_parts, trunc);
    }
}

pub(crate) fn step_hunk_polarity(
    prefix: u8,
    old_rem: &mut u32,
    new_rem: &mut u32,
) -> Option<AtomPolarity> {
    match prefix {
        b'+' if *new_rem > 0 => {
            *new_rem -= 1;
            Some(AtomPolarity::Added)
        }
        b'-' if *old_rem > 0 => {
            *old_rem -= 1;
            Some(AtomPolarity::Deleted)
        }
        b' ' if *old_rem > 0 && *new_rem > 0 => {
            *old_rem -= 1;
            *new_rem -= 1;
            Some(AtomPolarity::Context)
        }
        _ => None,
    }
}

#[inline]
pub(crate) fn update_brace_depth(text: &str, cur_ctrl: &mut u8) {
    for b in text.bytes() {
        if b == b'{' {
            *cur_ctrl = (*cur_ctrl + 1).min(15);
        } else if b == b'}' {
            *cur_ctrl = cur_ctrl.saturating_sub(1);
        }
    }
}

#[inline]
pub(crate) fn is_comment_or_import_atom(t: &str) -> Option<u8> {
    if t.starts_with("//") || t.starts_with("/*") || t.starts_with('*') || t.starts_with("*/") {
        Some(110)
    } else if t.starts_with("import ") || t.starts_with("package ") {
        Some(111)
    } else {
        None
    }
}

pub(crate) fn finalize_subwords(map: BTreeMap<u64, u32>) -> Vec<(u64, u16)> {
    map.into_iter()
        .map(|(h, c)| (h, c.min(u32::from(u16::MAX)) as u16))
        .collect()
}

/// Pure-integer natural logarithm `round(4096 * ln(n))` (`0` for `n <= 1`).
#[inline]
pub fn ln_u64_q12(n: u64) -> i32 {
    if n <= 1 {
        return 0;
    }
    ((i64::from(log2_count_q12(n)) * LN2_Q16 + 32_768) >> 16) as i32
}

/// Pure-integer `round(1024 * ln(1 + n))` clamped to `i16`.
#[inline]
pub fn slog1p_u64_q10(n: u64) -> i16 {
    clamp_i16(i64::from(log1p_count_q10(n)))
}

/// Pure-integer signed `sign(n) * round(1024 * ln(1 + |n|))` clamped to `i16`.
#[inline]
pub fn slog1p_i64_q10(n: i64) -> i16 {
    let mag = slog1p_u64_q10(n.unsigned_abs());
    if n < 0 { mag.saturating_neg() } else { mag }
}

/// Pure-integer fixed-point ratio `floor((num << 10) / den)` clamped to `i16`.
#[inline]
pub fn ratio_q10(num: u64, den: u64) -> i16 {
    if den == 0 {
        return 0;
    }
    let val = (u128::from(num) << 10) / u128::from(den);
    val.min(i16::MAX as u128) as i16
}

/// Computes natural-log Shannon `H1` (`Q10`), Renyi-2 `H2` (`Q10`), and support count
/// over a 256-bin universal atom histogram in pure integer arithmetic.
pub fn entropy_h1_h2_q10(hist: &[u32; 256], tot: u32) -> (i16, i16, u32) {
    if tot == 0 {
        return (0, 0, 0);
    }
    let h1_bits_q12 = i64::from(shannon_entropy_q12(hist));
    let h1_q10 = clamp_i16((h1_bits_q12 * LN2_Q16 + (1 << 17)) >> 18);
    let mut uniq: u32 = 0;
    let mut sum_c2: u64 = 0;
    for &c in hist {
        if c > 0 {
            uniq += 1;
            sum_c2 = sum_c2.saturating_add(u64::from(c) * u64::from(c));
        }
    }
    let two_ln_tot = 2 * i64::from(ln_u64_q12(u64::from(tot)));
    let ln_c2 = i64::from(ln_u64_q12(sum_c2.max(1)));
    let h2_q12 = (two_ln_tot - ln_c2).max(0);
    let h2_q10 = clamp_i16((h2_q12 + 2) >> 2);
    (h1_q10, h2_q10, uniq)
}

/// Computes natural-log Jensen-Shannon divergence (`Q10`) and total variation `L1` (`Q10`)
/// between two 256-bin atom histograms in pure integer arithmetic.
pub fn jsd_l1_q10(a: &[u32; 256], ta: u32, b: &[u32; 256], tb: u32) -> (i16, i16) {
    if ta == 0 || tb == 0 {
        return (0, 0);
    }
    let ta64 = u64::from(ta);
    let tb64 = u64::from(tb);
    let mut js_acc: i128 = 0;
    let mut l1_acc: u64 = 0;
    for k in 0..256 {
        if a[k] == 0 && b[k] == 0 {
            continue;
        }
        let pa = (u64::from(a[k]) << 20) / ta64;
        let pb = (u64::from(b[k]) << 20) / tb64;
        l1_acc = l1_acc.saturating_add(pa.abs_diff(pb));
        let sum = pa + pb;
        if sum == 0 {
            continue;
        }
        let ln_sum = i128::from(ln_u64_q12(sum));
        if pa > 0 {
            js_acc += i128::from(pa) * (i128::from(ln_u64_q12(pa << 1)) - ln_sum);
        }
        if pb > 0 {
            js_acc += i128::from(pb) * (i128::from(ln_u64_q12(pb << 1)) - ln_sum);
        }
    }
    let jsd_q10 = clamp_i16(((js_acc.max(0) + (1 << 22)) >> 23) as i64);
    let l1_q10 = clamp_i16(((l1_acc + (1 << 10)) >> 11) as i64);
    (jsd_q10, l1_q10)
}

#[derive(Default)]
pub(crate) struct Gram4Ring {
    pub set: BTreeSet<u32>,
    pub tot: u32,
    state: u32,
    len: u32,
}

impl Gram4Ring {
    #[inline]
    fn push(&mut self, aid: u8, trunc: &mut u8) {
        self.state = (self.state << 8) | u32::from(aid);
        self.len = self.len.saturating_add(1);
        if self.len >= 4 {
            cap_insert(&mut self.set, self.state, trunc);
            self.tot = self.tot.saturating_add(1);
        }
    }
}

/// Accumulated Pillar C universal atom histograms, rolling 4-grams, and line frequencies.
pub(crate) struct AtomAccum {
    pub hist_add: [u32; 256],
    pub hist_del: [u32; 256],
    pub hist_ctx: [u32; 256],
    pub tot_add: u32,
    pub tot_del: u32,
    pub tot_ctx: u32,
    pub g4_add: Gram4Ring,
    pub g4_del: Gram4Ring,
    pub add_line_hashes: BTreeMap<u64, u32>,
}

impl Default for AtomAccum {
    fn default() -> Self {
        Self {
            hist_add: [0; 256],
            hist_del: [0; 256],
            hist_ctx: [0; 256],
            tot_add: 0,
            tot_del: 0,
            tot_ctx: 0,
            g4_add: Gram4Ring::default(),
            g4_del: Gram4Ring::default(),
            add_line_hashes: BTreeMap::new(),
        }
    }
}

impl AtomAccum {
    pub(crate) fn record_atom(
        &mut self,
        aid: u8,
        pol: AtomPolarity,
        update_ring: bool,
        trunc: &mut u8,
    ) {
        let idx = usize::from(aid);
        match pol {
            AtomPolarity::Added => {
                self.hist_add[idx] = self.hist_add[idx].saturating_add(1);
                self.tot_add = self.tot_add.saturating_add(1);
                if update_ring {
                    self.g4_add.push(aid, trunc);
                }
            }
            AtomPolarity::Deleted => {
                self.hist_del[idx] = self.hist_del[idx].saturating_add(1);
                self.tot_del = self.tot_del.saturating_add(1);
                if update_ring {
                    self.g4_del.push(aid, trunc);
                }
            }
            AtomPolarity::Context | AtomPolarity::Header => {
                self.hist_ctx[idx] = self.hist_ctx[idx].saturating_add(1);
                self.tot_ctx = self.tot_ctx.saturating_add(1);
            }
        }
    }

    pub(crate) fn finalize_q10(&self) -> [i16; VALENCE_ATOMC_DIM] {
        let (h1a, h2a, ua) = entropy_h1_h2_q10(&self.hist_add, self.tot_add);
        let (h1d, h2d, _) = entropy_h1_h2_q10(&self.hist_del, self.tot_del);
        let (jsd_ad, l1_ad) =
            jsd_l1_q10(&self.hist_add, self.tot_add, &self.hist_del, self.tot_del);
        let (jsd_ac, _) = jsd_l1_q10(&self.hist_add, self.tot_add, &self.hist_ctx, self.tot_ctx);
        let lz_a = ratio_q10(self.g4_add.set.len() as u64, u64::from(self.g4_add.tot) + 1);
        let lz_d = ratio_q10(self.g4_del.set.len() as u64, u64::from(self.g4_del.tot) + 1);
        let g4_inter = count_if(self.g4_add.set.iter(), |g| self.g4_del.set.contains(g));
        let g4_union = (self.g4_add.set.len() + self.g4_del.set.len()) as u64 - g4_inter;
        let line_counts: Vec<u32> = self.add_line_hashes.values().copied().collect();
        let line_bits_q12 = i64::from(shannon_entropy_q12(&line_counts));
        [
            h1a,
            h1d,
            h1a.saturating_sub(h1d),
            h2a,
            h2d,
            h2a.saturating_sub(h2d),
            jsd_ad,
            jsd_ac,
            l1_ad,
            ratio_q10(
                log1p_count_q12(u64::from(ua)) as u64,
                (log1p_count_q12(u64::from(self.tot_add)) as u64) + 4096,
            ),
            lz_a,
            lz_d,
            lz_a.saturating_sub(lz_d),
            slog1p_u64_q10(self.g4_add.set.len() as u64),
            ratio_q10(g4_inter, g4_union + 1),
            clamp_i16((line_bits_q12 * LN2_Q16 + (1 << 17)) >> 18),
        ]
    }
}
