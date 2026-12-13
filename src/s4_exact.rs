//! Pure-integer (`Q10 i16`) Stage-4 exact set overlap (`s15[:,1,:]`), exterior areas,
//! and production-file identifier Gram graph features (`struct_s4[0..12]`).
//!
//! Uses sorted deduplicated `Vec<u64>` merge scans (zero `HashMap`, zero RNG, zero floats,
//! zero `unsafe`) matching `extract_stage4.cpp`.

use crate::full184::{
    V05_GUARD_TOKENS, div_round_q10, div_round_q12, is_v05_guard_tok, isqrt_ratio_q10,
    log1p_q12_to_q10, log1p_u128_q10,
};
use crate::lang::{FeatureSet, LangId, char_literal_end, is_lang_guard, is_lang_keyword};
use crate::math::fnv64_mix;
use crate::s4_atoms::{lookup_sorted, rle_counts, sorted_inter};
use crate::scan::FileRole;
use crate::scan::JAVA_KEYWORDS;
use crate::stats::{MAX_DISTINCT_KEYS, TRUNC_DISTINCT_KEYS, clamp_i16, slog1p_u64_q10};

const MAX_GRAPH_FILES: usize = 32;

type CountList = Vec<(u64, u32)>;
type CountPair<'a> = (&'a [(u64, u32)], &'a [(u64, u32)]);

/// Exact sorted 40-token skip list for Gram co-edit graph (`COMMON_SKIP_ID` in `extract_stage4.cpp`).
pub(crate) const COMMON_SKIP_ID: &[&str] = &[
    "LOG", "LOGGER", "add", "buf", "bytes", "conf", "config", "context", "ctx", "data", "end",
    "equals", "err", "get", "hashCode", "id", "idx", "in", "key", "len", "length", "log", "logger",
    "msg", "name", "off", "out", "pos", "put", "res", "result", "ret", "sb", "set", "size",
    "start", "tmp", "toString", "val", "value",
];

#[inline]
fn cap_push(buf: &mut Vec<u64>, val: u64, trunc: &mut u8) {
    if buf.len() < MAX_DISTINCT_KEYS * 2 {
        buf.push(val);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

#[inline]
fn push_side(p: &mut Vec<u64>, n: &mut Vec<u64>, is_add: bool, val: u64, trunc: &mut u8) {
    cap_push(if is_add { p } else { n }, val, trunc);
}

fn flush_acc_pair(acc: &mut ExactFieldAcc, p: &mut Vec<u64>, n: &mut Vec<u64>, trunc: &mut u8) {
    if !p.is_empty() || !n.is_empty() {
        dedup_sorted(p);
        dedup_sorted(n);
        acc.push_file(p, n, trunc);
        p.clear();
        n.clear();
    }
}

fn dedup_sorted(buf: &mut Vec<u64>) {
    buf.sort_unstable();
    buf.dedup();
    if buf.len() > MAX_DISTINCT_KEYS {
        buf.truncate(MAX_DISTINCT_KEYS);
    }
}

#[derive(Default)]
struct ExactFieldAcc {
    tot_p_raw: Vec<u64>,
    tot_n_raw: Vec<u64>,
    e_add_wf: u64,
    e_del_wf: u64,
    c_wf: u64,
    ext_area: u128,
}

impl ExactFieldAcc {
    fn push_file(&mut self, sp: &[u64], sn: &[u64], trunc: &mut u8) {
        let (na, nd, inter) = (sp.len() as u64, sn.len() as u64, sorted_inter(sp, sn));
        for &h in sp {
            cap_push(&mut self.tot_p_raw, h, trunc);
        }
        for &h in sn {
            cap_push(&mut self.tot_n_raw, h, trunc);
        }
        self.e_add_wf = self.e_add_wf.saturating_add(na);
        self.e_del_wf = self.e_del_wf.saturating_add(nd);
        self.c_wf = self.c_wf.saturating_add(inter);
        let area = u128::from(na)
            .saturating_mul(u128::from(nd))
            .saturating_sub(u128::from(inter).saturating_mul(u128::from(inter)));
        self.ext_area = self.ext_area.saturating_add(area);
    }

    fn finalize_q10(&mut self) -> ([i16; 8], CountList, CountList) {
        let tot_p = rle_counts(&mut self.tot_p_raw);
        let tot_n = rle_counts(&mut self.tot_n_raw);
        let (mut ea_t, mut ct, mut j): (u128, u128, usize) = (0, 0, 0);
        for &(h, cp) in &tot_p {
            let c128 = u128::from(cp);
            ea_t = ea_t.saturating_add(c128 * c128);
            while j < tot_n.len() && tot_n[j].0 < h {
                j += 1;
            }
            if j < tot_n.len() && tot_n[j].0 == h {
                ct = ct.saturating_add(c128 * u128::from(tot_n[j].1));
            }
        }
        let (cw, ea_wf, ed_wf) = (
            u128::from(self.c_wf),
            u128::from(self.e_add_wf),
            u128::from(self.e_del_wf),
        );
        let (cxm, uaw, udw) = (
            ct.saturating_sub(cw),
            ea_wf.saturating_sub(cw),
            ed_wf.saturating_sub(cw),
        );
        let den = ea_wf.saturating_add(ed_wf).saturating_add(1);
        let out = [
            log1p_u128_q10(cw),
            log1p_u128_q10(ct),
            log1p_u128_q10(cxm),
            log1p_u128_q10(uaw),
            log1p_u128_q10(udw),
            div_round_q10(cw, den),
            div_round_q10(uaw.saturating_add(udw), den),
            log1p_u128_q10(ea_t.saturating_sub(ct)),
        ];
        (out, tot_p, tot_n)
    }
}

/// Accumulates Stage-4 exact overlap sets and production-file identifier graph.
#[derive(Default)]
pub(crate) struct S4ExactAccum {
    ex: [ExactFieldAcc; 3],
    ex_guard: ExactFieldAcc,
    ex_test_p_raw: Vec<u64>,
    ex_test_n_raw: Vec<u64>,
    has_test_pos: bool,
    file_prod_ids: Vec<Vec<u64>>,
    f_ex_p: [Vec<u64>; 3],
    f_ex_n: [Vec<u64>; 3],
    f_ex_gp: Vec<u64>,
    f_ex_gn: Vec<u64>,
    f_ex_tp: Vec<u64>,
    f_ex_tn: Vec<u64>,
    f_graph_ids: Vec<u64>,
}

impl S4ExactAccum {
    fn step_v11_non_ident(
        &mut self,
        bytes: &[u8],
        i: usize,
        lang: LangId,
        is_add: bool,
        trunc: &mut u8,
    ) -> Result<Option<usize>, ()> {
        let c = bytes[i];
        if (c == b'/' && bytes.get(i + 1) == Some(&b'/')) || (c == b'#' && lang == LangId::Python) {
            return Err(());
        }
        if c == b'"' || c == b'`' || (c == b'\'' && matches!(lang, LangId::Python | LangId::TsJs)) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != c {
                j += 1 + usize::from(bytes[j] == b'\\' && j + 1 < bytes.len());
            }
            return Ok(Some((j + 1).min(bytes.len())));
        }
        if c == b'\''
            && let Some(next_i) = char_literal_end(bytes, i)
        {
            return Ok(Some(next_i));
        }
        if c == b'?' {
            let next = bytes.get(i + 1).copied();
            if lang == LangId::TsJs && matches!(next, Some(b'.' | b'?')) {
                let tag: &[u8] = if next == Some(b'.') { b"?." } else { b"??" };
                push_side(
                    &mut self.f_ex_gp,
                    &mut self.f_ex_gn,
                    is_add,
                    fnv64_mix(tag),
                    trunc,
                );
                return Ok(Some(i + 2));
            }
            if lang == LangId::Rust {
                push_side(
                    &mut self.f_ex_gp,
                    &mut self.f_ex_gn,
                    is_add,
                    fnv64_mix(b"?"),
                    trunc,
                );
                return Ok(Some(i + 1));
            }
        }
        Ok(None)
    }

    pub(crate) fn record_changed_line(
        &mut self,
        meta: (FileRole, LangId, FeatureSet),
        is_add: bool,
        body: &str,
        trimmed: &str,
        ignorable: bool,
        trunc: &mut u8,
    ) {
        let (role, lang, fs) = meta;
        if !ignorable {
            let lh = fnv64_mix(trimmed.as_bytes());
            if role == FileRole::ProdJava {
                push_side(&mut self.f_ex_p[1], &mut self.f_ex_n[1], is_add, lh, trunc);
            }
            if role != FileRole::TestJava {
                push_side(&mut self.f_ex_p[2], &mut self.f_ex_n[2], is_add, lh, trunc);
            }
        }
        let bytes = body.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if fs == FeatureSet::V11 && lang != LangId::Java {
                match self.step_v11_non_ident(bytes, i, lang, is_add, trunc) {
                    Err(()) => break,
                    Ok(Some(next_i)) => {
                        i = next_i;
                        continue;
                    }
                    Ok(None) => {}
                }
            }
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let mut j = i + 1;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                let tok = &body[i..j];
                if (2..=48).contains(&tok.len()) {
                    let is_guard = if fs == FeatureSet::V10 || lang == LangId::Java {
                        is_v05_guard_tok(tok)
                    } else {
                        is_lang_guard(tok, lang, fs, V05_GUARD_TOKENS)
                    };
                    if is_guard {
                        push_side(
                            &mut self.f_ex_gp,
                            &mut self.f_ex_gn,
                            is_add,
                            fnv64_mix(tok.as_bytes()),
                            trunc,
                        );
                    }
                    let is_kw = if fs == FeatureSet::V10 || lang == LangId::Java {
                        JAVA_KEYWORDS.binary_search(&tok).is_ok()
                    } else {
                        is_lang_keyword(tok, lang, fs)
                    };
                    if tok.len() >= 3 && !is_kw {
                        let idh = fnv64_mix(tok.as_bytes());
                        if role == FileRole::ProdJava {
                            push_side(&mut self.f_ex_p[0], &mut self.f_ex_n[0], is_add, idh, trunc);
                            if COMMON_SKIP_ID.binary_search(&tok).is_err() {
                                cap_push(&mut self.f_graph_ids, idh, trunc);
                            }
                        } else if role == FileRole::TestJava {
                            push_side(&mut self.f_ex_tp, &mut self.f_ex_tn, is_add, idh, trunc);
                        }
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }

    pub(crate) fn flush_file(&mut self, trunc: &mut u8) {
        for f in 0..3 {
            flush_acc_pair(
                &mut self.ex[f],
                &mut self.f_ex_p[f],
                &mut self.f_ex_n[f],
                trunc,
            );
        }
        flush_acc_pair(
            &mut self.ex_guard,
            &mut self.f_ex_gp,
            &mut self.f_ex_gn,
            trunc,
        );
        if !self.f_ex_tp.is_empty() || !self.f_ex_tn.is_empty() {
            dedup_sorted(&mut self.f_ex_tp);
            dedup_sorted(&mut self.f_ex_tn);
            self.has_test_pos |= !self.f_ex_tp.is_empty();
            for &h in &self.f_ex_tp {
                cap_push(&mut self.ex_test_p_raw, h, trunc);
            }
            for &h in &self.f_ex_tn {
                cap_push(&mut self.ex_test_n_raw, h, trunc);
            }
            self.f_ex_tp.clear();
            self.f_ex_tn.clear();
        }
        if !self.f_graph_ids.is_empty() && self.file_prod_ids.len() < MAX_GRAPH_FILES {
            dedup_sorted(&mut self.f_graph_ids);
            self.file_prod_ids
                .push(std::mem::take(&mut self.f_graph_ids));
        } else {
            self.f_graph_ids.clear();
        }
    }

    pub(crate) fn finalize_q10(mut self) -> ([i16; 28], [i16; 12]) {
        let mut s15 = [0i16; 28];
        let (f0, ex0_p, ex0_n) = self.ex[0].finalize_q10();
        let (f1, _, _) = self.ex[1].finalize_q10();
        let (f2, _, _) = self.ex[2].finalize_q10();
        s15[0..8].copy_from_slice(&f0);
        s15[8..16].copy_from_slice(&f1);
        s15[16..24].copy_from_slice(&f2);
        let tp = rle_counts(&mut self.ex_test_p_raw);
        let tn = rle_counts(&mut self.ex_test_n_raw);
        s15[24..28].copy_from_slice(&finalize_cross_exact(
            (&ex0_p, &ex0_n),
            (&tp, &tn),
            self.has_test_pos,
            self.ex[0].e_add_wf,
        ));
        let mut head12 = [0i16; 12];
        head12[0] = log1p_u128_q10(self.ex[0].ext_area);
        head12[1] = log1p_u128_q10(self.ex[1].ext_area);
        head12[2] = log1p_u128_q10(self.ex[2].ext_area);
        head12[3] = log1p_u128_q10(self.ex_guard.ext_area);
        head12[4..12].copy_from_slice(&finalize_gram_graph(&self.file_prod_ids));
        (s15, head12)
    }
}

fn finalize_cross_exact(
    prod: CountPair<'_>,
    test: CountPair<'_>,
    has_test_pos: bool,
    prod_e_add_wf: u64,
) -> [i16; 4] {
    let (mut xpp, mut epp, mut etp, mut xnet): (u128, u128, u128, i128) = (0, 0, 0, 0);
    let (mut i_pn, mut i_tp, mut i_tn) = (0usize, 0usize, 0usize);
    for &(h, cp) in prod.0 {
        let c128 = u128::from(cp);
        epp = epp.saturating_add(c128 * c128);
        let cn = lookup_sorted(prod.1, &mut i_pn, h);
        let tp = lookup_sorted(test.0, &mut i_tp, h);
        let tn = lookup_sorted(test.1, &mut i_tn, h);
        xpp = xpp.saturating_add(c128 * u128::from(tp));
        xnet = xnet
            .saturating_add((i128::from(cp) - i128::from(cn)) * (i128::from(tp) - i128::from(tn)));
    }
    for &(_, tp) in test.0 {
        etp = etp.saturating_add(u128::from(tp) * u128::from(tp));
    }
    let cos_pp = if epp > 0 && etp > 0 {
        isqrt_ratio_q10(xpp, epp.saturating_mul(etp)).min(1024)
    } else {
        0
    };
    let uncov = if has_test_pos {
        u128::from(prod_e_add_wf).saturating_sub(xpp)
    } else {
        u128::from(prod_e_add_wf)
    };
    [
        log1p_u128_q10(xpp),
        log1p_u128_q10(xnet.max(0) as u128),
        cos_pp,
        log1p_u128_q10(uncov),
    ]
}

fn dsu_find(parent: &mut [usize; MAX_GRAPH_FILES], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn finalize_gram_graph(file_ids: &[Vec<u64>]) -> [i16; 8] {
    let fg = file_ids.len().min(MAX_GRAPH_FILES);
    if fg == 0 {
        return [0; 8];
    }
    let mut g = [[0u64; MAX_GRAPH_FILES]; MAX_GRAPH_FILES];
    let mut parent: [usize; MAX_GRAPH_FILES] = std::array::from_fn(|i| i);
    for a in 0..fg {
        g[a][a] = file_ids[a].len() as u64;
        for b in (a + 1)..fg {
            let inter = sorted_inter(&file_ids[a], &file_ids[b]);
            g[a][b] = inter;
            g[b][a] = inter;
            if inter >= 1 {
                let (ra, rb) = (dsu_find(&mut parent, a), dsu_find(&mut parent, b));
                if ra != rb {
                    parent[ra] = rb;
                }
            }
        }
    }
    let (mut tr_g, mut frob2, mut tr_g3): (u128, u128, u128) = (0, 0, 0);
    for a in 0..fg {
        tr_g = tr_g.saturating_add(u128::from(g[a][a]));
        for b in 0..fg {
            let gab = u128::from(g[a][b]);
            frob2 = frob2.saturating_add(gab * gab);
            if gab != 0 {
                let s: u128 = (0..fg)
                    .map(|c| u128::from(g[b][c]) * u128::from(g[c][a]))
                    .sum();
                tr_g3 = tr_g3.saturating_add(gab.saturating_mul(s));
            }
        }
    }
    let pr_q12 = if frob2 > 0 {
        div_round_q12(tr_g.saturating_mul(tr_g), frob2)
    } else {
        4096
    };
    let pr_q10 = clamp_i16(((pr_q12.min(i64::MAX as u64) as i64) + 2) >> 2);
    let tr_ratio = if frob2 > 0 {
        let s_q12 = if frob2 <= (u128::MAX >> 24) {
            (frob2 << 24).isqrt()
        } else {
            frob2.isqrt() << 12
        };
        div_round_q10(tr_g3.saturating_mul(4096), frob2.saturating_mul(s_q12))
    } else {
        0
    };
    let beta0 = (0..fg).filter(|&a| dsu_find(&mut parent, a) == a).count() as u64;
    let (min_syn, std_syn) = compute_file_synergy(&g, fg);
    [
        pr_q10,
        log1p_q12_to_q10(pr_q12),
        tr_ratio,
        clamp_i16((beta0 as i64) << 10),
        div_round_q10(u128::from(beta0), fg as u128),
        slog1p_u64_q10(beta0),
        min_syn,
        std_syn,
    ]
}

fn compute_file_synergy(g: &[[u64; MAX_GRAPH_FILES]; MAX_GRAPH_FILES], fg: usize) -> (i16, i16) {
    if fg < 2 {
        return (0, 0);
    }
    const ONE_Q16: u64 = 65_536;
    let (mut min_syn, mut sum_syn, mut sum_syn2): (u64, u128, u128) = (ONE_Q16, 0, 0);
    for a in 0..fg {
        let (mut dot, mut n_rest2): (u128, u128) = (0, 0);
        for b in (0..fg).filter(|&b| b != a) {
            dot = dot.saturating_add(u128::from(g[a][b]));
            for c in (0..fg).filter(|&c| c != a) {
                n_rest2 = n_rest2.saturating_add(u128::from(g[b][c]));
            }
        }
        let cos_q16 = if g[a][a] > 0 && n_rest2 > 0 {
            let prod = u128::from(g[a][a]).saturating_mul(n_rest2);
            let den = if prod <= (u128::MAX >> 32) {
                (prod << 32).isqrt()
            } else {
                prod.isqrt() << 16
            };
            ((dot << 32) + (den >> 1))
                .checked_div(den)
                .map_or(0, |q| q.min(u128::from(ONE_Q16)) as u64)
        } else {
            0
        };
        min_syn = min_syn.min(cos_q16);
        sum_syn += u128::from(cos_q16);
        sum_syn2 += u128::from(cos_q16) * u128::from(cos_q16);
    }
    let fg128 = fg as u128;
    let mean = sum_syn / fg128;
    let std_q16 = (sum_syn2 / fg128).saturating_sub(mean * mean).isqrt() as u64;
    (
        clamp_i16(((min_syn + 32) >> 6) as i64),
        clamp_i16(((std_q16 + 32) >> 6) as i64),
    )
}
