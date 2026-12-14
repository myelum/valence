//! Pure-integer (`Q10 i16`) Stage-4 exact set overlap, Gram graph, and hunk structural physics.

use std::cmp::Ordering;

use crate::diff::{classify_file, parse_git_b_path, parse_hunk_start_c, truncate_utf8};
use crate::intern::{IDENT_CONT, Interner, PROP_COMMON_SKIP, PROP_KW, PROP_V05_GUARD};
use crate::math::{
    LF_HAS_LOWER_N, LF_HAS_LPAREN, LF_HAS_UPPER_TF, clamp_i16, div_round_q10, div_round_q12,
    fnv64_mix, fnv64_mix_and_flags, fnv64_pair, isqrt_ratio_q10, log1p_count_q12, log1p_q12_to_q10,
    log1p_u128_q10, slog1p_half_q10, slog1p_half_u64_q10, slog1p_i64_q10, slog1p_u64_q10,
};
use crate::novel::{MAX_DISTINCT_KEYS, TRUNC_DISTINCT_KEYS, TRUNC_LINE_BYTES};
use crate::tables::{
    FeatureSet, FileInfo, FileRole, LangId, char_literal_end, is_comment_line, is_import_line,
    is_lang_guard, s4_charge_bits, s4_ident_info, s4_v10_guard_charge,
};
use crate::v05::V05State;

const MAX_S4_DIFF_LINES: u32 = 4_000;
const MAX_S4_LINE_BYTES: usize = 4_096;
const MAX_GRAPH_FILES: usize = 32;

pub(crate) const ATOM_IS_IDENT: u8 = 1 << 0;
pub(crate) const ATOM_IS_KW: u8 = 1 << 1;

const HL_FLAG_COMPUTED: u8 = 1 << 0;
const HL_IS_NULL_GUARD: u8 = 1 << 1;
const HL_MAYBE_CATCH: u8 = 1 << 2;
const HL_CHG_READY: u8 = 1 << 3;
const HL_ATOM_DQ_READY: u8 = 1 << 4;
const HL_HAS_EQ: u8 = 1 << 5;
const HL_LINE_FLAGS_READY: u8 = 1 << 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct S4Atom {
    pub start: u16,
    pub end: u16,
    pub cls: u8,
    pub flags: u8,
}

impl S4Atom {
    #[inline(always)]
    pub const fn is_ident(self) -> bool {
        (self.flags & ATOM_IS_IDENT) != 0
    }
    #[inline(always)]
    pub const fn is_kw(self) -> bool {
        (self.flags & ATOM_IS_KW) != 0
    }
    #[inline(always)]
    pub fn t_hash(self, body: &str) -> u64 {
        fnv64_pair(
            b"T",
            &body.as_bytes()[usize::from(self.start)..usize::from(self.end)],
        )
    }
}

#[derive(Clone, Copy)]
struct HunkLineRec {
    start: u32,
    end: u32,
    atom_off: u32,
    atom_len: u16,
    flags: u8,
    tokenized: bool,
    dq0: u8,
    dq1: u8,
    dq5: u8,
    lflags: u8,
    dq2: u16,
    dq3: u16,
    dq4: u16,
}

#[inline]
const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}
#[inline]
fn trim_s4(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r'])
}
#[inline]
fn is_ignorable_line(t: &str, lang: LangId, fs: FeatureSet) -> bool {
    t.len() < 4 || is_comment_line(t, lang, fs) || is_import_line(t, lang, fs)
}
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

fn dedup_sorted(buf: &mut Vec<u64>) {
    buf.sort_unstable();
    buf.dedup();
    if buf.len() > MAX_DISTINCT_KEYS {
        buf.truncate(MAX_DISTINCT_KEYS);
    }
}

fn sorted_inter(a: &[u64], b: &[u64]) -> u64 {
    let (mut i, mut j, mut cnt) = (0usize, 0usize, 0u64);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Equal => {
                cnt += 1;
                i += 1;
                j += 1;
            }
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
        }
    }
    cnt
}

fn rle_counts_into(raw: &mut [u64], out: &mut Vec<(u64, u32)>) {
    out.clear();
    if raw.is_empty() {
        return;
    }
    raw.sort_unstable();
    let (mut cur, mut cnt) = (raw[0], 1u32);
    for &h in &raw[1..] {
        if h == cur {
            cnt = cnt.saturating_add(1);
        } else {
            out.push((cur, cnt));
            (cur, cnt) = (h, 1);
        }
    }
    out.push((cur, cnt));
}

fn lookup_sorted(pairs: &[(u64, u32)], cursor: &mut usize, key: u64) -> u32 {
    while *cursor < pairs.len() && pairs[*cursor].0 < key {
        *cursor += 1;
    }
    if *cursor < pairs.len() && pairs[*cursor].0 == key {
        pairs[*cursor].1
    } else {
        0
    }
}

fn try_scan_s4_quoted(bytes: &[u8], i: usize, lang: LangId, fs: FeatureSet) -> Option<usize> {
    let c = bytes[i];
    let full = if fs == FeatureSet::V10 || lang == LangId::Java {
        c == b'"' || c == b'\''
    } else if c == b'"'
        || c == b'`'
        || (c == b'\'' && matches!(lang, LangId::Python | LangId::TsJs))
    {
        true
    } else if c == b'\'' {
        return char_literal_end(bytes, i);
    } else {
        return None;
    };
    if !full {
        return None;
    }
    let mut j = i + 1;
    while j < bytes.len() {
        if bytes[j] == b'\\' && j + 1 < bytes.len() {
            j += 2;
            continue;
        }
        let done = bytes[j] == c;
        j += 1;
        if done {
            break;
        }
    }
    Some(j)
}

pub(crate) fn tokenize_line_atoms_into(
    line: &str,
    lang: LangId,
    fs: FeatureSet,
    out: &mut Vec<S4Atom>,
) {
    let (start_len, bytes, mut i, mut prev_dot) = (out.len(), line.as_bytes(), 0usize, false);
    let n = bytes.len();
    while i < n && out.len() - start_len < 48 {
        let c = bytes[i];
        if (c == b'/' && i + 1 < n && bytes[i + 1] == b'/')
            || (fs == FeatureSet::V11 && lang == LangId::Python && c == b'#')
        {
            break;
        }
        if let Some(end_i) = try_scan_s4_quoted(bytes, i, lang, fs) {
            out.push(S4Atom {
                start: i as u16,
                end: end_i as u16,
                cls: 5,
                flags: ATOM_IS_KW,
            });
            (prev_dot, i) = (false, end_i);
        } else if is_ident_start(c) {
            let mut j = i + 1;
            while j < n && IDENT_CONT[usize::from(bytes[j])] != 0 {
                j += 1;
            }
            let (is_kw, base) = s4_ident_info(&line[i..j], lang, fs);
            let cls =
                if base == 5 && (prev_dot || matches!(bytes.get(j).copied(), Some(b'(' | b'['))) {
                    1
                } else {
                    base
                };
            out.push(S4Atom {
                start: i as u16,
                end: j as u16,
                cls,
                flags: ATOM_IS_IDENT | if is_kw { ATOM_IS_KW } else { 0 },
            });
            (prev_dot, i) = (false, j);
        } else if c.is_ascii_digit() {
            let mut j = i + 1;
            while j < n && (IDENT_CONT[usize::from(bytes[j])] != 0 || bytes[j] == b'.') {
                j += 1;
            }
            out.push(S4Atom {
                start: i as u16,
                end: j as u16,
                cls: 4,
                flags: ATOM_IS_KW,
            });
            (prev_dot, i) = (false, j);
        } else if c == b'.' {
            (prev_dot, i) = (true, i + 1);
        } else if matches!(
            c,
            b'=' | b'!'
                | b'<'
                | b'>'
                | b'&'
                | b'|'
                | b'+'
                | b'-'
                | b'*'
                | b'/'
                | b'%'
                | b'^'
                | b'?'
        ) {
            let j = i
                + 1
                + usize::from(
                    i + 1 < n
                        && (bytes[i + 1] == b'='
                            || bytes[i + 1] == c
                            || (c == b'-' && bytes[i + 1] == b'>')),
                );
            out.push(S4Atom {
                start: i as u16,
                end: j as u16,
                cls: 4,
                flags: ATOM_IS_KW,
            });
            (prev_dot, i) = (false, j);
        } else {
            (prev_dot, i) = (false, i + 1);
        }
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
    fn reset(&mut self) {
        self.tot_p_raw.clear();
        self.tot_n_raw.clear();
        (self.e_add_wf, self.e_del_wf, self.c_wf, self.ext_area) = (0, 0, 0, 0);
    }
    fn push_file(&mut self, sp: &[u64], sn: &[u64], trunc: &mut u8) {
        let (na, nd, inter) = (sp.len() as u64, sn.len() as u64, sorted_inter(sp, sn));
        for &h in sp {
            cap_push(&mut self.tot_p_raw, h, trunc);
        }
        for &h in sn {
            cap_push(&mut self.tot_n_raw, h, trunc);
        }
        self.e_add_wf += na;
        self.e_del_wf += nd;
        self.c_wf += inter;
        self.ext_area = self.ext_area.saturating_add(
            u128::from(na) * u128::from(nd) - u128::from(inter) * u128::from(inter),
        );
    }
    #[cold]
    fn finalize_q10(
        &mut self,
        tot_p: &mut Vec<(u64, u32)>,
        tot_n: &mut Vec<(u64, u32)>,
    ) -> [i16; 8] {
        rle_counts_into(&mut self.tot_p_raw, tot_p);
        rle_counts_into(&mut self.tot_n_raw, tot_n);
        let (mut ea_t, mut ct, mut j): (u128, u128, usize) = (0, 0, 0);
        for &(h, cp) in tot_p.iter() {
            let c128 = u128::from(cp);
            ea_t = ea_t.saturating_add(c128 * c128);
            while j < tot_n.len() && tot_n[j].0 < h {
                j += 1;
            }
            if j < tot_n.len() && tot_n[j].0 == h {
                ct = ct.saturating_add(c128 * u128::from(tot_n[j].1));
            }
        }
        let (cw, ea, ed) = (
            u128::from(self.c_wf),
            u128::from(self.e_add_wf),
            u128::from(self.e_del_wf),
        );
        let (uaw, udw, den) = (ea.saturating_sub(cw), ed.saturating_sub(cw), ea + ed + 1);
        [
            log1p_u128_q10(cw),
            log1p_u128_q10(ct),
            log1p_u128_q10(ct.saturating_sub(cw)),
            log1p_u128_q10(uaw),
            log1p_u128_q10(udw),
            div_round_q10(cw, den),
            div_round_q10(uaw + udw, den),
            log1p_u128_q10(ea_t.saturating_sub(ct)),
        ]
    }
    fn heap_bytes(&self) -> usize {
        (self.tot_p_raw.capacity() + self.tot_n_raw.capacity()) * 8
    }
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

fn is_catch_swallow(
    diff: &str,
    lines: &[u16],
    recs: &[HunkLineRec],
    li: usize,
    sv: &str,
    lang: LangId,
    fs: FeatureSet,
) -> bool {
    let at = |k: usize| {
        let r = recs[usize::from(lines[k])];
        &diff[r.start as usize..r.end as usize]
    };
    if fs == FeatureSet::V11
        && lang == LangId::Python
        && sv.starts_with("except")
        && sv.ends_with(':')
    {
        return li + 1 < lines.len() && {
            let nx = trim_s4(at(li + 1));
            nx == "pass" || nx == "..." || nx.starts_with('#')
        };
    }
    if !sv.contains("catch") || !sv.contains('(') {
        return false;
    }
    if sv.contains("{}") || sv.contains("{ }") {
        return true;
    }
    if li + 1 >= lines.len() {
        return false;
    }
    let nx = trim_s4(at(li + 1));
    let sw = nx == "}"
        || nx.starts_with("//")
        || nx.starts_with("LOG.")
        || nx.starts_with("log.")
        || nx.starts_with("logger.");
    sw && (li + 2 >= lines.len() || trim_s4(at(li + 2)) == "}" || nx == "}")
}

fn line_establishes_null_guard(sv: &str, lang: LangId, fs: FeatureSet) -> bool {
    if fs == FeatureSet::V10 || matches!(lang, LangId::Java | LangId::Other) {
        return sv.contains("null") && (sv.contains("if") || sv.contains('?'));
    }
    match lang {
        LangId::Rust => {
            (sv.contains("if") || sv.contains("match"))
                && (sv.contains("if let Some")
                    || sv.contains("if let Ok")
                    || sv.contains("is_some")
                    || sv.contains("is_none")
                    || sv.contains("None"))
        }
        LangId::Python => sv.contains("None") && (sv.contains("if") || sv.contains("elif")),
        LangId::Go => sv.contains("nil") && sv.contains("if"),
        LangId::TsJs => {
            ((sv.contains("null") || sv.contains("undefined"))
                && (sv.contains("if") || sv.contains('?')))
                || sv.contains("?.")
        }
        LangId::CCpp => {
            (sv.contains("NULL") || sv.contains("nullptr"))
                && (sv.contains("if") || sv.contains('?'))
        }
        LangId::Java | LangId::Other => false,
    }
}

#[derive(Default)]
struct ImageStats {
    catch_swallow: i64,
    unguarded_deref: i64,
    levy_ij: i64,
    levy_jk: i64,
    levy_ki: i64,
    cls_bi: [i64; 25],
}

fn dsu_find(parent: &mut [usize; MAX_GRAPH_FILES], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[cold]
fn finalize_gram_graph(file_ids: &[Vec<u64>], fg: usize) -> [i16; 8] {
    let fg = fg.min(MAX_GRAPH_FILES);
    if fg == 0 {
        return [0; 8];
    }
    let mut g = [[0u64; MAX_GRAPH_FILES]; MAX_GRAPH_FILES];
    let mut parent: [usize; MAX_GRAPH_FILES] = std::array::from_fn(|i| i);
    for a in 0..fg {
        g[a][a] = file_ids[a].len() as u64;
        for b in (a + 1)..fg {
            let inter = sorted_inter(&file_ids[a], &file_ids[b]);
            (g[a][b], g[b][a]) = (inter, inter);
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
    let tr_ratio = if frob2 > 0 {
        let sq = if frob2 <= (u128::MAX >> 24) {
            (frob2 << 24).isqrt()
        } else {
            frob2.isqrt() << 12
        };
        div_round_q10(tr_g3.saturating_mul(4096), frob2.saturating_mul(sq))
    } else {
        0
    };
    let beta0 = (0..fg).filter(|&a| dsu_find(&mut parent, a) == a).count() as u64;
    let (min_syn, std_syn) = if fg < 2 {
        (0, 0)
    } else {
        const ONE_Q16: u64 = 65_536;
        let (mut mn, mut s1, mut s2): (u64, u128, u128) = (ONE_Q16, 0, 0);
        for a in 0..fg {
            let (mut dot, mut nr2): (u128, u128) = (0, 0);
            for b in (0..fg).filter(|&b| b != a) {
                dot += u128::from(g[a][b]);
                for c in (0..fg).filter(|&c| c != a) {
                    nr2 += u128::from(g[b][c]);
                }
            }
            let cos = if g[a][a] > 0 && nr2 > 0 {
                let prod = u128::from(g[a][a]).saturating_mul(nr2);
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
            mn = mn.min(cos);
            s1 += u128::from(cos);
            s2 += u128::from(cos) * u128::from(cos);
        }
        let mean = s1 / (fg as u128);
        let std = (s2 / (fg as u128)).saturating_sub(mean * mean).isqrt() as u64;
        (
            clamp_i16(((mn + 32) >> 6) as i64),
            clamp_i16(((std + 32) >> 6) as i64),
        )
    };
    [
        clamp_i16(((pr_q12.min(i64::MAX as u64) as i64) + 2) >> 2),
        log1p_q12_to_q10(pr_q12),
        tr_ratio,
        clamp_i16((beta0 as i64) << 10),
        div_round_q10(u128::from(beta0), fg as u128),
        slog1p_u64_q10(beta0),
        min_syn,
        std_syn,
    ]
}

#[inline]
fn is_s4_skip_header(line: &str) -> bool {
    line.starts_with("new file mode ")
        || line.starts_with("+++ ")
        || line.starts_with("--- ")
        || line.starts_with("index ")
        || line.starts_with("old mode ")
        || line.starts_with("new mode ")
        || line.starts_with("Binary files ")
}

#[derive(Default)]
pub(crate) struct S4State {
    fs: FeatureSet,
    ex: [ExactFieldAcc; 3],
    ex_guard: ExactFieldAcc,
    ex_test_p_raw: Vec<u64>,
    ex_test_n_raw: Vec<u64>,
    has_test_pos: bool,
    file_prod_ids: Vec<Vec<u64>>,
    file_prod_used: usize,
    f_ex_p: [Vec<u64>; 3],
    f_ex_n: [Vec<u64>; 3],
    f_ex_gp: Vec<u64>,
    f_ex_gn: Vec<u64>,
    f_ex_tp: Vec<u64>,
    f_ex_tn: Vec<u64>,
    f_graph_ids: Vec<u64>,
    file_gen: u16,
    f_raw_cnt: [usize; 7],
    cf_dq: [i64; 6],
    cf_trop_sum: u64,
    cf_trop_max: u64,
    cf_dyck_lock: u64,
    cf_swallow_delta: i64,
    cf_fin_del: u64,
    cf_ung_deref_delta: i64,
    cf_todo_delta: i64,
    cf_orphan: u64,
    riesz_tot_q12: u128,
    riesz_max_q12: u128,
    gap_sum: u128,
    gap_max: u64,
    gap_cnt: u64,
    min_start_c: u32,
    levy_ij_sum: i64,
    levy_jk_sum: i64,
    levy_ki_sum: i64,
    levy_ij_max: u64,
    levy_neg_max: u64,
    levy_neg_cnt: u64,
    cls_bi_delta: [i64; 25],
    tot_hunks: u64,
    file_hunk_cm: Vec<(u32, u64)>,
    hunk_lines: Vec<HunkLineRec>,
    hunk_atoms: Vec<S4Atom>,
    lhs_scratch: Vec<S4Atom>,
    pre_ids: Vec<u16>,
    post_ids: Vec<u16>,
    add_ids: Vec<u16>,
    del_ids: Vec<u16>,
    ctx_ids: Vec<u16>,
    guarded: Vec<u64>,
    del_lhs: Vec<u64>,
    add_lhs: Vec<u64>,
    rle_p0: Vec<(u64, u32)>,
    rle_n0: Vec<(u64, u32)>,
    rle_tp: Vec<(u64, u32)>,
    rle_tn: Vec<(u64, u32)>,
    pub(crate) in_file: bool,
    pub(crate) in_hunk: bool,
    pub(crate) cur_role: FileRole,
    pub(crate) cur_lang: LangId,
    cur_start_c: u32,
    h_la: u32,
    h_ld: u32,
    pub(crate) seen_lines: u32,
    pub(crate) done: bool,
    pub(crate) trunc: u8,
}

impl S4State {
    #[cold]
    pub fn reset(&mut self, fs: FeatureSet) {
        self.fs = fs;
        for e in &mut self.ex {
            e.reset();
        }
        self.ex_guard.reset();
        self.ex_test_p_raw.clear();
        self.ex_test_n_raw.clear();
        self.has_test_pos = false;
        for i in 0..self.file_prod_used {
            self.file_prod_ids[i].clear();
        }
        self.file_prod_used = 0;
        for f in 0..3 {
            self.f_ex_p[f].clear();
            self.f_ex_n[f].clear();
        }
        self.f_ex_gp.clear();
        self.f_ex_gn.clear();
        self.f_ex_tp.clear();
        self.f_ex_tn.clear();
        self.f_graph_ids.clear();
        (self.file_gen, self.f_raw_cnt) = (1, [0; 7]);
        self.cf_dq = [0; 6];
        (
            self.cf_trop_sum,
            self.cf_trop_max,
            self.cf_dyck_lock,
            self.cf_swallow_delta,
            self.cf_fin_del,
            self.cf_ung_deref_delta,
            self.cf_todo_delta,
            self.cf_orphan,
        ) = (0, 0, 0, 0, 0, 0, 0, 0);
        (
            self.riesz_tot_q12,
            self.riesz_max_q12,
            self.gap_sum,
            self.gap_max,
            self.gap_cnt,
            self.min_start_c,
        ) = (0, 0, 0, 0, 0, 1_000_000);
        (
            self.levy_ij_sum,
            self.levy_jk_sum,
            self.levy_ki_sum,
            self.levy_ij_max,
            self.levy_neg_max,
            self.levy_neg_cnt,
        ) = (0, 0, 0, 0, 0, 0);
        (self.cls_bi_delta, self.tot_hunks) = ([0; 25], 0);
        self.file_hunk_cm.clear();
        self.clear_hunk_bufs();
        (
            self.in_file,
            self.in_hunk,
            self.cur_role,
            self.cur_lang,
            self.cur_start_c,
            self.h_la,
            self.h_ld,
            self.seen_lines,
            self.done,
            self.trunc,
        ) = (
            false,
            false,
            FileRole::OtherCode,
            LangId::Other,
            0,
            0,
            0,
            0,
            false,
            0,
        );
    }

    fn clear_hunk_bufs(&mut self) {
        self.hunk_lines.clear();
        self.hunk_atoms.clear();
        self.pre_ids.clear();
        self.post_ids.clear();
        self.add_ids.clear();
        self.del_ids.clear();
        self.ctx_ids.clear();
    }

    pub fn heap_bytes(&self) -> usize {
        self.ex.iter().map(ExactFieldAcc::heap_bytes).sum::<usize>()
            + self.ex_guard.heap_bytes()
            + self
                .file_prod_ids
                .iter()
                .map(|v| v.capacity() * 8)
                .sum::<usize>()
            + self
                .f_ex_p
                .iter()
                .chain(&self.f_ex_n)
                .map(|v| v.capacity() * 8)
                .sum::<usize>()
            + (self.ex_test_p_raw.capacity()
                + self.ex_test_n_raw.capacity()
                + self.f_ex_gp.capacity()
                + self.f_ex_gn.capacity()
                + self.f_ex_tp.capacity()
                + self.f_ex_tn.capacity()
                + self.f_graph_ids.capacity()
                + self.guarded.capacity()
                + self.del_lhs.capacity()
                + self.add_lhs.capacity())
                * 8
            + (self.file_hunk_cm.capacity()
                + self.rle_p0.capacity()
                + self.rle_n0.capacity()
                + self.rle_tp.capacity()
                + self.rle_tn.capacity())
                * 16
            + self.hunk_lines.capacity() * std::mem::size_of::<HunkLineRec>()
            + (self.hunk_atoms.capacity() + self.lhs_scratch.capacity())
                * std::mem::size_of::<S4Atom>()
            + (self.pre_ids.capacity()
                + self.post_ids.capacity()
                + self.add_ids.capacity()
                + self.del_ids.capacity()
                + self.ctx_ids.capacity())
                * 2
    }

    fn ensure_line_atoms(
        diff: &str,
        rec: &mut HunkLineRec,
        hunk_atoms: &mut Vec<S4Atom>,
        lang: LangId,
        fs: FeatureSet,
    ) {
        if rec.tokenized {
            return;
        }
        let off = hunk_atoms.len() as u32;
        tokenize_line_atoms_into(
            &diff[rec.start as usize..rec.end as usize],
            lang,
            fs,
            hunk_atoms,
        );
        (rec.atom_off, rec.atom_len, rec.tokenized) =
            (off, (hunk_atoms.len() as u32 - off) as u16, true);
    }

    fn analyze_image(&mut self, diff: &str, is_post: bool) -> ImageStats {
        let (mut st, mut ci, mut cj, mut ck, mut bi30, mut prev) =
            (ImageStats::default(), 0i64, 0i64, 0i64, [0i64; 30], 5usize);
        self.guarded.clear();
        let ids = if is_post {
            &self.post_ids
        } else {
            &self.pre_ids
        };
        for li in 0..ids.len() {
            let rid = usize::from(ids[li]);
            let r = self.hunk_lines[rid];
            let body = &diff[r.start as usize..r.end as usize];
            let sv = trim_s4(body);
            if sv.is_empty() {
                continue;
            }
            let flags = if (r.flags & HL_FLAG_COMPUTED) != 0 {
                r.flags
            } else {
                let mut fl = r.flags | HL_FLAG_COMPUTED;
                let has_lf = (r.flags & HL_LINE_FLAGS_READY) != 0;
                let need_null = !has_lf
                    || !(self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java)
                    || (r.lflags & LF_HAS_LOWER_N) != 0;
                if need_null && line_establishes_null_guard(sv, self.cur_lang, self.fs) {
                    fl |= HL_IS_NULL_GUARD;
                }
                let maybe_c = if self.fs == FeatureSet::V11 && self.cur_lang == LangId::Python {
                    sv.starts_with("except") && sv.ends_with(':')
                } else if has_lf && (r.lflags & LF_HAS_LPAREN) == 0 {
                    false
                } else {
                    sv.contains("catch") && sv.contains('(')
                };
                if maybe_c {
                    fl |= HL_MAYBE_CATCH;
                }
                self.hunk_lines[rid].flags = fl;
                fl
            };
            if (flags & HL_MAYBE_CATCH) != 0
                && is_catch_swallow(diff, ids, &self.hunk_lines, li, sv, self.cur_lang, self.fs)
            {
                st.catch_swallow += 1;
            }
            Self::ensure_line_atoms(
                diff,
                &mut self.hunk_lines[rid],
                &mut self.hunk_atoms,
                self.cur_lang,
                self.fs,
            );
            let r = self.hunk_lines[rid];
            let atoms = &self.hunk_atoms
                [r.atom_off as usize..r.atom_off as usize + usize::from(r.atom_len)];
            if (flags & HL_IS_NULL_GUARD) != 0 {
                for &a in atoms {
                    if a.is_ident() && !a.is_kw() {
                        let h = a.t_hash(body);
                        if !self.guarded.contains(&h) {
                            self.guarded.push(h);
                        }
                    }
                }
            }
            let has_g = !self.guarded.is_empty();
            for &a in atoms {
                let c_idx = usize::from(a.cls);
                if c_idx < 5 {
                    bi30[prev * 5 + c_idx] += 1;
                    prev = c_idx;
                }
                match a.cls {
                    0 => {
                        st.levy_ij -= cj;
                        st.levy_ki += ck;
                        ci += 1;
                    }
                    1 => {
                        st.levy_ij += ci;
                        st.levy_jk -= ck;
                        cj += 1;
                        if a.is_ident()
                            && !a.is_kw()
                            && (!has_g || !self.guarded.contains(&a.t_hash(body)))
                        {
                            st.unguarded_deref += 1;
                        }
                    }
                    2 | 3 => {
                        st.levy_jk += cj;
                        st.levy_ki -= ci;
                        ck += 1;
                    }
                    _ => {}
                }
            }
        }
        st.cls_bi.copy_from_slice(&bi30[..25]);
        st
    }

    #[allow(clippy::too_many_lines)]
    fn tally_charge(&mut self, diff: &str, is_add: bool, dq: &mut [i64; 6]) {
        let (sgn, poly) = (
            if is_add { 1i64 } else { -1i64 },
            self.fs == FeatureSet::V11 && self.cur_lang != LangId::Java,
        );
        let n_ids = if is_add {
            self.add_ids.len()
        } else {
            self.del_ids.len()
        };
        for li in 0..n_ids {
            let rid = usize::from(if is_add {
                self.add_ids[li]
            } else {
                self.del_ids[li]
            });
            Self::ensure_line_atoms(
                diff,
                &mut self.hunk_lines[rid],
                &mut self.hunk_atoms,
                self.cur_lang,
                self.fs,
            );
            let r = self.hunk_lines[rid];
            let sv = &diff[r.start as usize..r.end as usize];
            let (bytes, a_off, a_end) = (
                sv.as_bytes(),
                r.atom_off as usize,
                r.atom_off as usize + usize::from(r.atom_len),
            );
            let has_lf = (r.flags & HL_LINE_FLAGS_READY) != 0;
            if (!has_lf || (r.lflags & LF_HAS_UPPER_TF) != 0)
                && (sv.contains("TODO") || sv.contains("FIXME"))
            {
                self.cf_todo_delta += sgn;
            }
            if sgn < 0
                && (((!has_lf || (r.lflags & LF_HAS_LOWER_N) != 0) && sv.contains("finally"))
                    || ((!has_lf || (r.lflags & LF_HAS_LPAREN) != 0) && sv.contains(".close("))
                    || (poly
                        && (sv.contains("defer ")
                            || ((!has_lf || (r.lflags & LF_HAS_LPAREN) != 0)
                                && sv.contains("free(")))))
            {
                self.cf_fin_del += 1;
            }
            if (r.flags & HL_ATOM_DQ_READY == 0 || (r.flags & HL_HAS_EQ) != 0)
                && let Some(eq) = sv.find('=')
                && eq > 0
                && bytes.get(eq + 1) != Some(&b'=')
                && (self.fs == FeatureSet::V10 || bytes.get(eq + 1) != Some(&b'>'))
                && !matches!(bytes[eq - 1], b'!' | b'<' | b'>')
            {
                let lhs_end = if self.fs == FeatureSet::V11 && bytes[eq - 1] == b':' {
                    eq - 1
                } else {
                    eq
                };
                let lhs_u16 = lhs_end as u16;
                let sl = &self.hunk_atoms[a_off..a_end];
                let last_opt = if !sl.iter().any(|a| a.start < lhs_u16 && a.end > lhs_u16) {
                    sl.iter().rev().find(|a| a.end <= lhs_u16).copied()
                } else {
                    self.lhs_scratch.clear();
                    tokenize_line_atoms_into(
                        &sv[..lhs_end],
                        self.cur_lang,
                        self.fs,
                        &mut self.lhs_scratch,
                    );
                    self.lhs_scratch.last().copied()
                };
                if let Some(last) = last_opt
                    && last.is_ident()
                    && !last.is_kw()
                {
                    let h = last.t_hash(sv);
                    let lhs_set = if is_add {
                        &mut self.add_lhs
                    } else {
                        &mut self.del_lhs
                    };
                    if !lhs_set.contains(&h) {
                        lhs_set.push(h);
                    }
                }
            }
            if (r.flags & HL_ATOM_DQ_READY) != 0 {
                dq[0] += sgn * i64::from(r.dq0);
                dq[1] += sgn * i64::from(r.dq1);
                dq[5] += sgn * i64::from(r.dq5);
            } else {
                for a in &self.hunk_atoms[a_off..a_end] {
                    match a.cls {
                        1 => dq[0] += sgn,
                        0 => dq[1] += sgn,
                        3 => dq[5] += sgn,
                        _ => {}
                    }
                }
            }
            if (r.flags & HL_CHG_READY) != 0 {
                dq[2] += sgn * i64::from(r.dq2);
                dq[3] += sgn * i64::from(r.dq3);
                dq[4] += sgn * i64::from(r.dq4);
            } else {
                let mut i = 0;
                while i < bytes.len() {
                    if is_ident_start(bytes[i]) {
                        let mut j = i + 1;
                        while j < bytes.len() && IDENT_CONT[usize::from(bytes[j])] != 0 {
                            j += 1;
                        }
                        let b = s4_charge_bits(&sv[i..j], self.cur_lang, self.fs);
                        if b != 0 {
                            if (b & 1) != 0 {
                                dq[2] += sgn;
                            }
                            if (b & 2) != 0 {
                                dq[3] += sgn;
                            }
                            if (b & 4) != 0 {
                                dq[4] += sgn;
                            }
                        }
                        i = j;
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }

    fn flush_hunk(&mut self, diff: &str) {
        if !self.in_hunk {
            return;
        }
        let (start_c, h_la, h_ld) = (self.cur_start_c, self.h_la, self.h_ld);
        if h_la > 0 || h_ld > 0 {
            self.tot_hunks += 1;
            self.min_start_c = self.min_start_c.min(start_c);
            let (pre, post) = (
                self.analyze_image(diff, false),
                self.analyze_image(diff, true),
            );
            self.cf_swallow_delta += post.catch_swallow - pre.catch_swallow;
            self.cf_ung_deref_delta += post.unguarded_deref - pre.unguarded_deref;
            let (dij, djk, dki) = (
                post.levy_ij - pre.levy_ij,
                post.levy_jk - pre.levy_jk,
                post.levy_ki - pre.levy_ki,
            );
            self.levy_ij_sum += dij;
            self.levy_jk_sum += djk;
            self.levy_ki_sum += dki;
            self.levy_ij_max = self.levy_ij_max.max(dij.unsigned_abs());
            if dij < 0 {
                self.levy_neg_cnt += 1;
                self.levy_neg_max = self.levy_neg_max.max(dij.unsigned_abs());
            }
            for k in 0..25 {
                self.cls_bi_delta[k] += post.cls_bi[k] - pre.cls_bi[k];
            }
            let mut dq = [0i64; 6];
            self.del_lhs.clear();
            self.add_lhs.clear();
            self.tally_charge(diff, true, &mut dq);
            self.tally_charge(diff, false, &mut dq);
            for (dst, &d) in self.cf_dq.iter_mut().zip(&dq) {
                *dst += d;
            }
            let gdef = (dq[0] - 2 * dq[1]).max(0) as u64;
            self.cf_trop_sum = self.cf_trop_sum.saturating_add(gdef);
            self.cf_trop_max = self.cf_trop_max.max(gdef);
            self.cf_dyck_lock = self
                .cf_dyck_lock
                .saturating_add((dq[2] - dq[3]).unsigned_abs());
            if !self.del_lhs.is_empty() {
                for li in 0..self.ctx_ids.len() {
                    let rid = usize::from(self.ctx_ids[li]);
                    Self::ensure_line_atoms(
                        diff,
                        &mut self.hunk_lines[rid],
                        &mut self.hunk_atoms,
                        self.cur_lang,
                        self.fs,
                    );
                    let r = self.hunk_lines[rid];
                    let body = &diff[r.start as usize..r.end as usize];
                    let atoms = &self.hunk_atoms
                        [r.atom_off as usize..r.atom_off as usize + usize::from(r.atom_len)];
                    if atoms.iter().any(|&a| {
                        a.is_ident() && !a.is_kw() && {
                            let h = a.t_hash(body);
                            self.del_lhs.contains(&h) && !self.add_lhs.contains(&h)
                        }
                    }) {
                        self.cf_orphan += 1;
                    }
                }
            }
            let m1 = log1p_count_q12(u64::from(h_la) + u64::from(h_ld)) as u64;
            let m2 = ((log1p_count_q12(dq[4].unsigned_abs().saturating_add(gdef)) as u64) + 1) >> 1;
            self.file_hunk_cm.push((start_c, m1.saturating_add(m2)));
        }
        self.clear_hunk_bufs();
        (self.in_hunk, self.h_la, self.h_ld) = (false, 0, 0);
    }

    #[cold]
    fn flush_file(&mut self) {
        if !self.file_hunk_cm.is_empty() {
            // Insertion sort on tiny hunk list (eliminates `(u32, u64)` quicksort from binary!).
            for i in 1..self.file_hunk_cm.len() {
                let k = self.file_hunk_cm[i];
                let mut j = i;
                while j > 0 && self.file_hunk_cm[j - 1] > k {
                    self.file_hunk_cm[j] = self.file_hunk_cm[j - 1];
                    j -= 1;
                }
                self.file_hunk_cm[j] = k;
            }
            let (mut f_phi, mut f_msum, len): (u128, u128, usize) = (0, 0, self.file_hunk_cm.len());
            for a in 0..len {
                let (ca, ma) = self.file_hunk_cm[a];
                f_msum = f_msum.saturating_add(u128::from(ma));
                if a + 1 < len {
                    let g = u64::from(self.file_hunk_cm[a + 1].0.saturating_sub(ca));
                    self.gap_sum = self.gap_sum.saturating_add(u128::from(g));
                    self.gap_max = self.gap_max.max(g);
                    self.gap_cnt += 1;
                }
                for &(cb, mb) in self.file_hunk_cm.iter().take((a + 32).min(len)).skip(a + 1) {
                    let r = u128::from(cb.abs_diff(ca)) + 16;
                    f_phi = f_phi.saturating_add((u128::from(ma) * u128::from(mb) + (r >> 1)) / r);
                }
            }
            let den = f_msum.saturating_add(4096);
            let f_riesz = (f_phi + (den >> 1)) / den;
            self.riesz_tot_q12 = self.riesz_tot_q12.saturating_add(f_riesz);
            self.riesz_max_q12 = self.riesz_max_q12.max(f_riesz);
            self.file_hunk_cm.clear();
        }
        flush_acc_pair(
            &mut self.ex[0],
            &mut self.f_ex_p[0],
            &mut self.f_ex_n[0],
            &mut self.trunc,
        );
        if self.cur_role == FileRole::ProdJava {
            if !self.f_ex_p[1].is_empty() || !self.f_ex_n[1].is_empty() {
                dedup_sorted(&mut self.f_ex_p[1]);
                dedup_sorted(&mut self.f_ex_n[1]);
                self.ex[1].push_file(&self.f_ex_p[1], &self.f_ex_n[1], &mut self.trunc);
                self.ex[2].push_file(&self.f_ex_p[1], &self.f_ex_n[1], &mut self.trunc);
                self.f_ex_p[1].clear();
                self.f_ex_n[1].clear();
            }
        } else {
            flush_acc_pair(
                &mut self.ex[1],
                &mut self.f_ex_p[1],
                &mut self.f_ex_n[1],
                &mut self.trunc,
            );
            flush_acc_pair(
                &mut self.ex[2],
                &mut self.f_ex_p[2],
                &mut self.f_ex_n[2],
                &mut self.trunc,
            );
        }
        flush_acc_pair(
            &mut self.ex_guard,
            &mut self.f_ex_gp,
            &mut self.f_ex_gn,
            &mut self.trunc,
        );
        if !self.f_ex_tp.is_empty() || !self.f_ex_tn.is_empty() {
            dedup_sorted(&mut self.f_ex_tp);
            dedup_sorted(&mut self.f_ex_tn);
            self.has_test_pos |= !self.f_ex_tp.is_empty();
            for &h in &self.f_ex_tp {
                cap_push(&mut self.ex_test_p_raw, h, &mut self.trunc);
            }
            for &h in &self.f_ex_tn {
                cap_push(&mut self.ex_test_n_raw, h, &mut self.trunc);
            }
            self.f_ex_tp.clear();
            self.f_ex_tn.clear();
        }
        if !self.f_graph_ids.is_empty() && self.file_prod_used < MAX_GRAPH_FILES {
            dedup_sorted(&mut self.f_graph_ids);
            if self.file_prod_used == self.file_prod_ids.len() {
                self.file_prod_ids.push(Vec::new());
            }
            let dst = &mut self.file_prod_ids[self.file_prod_used];
            dst.clear();
            dst.extend_from_slice(&self.f_graph_ids);
            self.f_graph_ids.clear();
            self.file_prod_used += 1;
        } else {
            self.f_graph_ids.clear();
        }
        (self.file_gen, self.f_raw_cnt) = (self.file_gen.saturating_add(1), [0; 7]);
    }

    pub(crate) fn prep_fused_line(
        &mut self,
        pfx: u8,
        body_start: usize,
        body_end: usize,
        trimmed: &str,
        pre_hash: Option<(u64, u8)>,
    ) -> (Option<usize>, Option<usize>, Option<(u64, u8)>) {
        self.seen_lines += 1;
        let need_rec = match pfx {
            b' ' => {
                self.ctx_ids.len() < 48 || self.pre_ids.len() < 128 || self.post_ids.len() < 128
            }
            b'+' => self.add_ids.len() < 64 || self.post_ids.len() < 128,
            b'-' => self.del_ids.len() < 64 || self.pre_ids.len() < 128,
            _ => false,
        };
        let (mut rec_opt, mut chg_opt, mut line_hash) = (None, None, pre_hash);
        if pfx == b'+' || pfx == b'-' {
            let is_add = pfx == b'+';
            if is_add {
                self.h_la += 1;
            } else {
                self.h_ld += 1;
            }
            if trimmed.len() >= 4 {
                let (lh, fl) = pre_hash.unwrap_or_else(|| fnv64_mix_and_flags(trimmed.as_bytes()));
                line_hash = Some((lh, fl));
                if self.cur_role == FileRole::ProdJava {
                    push_side(
                        &mut self.f_ex_p[1],
                        &mut self.f_ex_n[1],
                        is_add,
                        lh,
                        &mut self.trunc,
                    );
                } else if self.cur_role != FileRole::TestJava {
                    push_side(
                        &mut self.f_ex_p[2],
                        &mut self.f_ex_n[2],
                        is_add,
                        lh,
                        &mut self.trunc,
                    );
                }
            }
        }
        if need_rec {
            let (rid, atom_off) = (self.hunk_lines.len() as u16, self.hunk_atoms.len() as u32);
            let (fl_ready, lflags) = line_hash.map_or((0, 0), |(_, lf)| (HL_LINE_FLAGS_READY, lf));
            self.hunk_lines.push(HunkLineRec {
                start: body_start as u32,
                end: body_end as u32,
                atom_off,
                atom_len: 0,
                flags: fl_ready,
                tokenized: true,
                dq0: 0,
                dq1: 0,
                dq5: 0,
                lflags,
                dq2: 0,
                dq3: 0,
                dq4: 0,
            });
            rec_opt = Some(usize::from(rid));
            match pfx {
                b' ' => {
                    if self.ctx_ids.len() < 48 {
                        self.ctx_ids.push(rid);
                    }
                    if self.pre_ids.len() < 128 {
                        self.pre_ids.push(rid);
                    }
                    if self.post_ids.len() < 128 {
                        self.post_ids.push(rid);
                    }
                }
                b'+' => {
                    if self.add_ids.len() < 64 {
                        self.add_ids.push(rid);
                        chg_opt = Some(usize::from(rid));
                    }
                    if self.post_ids.len() < 128 {
                        self.post_ids.push(rid);
                    }
                }
                b'-' => {
                    if self.del_ids.len() < 64 {
                        self.del_ids.push(rid);
                        chg_opt = Some(usize::from(rid));
                    }
                    if self.pre_ids.len() < 128 {
                        self.pre_ids.push(rid);
                    }
                }
                _ => {}
            }
        }
        (rec_opt, chg_opt, line_hash)
    }

    #[inline(always)]
    pub(crate) fn extend_fused_atoms(&mut self, atoms: &[S4Atom]) {
        self.hunk_atoms.extend_from_slice(atoms);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_fused_rec(
        &mut self,
        rec_id: Option<usize>,
        chg_id: Option<usize>,
        dq2: u16,
        dq3: u16,
        dq4: u16,
        atom_dq: (u8, u8, u8),
        has_eq: bool,
    ) {
        if let Some(rid) = rec_id {
            self.hunk_lines[rid].atom_len =
                (self.hunk_atoms.len() as u32 - self.hunk_lines[rid].atom_off) as u16;
        }
        if let Some(cid) = chg_id {
            let r = &mut self.hunk_lines[cid];
            r.flags |= HL_CHG_READY | HL_ATOM_DQ_READY | if has_eq { HL_HAS_EQ } else { 0 };
            (r.dq0, r.dq1, r.dq5, r.dq2, r.dq3, r.dq4) =
                (atom_dq.0, atom_dq.1, atom_dq.2, dq2, dq3, dq4);
        }
    }

    #[inline]
    pub(crate) fn record_fused_qmark(&mut self, is_add: bool, tag: &[u8]) {
        let rc = &mut self.f_raw_cnt[if is_add { 2 } else { 3 }];
        if *rc < MAX_DISTINCT_KEYS * 2 {
            *rc += 1;
            (if is_add {
                &mut self.f_ex_gp
            } else {
                &mut self.f_ex_gn
            })
            .push(fnv64_mix(tag));
        } else {
            self.trunc |= TRUNC_DISTINCT_KEYS;
        }
    }

    #[inline(never)]
    pub(crate) fn record_fused_ident(
        &mut self,
        is_add: bool,
        tok: &str,
        tid: u32,
        props: u16,
        intern: &mut Interner,
    ) {
        if !(2..=48).contains(&tok.len()) {
            return;
        }
        let (fgen, can_d) = (self.file_gen, self.file_gen < u16::MAX);
        if (props & PROP_V05_GUARD) != 0 {
            let rc = &mut self.f_raw_cnt[if is_add { 2 } else { 3 }];
            if *rc < MAX_DISTINCT_KEYS * 2 {
                *rc += 1;
                let gs = if is_add {
                    &mut intern.cold_mut(tid).s4_gen_gp
                } else {
                    &mut intern.cold_mut(tid).s4_gen_gn
                };
                if !can_d || *gs != fgen {
                    *gs = fgen;
                    let mix = intern.ensure_mix(tid, tok);
                    (if is_add {
                        &mut self.f_ex_gp
                    } else {
                        &mut self.f_ex_gn
                    })
                    .push(mix);
                }
            } else {
                self.trunc |= TRUNC_DISTINCT_KEYS;
            }
        }
        if matches!(self.cur_role, FileRole::ProdJava | FileRole::TestJava)
            && tok.len() >= 3
            && (props & PROP_KW) == 0
        {
            let (rc_i, is_prod) = if self.cur_role == FileRole::ProdJava {
                (usize::from(!is_add), true)
            } else {
                (if is_add { 4 } else { 5 }, false)
            };
            if self.f_raw_cnt[rc_i] < MAX_DISTINCT_KEYS * 2 {
                self.f_raw_cnt[rc_i] += 1;
                let gs = if is_add {
                    &mut intern.cold_mut(tid).s4_gen_add
                } else {
                    &mut intern.cold_mut(tid).s4_gen_del
                };
                if !can_d || *gs != fgen {
                    *gs = fgen;
                    let mix = intern.ensure_mix(tid, tok);
                    let dst = match (is_prod, is_add) {
                        (true, true) => &mut self.f_ex_p[0],
                        (true, false) => &mut self.f_ex_n[0],
                        (false, true) => &mut self.f_ex_tp,
                        (false, false) => &mut self.f_ex_tn,
                    };
                    dst.push(mix);
                }
            } else {
                self.trunc |= TRUNC_DISTINCT_KEYS;
            }
            if is_prod && (props & PROP_COMMON_SKIP) == 0 {
                if self.f_raw_cnt[6] < MAX_DISTINCT_KEYS * 2 {
                    self.f_raw_cnt[6] += 1;
                    if !can_d || intern.cold(tid).s4_gen_graph != fgen {
                        intern.cold_mut(tid).s4_gen_graph = fgen;
                        self.f_graph_ids.push(intern.ensure_mix(tid, tok));
                    }
                } else {
                    self.trunc |= TRUNC_DISTINCT_KEYS;
                }
            }
        }
    }

    #[cold]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn record_changed_line(
        &mut self,
        is_add: bool,
        body: &str,
        trimmed: &str,
        chg_rec: Option<usize>,
        mut v05_sink: Option<&mut V05State>,
        intern: &mut Interner,
        seed: [u64; 2],
    ) {
        let (role, lang, fs) = (self.cur_role, self.cur_lang, self.fs);
        if !is_ignorable_line(trimmed, lang, fs) {
            let lh = fnv64_mix(trimmed.as_bytes());
            if role == FileRole::ProdJava {
                push_side(
                    &mut self.f_ex_p[1],
                    &mut self.f_ex_n[1],
                    is_add,
                    lh,
                    &mut self.trunc,
                );
            } else if role != FileRole::TestJava {
                push_side(
                    &mut self.f_ex_p[2],
                    &mut self.f_ex_n[2],
                    is_add,
                    lh,
                    &mut self.trunc,
                );
            }
        }
        let (need_ids, poly_skip) = (
            matches!(role, FileRole::ProdJava | FileRole::TestJava),
            fs == FeatureSet::V11 && lang != LangId::Java,
        );
        let fuse_chg = !poly_skip && chg_rec.is_some();
        let (mut dq2, mut dq3, mut dq4, bytes, mut i) = (0u16, 0u16, 0u16, body.as_bytes(), 0usize);
        while i < bytes.len() {
            if poly_skip {
                let c = bytes[i];
                if (c == b'/' && bytes.get(i + 1) == Some(&b'/'))
                    || (c == b'#' && lang == LangId::Python)
                {
                    break;
                }
                if c == b'"'
                    || c == b'`'
                    || (c == b'\'' && matches!(lang, LangId::Python | LangId::TsJs))
                {
                    let mut j = i + 1;
                    while j < bytes.len() && bytes[j] != c {
                        j += 1 + usize::from(bytes[j] == b'\\' && j + 1 < bytes.len());
                    }
                    i = (j + 1).min(bytes.len());
                    continue;
                }
                if c == b'\''
                    && let Some(nx) = char_literal_end(bytes, i)
                {
                    i = nx;
                    continue;
                }
                if c == b'?' {
                    let nx = bytes.get(i + 1).copied();
                    if lang == LangId::TsJs && matches!(nx, Some(b'.' | b'?')) {
                        let tag: &[u8] = if nx == Some(b'.') { b"?." } else { b"??" };
                        self.record_fused_qmark(is_add, tag);
                        if let Some(v05) = v05_sink.as_deref_mut() {
                            v05.record_fused_qmark(
                                is_add,
                                tag,
                                if nx == Some(b'?') { 2 } else { 0 },
                            );
                        }
                        i += 2;
                        continue;
                    }
                    if lang == LangId::Rust {
                        self.record_fused_qmark(is_add, b"?");
                        if let Some(v05) = v05_sink.as_deref_mut() {
                            v05.record_fused_qmark(is_add, b"?", 4);
                        }
                        i += 1;
                        continue;
                    }
                }
            }
            if is_ident_start(bytes[i]) {
                let mut j = i + 1;
                while j < bytes.len() && IDENT_CONT[usize::from(bytes[j])] != 0 {
                    j += 1;
                }
                let tok = &body[i..j];
                if !need_ids {
                    if !poly_skip {
                        let b = s4_v10_guard_charge(tok);
                        if b != 0 {
                            if fuse_chg {
                                dq2 += u16::from((b & 1) != 0);
                                dq3 += u16::from((b & 2) != 0);
                                dq4 += u16::from((b & 4) != 0);
                            }
                            if (b & 8) != 0 {
                                let rc = &mut self.f_raw_cnt[if is_add { 2 } else { 3 }];
                                if *rc < MAX_DISTINCT_KEYS * 2 {
                                    *rc += 1;
                                    (if is_add {
                                        &mut self.f_ex_gp
                                    } else {
                                        &mut self.f_ex_gn
                                    })
                                    .push(fnv64_mix(tok.as_bytes()));
                                } else {
                                    self.trunc |= TRUNC_DISTINCT_KEYS;
                                }
                            }
                        }
                    } else if (2..=48).contains(&tok.len()) && is_lang_guard(tok, lang, fs) {
                        let rc = &mut self.f_raw_cnt[if is_add { 2 } else { 3 }];
                        if *rc < MAX_DISTINCT_KEYS * 2 {
                            *rc += 1;
                            (if is_add {
                                &mut self.f_ex_gp
                            } else {
                                &mut self.f_ex_gn
                            })
                            .push(fnv64_mix(tok.as_bytes()));
                        } else {
                            self.trunc |= TRUNC_DISTINCT_KEYS;
                        }
                    }
                } else {
                    if fuse_chg {
                        let b = s4_charge_bits(tok, lang, fs);
                        dq2 += u16::from((b & 1) != 0);
                        dq3 += u16::from((b & 2) != 0);
                        dq4 += u16::from((b & 4) != 0);
                    }
                    if (2..=48).contains(&tok.len()) || v05_sink.is_some() {
                        let (tid, _, info) = intern.lookup_with_props(tok, lang, fs, seed);
                        if let Some(v05) = v05_sink.as_deref_mut() {
                            v05.record_fused_ident(is_add, tok, tid, info.props, intern);
                        }
                        self.record_fused_ident(is_add, tok, tid, info.props, intern);
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
        if fuse_chg && let Some(rid) = chg_rec {
            let r = &mut self.hunk_lines[rid];
            r.flags |= HL_CHG_READY;
            (r.dq2, r.dq3, r.dq4) = (dq2, dq3, dq4);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn consume_line(
        &mut self,
        diff: &str,
        line_start: usize,
        line_end: usize,
        has_cr: bool,
        shared_git: Option<FileInfo>,
        v05_sink: Option<&mut V05State>,
        intern: &mut Interner,
        seed: [u64; 2],
    ) -> bool {
        if self.done {
            return false;
        }
        let line = &diff[line_start..line_end];
        if line.starts_with("diff --git ") {
            self.flush_hunk(diff);
            if self.in_file {
                self.flush_file();
            }
            self.in_file = true;
            let info = if !has_cr {
                shared_git.unwrap_or_else(|| classify_file(&parse_git_b_path(line), self.fs).0)
            } else {
                classify_file(&parse_git_b_path(line), self.fs).0
            };
            (self.cur_role, self.cur_lang) = (info.role, info.lang);
            return false;
        }
        if !self.in_file || is_s4_skip_header(line) {
            return false;
        }
        if line.starts_with("@@") {
            self.flush_hunk(diff);
            (self.in_hunk, self.cur_start_c) = (true, parse_hunk_start_c(line));
            return false;
        }
        if !self.in_hunk || line.is_empty() {
            return false;
        }
        self.seen_lines += 1;
        if self.seen_lines > MAX_S4_DIFF_LINES {
            self.done = true;
            return false;
        }
        // P0 fix: guard byte-1 slice on ASCII hunk prefix (` `, `+`, `-`); preserve length flag (T2).
        let pfx = line.as_bytes()[0];
        if !matches!(pfx, b' ' | b'+' | b'-') {
            if line.len() - 1 > MAX_S4_LINE_BYTES {
                self.trunc |= TRUNC_LINE_BYTES;
            }
            return false;
        }
        let body_start = line_start + 1;
        let raw_body = &diff[body_start..line_end];
        let body = if raw_body.len() > MAX_S4_LINE_BYTES {
            self.trunc |= TRUNC_LINE_BYTES;
            truncate_utf8(raw_body, MAX_S4_LINE_BYTES)
        } else {
            raw_body
        };
        let need_rec = match pfx {
            b' ' => {
                self.ctx_ids.len() < 48 || self.pre_ids.len() < 128 || self.post_ids.len() < 128
            }
            b'+' => self.add_ids.len() < 64 || self.post_ids.len() < 128,
            b'-' => self.del_ids.len() < 64 || self.pre_ids.len() < 128,
            _ => false,
        };
        let mut chg_rec = None;
        if need_rec {
            let rid = self.hunk_lines.len() as u16;
            self.hunk_lines.push(HunkLineRec {
                start: body_start as u32,
                end: (body_start + body.len()) as u32,
                atom_off: 0,
                atom_len: 0,
                flags: 0,
                tokenized: false,
                dq0: 0,
                dq1: 0,
                dq5: 0,
                lflags: 0,
                dq2: 0,
                dq3: 0,
                dq4: 0,
            });
            match pfx {
                b' ' => {
                    if self.ctx_ids.len() < 48 {
                        self.ctx_ids.push(rid);
                    }
                    if self.pre_ids.len() < 128 {
                        self.pre_ids.push(rid);
                    }
                    if self.post_ids.len() < 128 {
                        self.post_ids.push(rid);
                    }
                }
                b'+' => {
                    if self.add_ids.len() < 64 {
                        self.add_ids.push(rid);
                        chg_rec = Some(usize::from(rid));
                    }
                    if self.post_ids.len() < 128 {
                        self.post_ids.push(rid);
                    }
                }
                b'-' => {
                    if self.del_ids.len() < 64 {
                        self.del_ids.push(rid);
                        chg_rec = Some(usize::from(rid));
                    }
                    if self.pre_ids.len() < 128 {
                        self.pre_ids.push(rid);
                    }
                }
                _ => {}
            }
        }
        if pfx == b'+' || pfx == b'-' {
            let is_add = pfx == b'+';
            if is_add {
                self.h_la += 1;
            } else {
                self.h_ld += 1;
            }
            let fused = v05_sink.is_some() && !has_cr && self.cur_role == FileRole::ProdJava;
            self.record_changed_line(
                is_add,
                body,
                trim_s4(body),
                chg_rec,
                if fused { v05_sink } else { None },
                intern,
                seed,
            );
            return fused;
        }
        false
    }

    #[cold]
    pub(crate) fn finalize(&mut self, diff: &str) -> ([i16; 28], [i16; 28], [i16; 36], u8) {
        self.flush_hunk(diff);
        if self.in_file {
            self.flush_file();
        }
        let mut s15 = [0i16; 28];
        s15[0..8].copy_from_slice(&self.ex[0].finalize_q10(&mut self.rle_p0, &mut self.rle_n0));
        s15[8..16].copy_from_slice(&self.ex[1].finalize_q10(&mut self.rle_tp, &mut self.rle_tn));
        s15[16..24].copy_from_slice(&self.ex[2].finalize_q10(&mut self.rle_tp, &mut self.rle_tn));
        rle_counts_into(&mut self.ex_test_p_raw, &mut self.rle_tp);
        rle_counts_into(&mut self.ex_test_n_raw, &mut self.rle_tn);
        let (mut xpp, mut epp, mut etp, mut xnet): (u128, u128, u128, i128) = (0, 0, 0, 0);
        let (mut i_pn, mut i_tp, mut i_tn) = (0usize, 0usize, 0usize);
        for &(h, cp) in &self.rle_p0 {
            let c128 = u128::from(cp);
            epp += c128 * c128;
            let (cn, tp, tn) = (
                lookup_sorted(&self.rle_n0, &mut i_pn, h),
                lookup_sorted(&self.rle_tp, &mut i_tp, h),
                lookup_sorted(&self.rle_tn, &mut i_tn, h),
            );
            xpp += c128 * u128::from(tp);
            xnet += (i128::from(cp) - i128::from(cn)) * (i128::from(tp) - i128::from(tn));
        }
        for &(_, tp) in &self.rle_tp {
            etp += u128::from(tp) * u128::from(tp);
        }
        let cos_pp = if epp > 0 && etp > 0 {
            isqrt_ratio_q10(xpp, epp.saturating_mul(etp)).min(1024)
        } else {
            0
        };
        let uncov = if self.has_test_pos {
            u128::from(self.ex[0].e_add_wf).saturating_sub(xpp)
        } else {
            u128::from(self.ex[0].e_add_wf)
        };
        s15[24..28].copy_from_slice(&[
            log1p_u128_q10(xpp),
            log1p_u128_q10(xnet.max(0) as u128),
            cos_pp,
            log1p_u128_q10(uncov),
        ]);

        let mut lo28 = [0i16; 28];
        lo28[0] = log1p_u128_q10(self.ex[0].ext_area);
        lo28[1] = log1p_u128_q10(self.ex[1].ext_area);
        lo28[2] = log1p_u128_q10(self.ex[2].ext_area);
        lo28[3] = log1p_u128_q10(self.ex_guard.ext_area);
        lo28[4..12].copy_from_slice(&finalize_gram_graph(
            &self.file_prod_ids,
            self.file_prod_used,
        ));
        lo28[12..28].copy_from_slice(&[
            slog1p_i64_q10(self.cf_dq[0]),
            slog1p_i64_q10(self.cf_dq[1]),
            slog1p_i64_q10(self.cf_dq[2]),
            slog1p_i64_q10(self.cf_dq[3]),
            slog1p_i64_q10(self.cf_dq[4]),
            slog1p_i64_q10(self.cf_dq[5]),
            slog1p_u64_q10(self.cf_trop_sum),
            slog1p_u64_q10(self.cf_trop_max),
            slog1p_u64_q10(self.cf_dyck_lock),
            slog1p_i64_q10(self.cf_swallow_delta),
            slog1p_u64_q10(self.cf_fin_del),
            slog1p_i64_q10(self.cf_ung_deref_delta),
            slog1p_i64_q10(self.cf_todo_delta),
            slog1p_u64_q10(self.cf_orphan),
            if self.cf_swallow_delta > 0 || self.cf_orphan > 0 {
                1024
            } else {
                0
            },
            slog1p_u64_q10(self.tot_hunks),
        ]);
        let mut hi36 = [0i16; 36];
        hi36[0..11].copy_from_slice(&[
            slog1p_half_q10(self.levy_ij_sum),
            slog1p_half_q10(self.levy_jk_sum),
            slog1p_half_q10(self.levy_ki_sum),
            slog1p_half_u64_q10(self.levy_ij_max),
            slog1p_half_u64_q10(self.levy_neg_max),
            slog1p_u64_q10(self.levy_neg_cnt),
            log1p_q12_to_q10(self.riesz_tot_q12.min(u128::from(u64::MAX)) as u64),
            log1p_q12_to_q10(self.riesz_max_q12.min(u128::from(u64::MAX)) as u64),
            log1p_q12_to_q10(if self.gap_cnt > 0 {
                div_round_q12(self.gap_sum, u128::from(self.gap_cnt))
            } else {
                0
            }),
            slog1p_u64_q10(self.gap_max),
            if self.min_start_c < 1_000_000 {
                slog1p_u64_q10(u64::from(self.min_start_c))
            } else {
                0
            },
        ]);
        for (dst, &v) in hi36[11..36].iter_mut().zip(&self.cls_bi_delta) {
            *dst = slog1p_i64_q10(v);
        }
        (s15, lo28, hi36, self.trunc)
    }
}
