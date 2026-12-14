//! Pure-integer (`Q10 i16`) Pillar A structural bonds and Pillar C Atom256 sequence extractor.

use std::cmp::Ordering;

use crate::diff::{
    classify_file, line_indent_depth, parse_git_b_path, parse_hunk_counts, step_hunk_polarity,
    truncate_utf8, update_brace_depth,
};
use crate::intern::{BitSet, ClassMap, Interner, U32Set, U64CountMap, split_camel_ranges};
use crate::math::{
    LF_HAS_LOWER_T, LN2_Q16, clamp_i16, entropy_h1_h2_q10, fnv64_mix, fnv64_pair_lower, jsd_l1_q10,
    log1p_count_q12, ratio_q10, shannon_entropy_q12, slog1p_i64_q10, slog1p_u64_q10,
};
use crate::tables::{
    FeatureSet, FileInfo, FileRole, LangId, char_literal_end, is_comment_line, is_import_line,
    line_is_sig, op_atom_1b, op_atom_2b,
};

pub const VALENCE_BONDS_DIM: usize = 16;
pub const VALENCE_ATOMC_DIM: usize = 16;
pub const VALENCE_NOVEL_DIM: usize = VALENCE_BONDS_DIM + VALENCE_ATOMC_DIM;
pub const MAX_DIFF_SCAN_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_TOTAL_SCAN_LINES: u32 = 32_768;
pub const MAX_VALENCE_DIFF_LINES: u32 = 4_000;
pub const MAX_LINE_BYTES: usize = 4_096;
pub const MAX_PROD_FILES_TRACKED: usize = 48;
pub const MAX_DISTINCT_KEYS: usize = 16_384;
pub const MAX_SEQ_TOKENS: usize = 2_048;
pub const ATOM_FILE_BOUNDARY: u8 = 254;
pub const ATOM_HUNK_BOUNDARY: u8 = 255;

pub const TRUNC_DIFF_BYTES: u8 = 1 << 0;
pub const TRUNC_TOTAL_LINES: u8 = 1 << 1;
pub const TRUNC_CHANGED_LINES: u8 = 1 << 2;
pub const TRUNC_LINE_BYTES: u8 = 1 << 3;
pub const TRUNC_DISTINCT_KEYS: u8 = 1 << 4;
pub const TRUNC_PROD_FILES: u8 = 1 << 5;
pub const TRUNC_ATOM_SEQ: u8 = 1 << 6;

const MAX_ARITY_STACK: usize = 64;
const MAX_HUNK_CALL_MULTISET: usize = 64;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomPolarity {
    Context = 0,
    Added = 1,
    Deleted = 2,
    Header = 3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomToken(pub u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomMeta {
    pub d_ind: u8,
    pub d_ctrl: u8,
    pub role: u8,
    pub has_guard: bool,
    pub next_eq: bool,
    pub next_lparen: bool,
}

impl AtomToken {
    #[inline]
    pub const fn pack(aid: u8, pol: AtomPolarity, m: AtomMeta) -> Self {
        let shell = ((m.d_ind & 0x0F) as u32) | (((m.d_ctrl & 0x0F) as u32) << 4);
        let flags = ((m.role & 0x07) as u32)
            | (if m.has_guard { 8 } else { 0 })
            | (if m.next_eq { 16 } else { 0 })
            | (if m.next_lparen { 32 } else { 0 });
        Self((aid as u32) | ((pol as u32) << 8) | (shell << 16) | (flags << 24))
    }
    #[inline]
    pub const fn atom_id(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
    #[inline]
    pub const fn polarity(self) -> u8 {
        ((self.0 >> 8) & 0x03) as u8
    }
    #[inline]
    pub const fn shell_byte(self) -> u8 {
        ((self.0 >> 16) & 0xFF) as u8
    }
    #[inline]
    pub const fn flags(self) -> u8 {
        ((self.0 >> 24) & 0x3F) as u8
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValenceExtraction {
    pub novel_q10: [i16; VALENCE_NOVEL_DIM],
    pub atom_seq: Vec<AtomToken>,
    pub code_subwords: Vec<(u64, u16)>,
    pub path_subwords: Vec<(u64, u16)>,
    pub tot_atom_add: u32,
    pub tot_atom_del: u32,
    pub tot_atom_ctx: u32,
    pub files_seen: u32,
    pub hunks_seen: u32,
    pub truncated_flags: u8,
}

impl ValenceExtraction {
    pub const fn is_truncated(&self) -> bool {
        self.truncated_flags != 0
    }
    pub const fn is_feature_truncated(&self) -> bool {
        (self.truncated_flags & !TRUNC_ATOM_SEQ) != 0
    }
}

fn scan_quoted(b: &[u8], i: usize) -> (u8, usize) {
    let (c, mut j) = (b[i], i + 1);
    while j < b.len() && b[j] != c {
        j += 1 + usize::from(b[j] == b'\\' && j + 1 < b.len());
    }
    let aid = match (c, j.saturating_sub(i + 1)) {
        (b'\'', _) => 109,
        (_, 0) => 107,
        (_, 1..=12) => 108,
        _ => 112,
    };
    (aid, (j + 1).min(b.len()))
}

pub(crate) fn scan_quoted_atom_for_lang(
    b: &[u8],
    i: usize,
    lang: LangId,
    fs: FeatureSet,
) -> Option<(u8, usize)> {
    let c = b[i];
    if fs == FeatureSet::V10 {
        return (c == b'"' || c == b'\'').then(|| scan_quoted(b, i));
    }
    if c == b'"' || c == b'`' || (c == b'\'' && matches!(lang, LangId::Python | LangId::TsJs)) {
        return Some(scan_quoted(b, i));
    }
    if c == b'\'' {
        return char_literal_end(b, i).map(|e| (109, e));
    }
    None
}

#[inline]
pub(crate) fn scan_op_atom_for_lang(
    b: &[u8],
    i: usize,
    lang: LangId,
    fs: FeatureSet,
) -> (u8, bool, bool, usize) {
    let (c, nb) = (b[i], b.get(i + 1).copied());
    if fs == FeatureSet::V11 && lang != LangId::Java {
        if lang == LangId::TsJs && c == b'?' && nb == Some(b'.') {
            return (92, true, true, i + 2);
        }
        if lang == LangId::TsJs && c == b'?' && nb == Some(b'?') {
            return (92, false, true, i + 2);
        }
        if lang == LangId::Go && c == b':' && nb == Some(b'=') {
            return (81, false, false, i + 2);
        }
        if matches!(lang, LangId::Rust | LangId::TsJs) && c == b'=' && nb == Some(b'>') {
            return (71, false, false, i + 2);
        }
    }
    let two = nb.is_some_and(|n| {
        (n == b'=' && matches!(c, b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/'))
            || (n == c && matches!(c, b'&' | b'|' | b'+' | b'-' | b'<' | b'>' | b':'))
            || (c == b'-' && n == b'>')
    });
    if two {
        return (
            op_atom_2b(c, nb.unwrap_or(0)).unwrap_or(106),
            false,
            false,
            i + 2,
        );
    }
    (
        op_atom_1b(c),
        c == b'.',
        fs == FeatureSet::V11 && lang == LangId::Rust && c == b'?',
        i + 1,
    )
}

fn precompute_paren_commas_into(b: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.resize(b.len(), 0);
    let (mut st, mut sp) = ([(0usize, 0u32); MAX_ARITY_STACK], 0usize);
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' if sp < MAX_ARITY_STACK => {
                st[sp] = (i, 0);
                sp += 1;
            }
            b',' if sp > 0 => st[sp - 1].1 = st[sp - 1].1.saturating_add(1),
            b')' if sp > 0 => {
                sp -= 1;
                out[st[sp].0] = st[sp].1;
            }
            _ => {}
        }
    }
    for &(idx, cnt) in &st[..sp] {
        out[idx] = cnt;
    }
}

fn scan_escaped_q(b: &[u8], s: usize, q: u8) -> Option<usize> {
    let mut j = s + 1;
    while j < b.len() {
        match b[j] {
            b'\\' => j = j.saturating_add(2),
            b'\n' | b'\r' => return None,
            c if c == q => return Some(j + 1),
            _ => j += 1,
        }
    }
    None
}

fn generic_angle_end(b: &[u8], s: usize) -> Option<usize> {
    if s == 0
        || b.get(s) != Some(&b'<')
        || !(b[s - 1].is_ascii_alphanumeric() || matches!(b[s - 1], b'_' | b':'))
    {
        return None;
    }
    if matches!(b.get(s + 1), Some(b'<' | b'=' | b'-')) {
        return None;
    }
    let (mut d, mut sub, mut j) = (1u32, 0u32, s + 1);
    while j < b.len() {
        match b[j] {
            b';' | b'{' | b'}' | b')' if sub == 0 => return None,
            b'(' | b'[' => sub += 1,
            b')' | b']' => sub = sub.saturating_sub(1),
            b'<' if sub == 0 => {
                if b.get(j + 1) == Some(&b'=') {
                    return None;
                }
                d += 1;
            }
            b'>' if sub == 0 && !(j > 0 && b[j - 1] == b'-') => {
                d -= 1;
                if d == 0 {
                    let mut k = j + 1;
                    while k < b.len() && matches!(b[k], b' ' | b'\t') {
                        k += 1;
                    }
                    let ok = match b.get(k) {
                        None => true,
                        Some(&nx) => {
                            matches!(
                                nx,
                                b'(' | b','
                                    | b')'
                                    | b'['
                                    | b']'
                                    | b'{'
                                    | b'}'
                                    | b';'
                                    | b':'
                                    | b'>'
                                    | b'='
                                    | b'*'
                                    | b'&'
                                    | b'.'
                                    | b'?'
                            ) || nx.is_ascii_alphabetic()
                                || nx == b'_'
                        }
                    };
                    return ok.then_some(j + 1);
                }
            }
            _ => {}
        }
        j += 1;
    }
    None
}

#[cold]
#[allow(clippy::too_many_lines)]
fn precompute_paren_arity_into(b: &[u8], lang: LangId, out: &mut Vec<Option<u32>>) {
    out.clear();
    if !b.contains(&b'(') {
        return;
    }
    out.resize(b.len(), None);
    #[derive(Clone, Copy, Default)]
    struct F {
        open: usize,
        kind: u8,
        done: u32,
        cur: bool,
        ok: bool,
    }
    let (mut st, mut sp, mut i) = ([F::default(); MAX_ARITY_STACK], 0usize, 0usize);
    let mark = |st: &mut [F], sp: usize| {
        if sp > 0 {
            st[sp - 1].cur = true;
        }
    };
    while i < b.len() {
        let c = b[i];
        if (c == b'/' && b.get(i + 1) == Some(&b'/')) || (c == b'#' && lang == LangId::Python) {
            break;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut j = i + 2;
            while j + 1 < b.len() && !(b[j] == b'*' && b[j + 1] == b'/') {
                j += 1;
            }
            if j + 1 >= b.len() {
                break;
            }
            i = j + 2;
            continue;
        }
        if c == b'"' || c == b'`' || (c == b'\'' && matches!(lang, LangId::Python | LangId::TsJs)) {
            mark(&mut st, sp);
            let Some(nx) = scan_escaped_q(b, i, c) else {
                break;
            };
            i = nx;
            continue;
        }
        if c == b'\'' {
            mark(&mut st, sp);
            i = char_literal_end(b, i).unwrap_or(i + 1);
            continue;
        }
        if c == b'<'
            && matches!(
                lang,
                LangId::Rust | LangId::Java | LangId::TsJs | LangId::CCpp
            )
            && let Some(nx) = generic_angle_end(b, i)
        {
            mark(&mut st, sp);
            i = nx;
            continue;
        }
        match c {
            b'(' | b'[' | b'{' => {
                mark(&mut st, sp);
                if sp < MAX_ARITY_STACK {
                    st[sp] = F {
                        open: i,
                        kind: c,
                        done: 0,
                        cur: false,
                        ok: true,
                    };
                    sp += 1;
                } else {
                    for f in &mut st[..sp] {
                        f.ok = false;
                    }
                }
            }
            b')' | b']' | b'}' => {
                let want = match c {
                    b')' => b'(',
                    b']' => b'[',
                    _ => b'{',
                };
                if sp > 0 {
                    sp -= 1;
                    let f = st[sp];
                    if f.kind == want {
                        if f.kind == b'(' && f.ok {
                            out[f.open] = Some(f.done.saturating_add(u32::from(f.cur)));
                        }
                    } else {
                        for x in &mut st[..sp] {
                            x.ok = false;
                        }
                    }
                }
            }
            b',' if sp > 0 => {
                let top = &mut st[sp - 1];
                if top.kind == b'(' {
                    if top.cur {
                        top.done = top.done.saturating_add(1);
                        top.cur = false;
                    } else {
                        top.ok = false;
                    }
                } else {
                    top.cur = true;
                }
            }
            b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => mark(&mut st, sp),
        }
        i += 1;
    }
}

#[derive(Clone, Copy)]
struct FileSpan {
    first: i32,
    multi: bool,
}
impl FileSpan {
    const EMPTY: Self = Self {
        first: -1,
        multi: false,
    };
    #[inline]
    fn record(&mut self, fi: i32, cnt: &mut usize, trunc: &mut u8) {
        if self.first == -1 {
            if *cnt < MAX_DISTINCT_KEYS {
                *self = Self {
                    first: fi,
                    multi: false,
                };
                *cnt += 1;
            } else {
                *trunc |= TRUNC_DISTINCT_KEYS;
            }
        } else if self.first != fi {
            self.multi = true;
        }
    }
}

#[derive(Default)]
struct CallVecV10 {
    vals: Vec<u32>,
    touched: Vec<u32>,
}
impl CallVecV10 {
    fn clear(&mut self) {
        for &c in &self.touched {
            self.vals[c as usize] = 0;
        }
        self.touched.clear();
    }
    fn mark(&mut self, cls: u32, ar: u32, trunc: &mut u8) {
        let i = cls as usize;
        if i >= self.vals.len() {
            self.vals.resize((i + 1).next_power_of_two().max(64), 0);
        }
        let v = self.vals[i];
        if v == 0 {
            if self.touched.len() < MAX_DISTINCT_KEYS {
                self.vals[i] = ar;
                self.touched.push(cls);
            } else {
                *trunc |= TRUNC_DISTINCT_KEYS;
            }
        } else if ar > v {
            self.vals[i] = ar;
        }
    }
}

#[derive(Default)]
struct CallVecV11 {
    slots: Vec<u32>,
    touched: Vec<u32>,
    vecs: Vec<Vec<u32>>,
}
impl CallVecV11 {
    fn clear(&mut self) {
        for &c in &self.touched {
            self.slots[c as usize] = 0;
        }
        self.touched.clear();
        for v in &mut self.vecs {
            v.clear();
        }
    }
    fn mark(&mut self, cls: u32, ar: u32, trunc: &mut u8) {
        let i = cls as usize;
        if i >= self.slots.len() {
            self.slots.resize((i + 1).next_power_of_two().max(64), 0);
        }
        let s = self.slots[i];
        if s == 0 {
            if self.touched.len() >= MAX_DISTINCT_KEYS {
                *trunc |= TRUNC_DISTINCT_KEYS;
                return;
            }
            let idx = self.touched.len();
            if idx == self.vecs.len() {
                self.vecs.push(Vec::new());
            }
            self.vecs[idx].push(ar);
            self.slots[i] = (idx as u32) + 1;
            self.touched.push(cls);
        } else {
            let v = &mut self.vecs[(s - 1) as usize];
            if v.len() < MAX_HUNK_CALL_MULTISET {
                v.push(ar);
            }
        }
    }
}

#[derive(Default)]
struct HunkCallState {
    v10: [CallVecV10; 2], // 0 = add, 1 = del
    v11: [CallVecV11; 2],
    rem: [Vec<u32>; 2],
}

impl HunkCallState {
    fn clear(&mut self) {
        for s in &mut self.v10 {
            s.clear();
        }
        for s in &mut self.v11 {
            s.clear();
        }
    }
    fn heap_bytes(&self) -> usize {
        self.v10
            .iter()
            .map(|s| (s.vals.capacity() + s.touched.capacity()) * 4)
            .sum::<usize>()
            + self
                .v11
                .iter()
                .map(|s| {
                    (s.slots.capacity() + s.touched.capacity()) * 4
                        + s.vecs.iter().map(|v| v.capacity() * 4).sum::<usize>()
                })
                .sum::<usize>()
            + (self.rem[0].capacity() + self.rem[1].capacity()) * 4
    }
    fn flush(&mut self, fs: FeatureSet, sum: &mut u64, cnt: &mut u64, max_j: &mut u32) {
        if fs == FeatureSet::V10 {
            for &c in &self.v10[1].touched {
                let da = self.v10[1].vals[c as usize];
                let aa = self.v10[0].vals.get(c as usize).copied().unwrap_or(0);
                if aa != 0 {
                    let d = aa.abs_diff(da);
                    if d > 0 {
                        *sum = sum.saturating_add(u64::from(d));
                        *cnt = cnt.saturating_add(1);
                        *max_j = (*max_j).max(d);
                    }
                }
            }
            self.v10[0].clear();
            self.v10[1].clear();
            return;
        }
        let [add, del] = &mut self.v11;
        for &c in &del.touched {
            let aslot = add.slots.get(c as usize).copied().unwrap_or(0);
            if aslot == 0 {
                continue;
            }
            let dvec = &mut del.vecs[(del.slots[c as usize] - 1) as usize];
            let avec = &mut add.vecs[(aslot - 1) as usize];
            dvec.sort_unstable();
            avec.sort_unstable();
            self.rem[1].clear();
            self.rem[0].clear();
            let (mut i, mut j) = (0usize, 0usize);
            while i < dvec.len() && j < avec.len() {
                match dvec[i].cmp(&avec[j]) {
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => {
                        self.rem[1].push(dvec[i]);
                        i += 1;
                    }
                    Ordering::Greater => {
                        self.rem[0].push(avec[j]);
                        j += 1;
                    }
                }
            }
            self.rem[1].extend_from_slice(&dvec[i..]);
            self.rem[0].extend_from_slice(&avec[j..]);
            for (&da, &aa) in self.rem[1].iter().zip(&self.rem[0]) {
                let d = aa.abs_diff(da);
                if d > 0 {
                    *sum = sum.saturating_add(u64::from(d));
                    *cnt = cnt.saturating_add(1);
                    *max_j = (*max_j).max(d);
                }
            }
        }
        add.clear();
        del.clear();
    }
}

#[derive(Default)]
struct BondState {
    s_add: BitSet,
    s_del: BitSet,
    s_ctx: BitSet,
    def_add: BitSet,
    def_del: BitSet,
    sig_mut: BitSet,
    xfile_call: BitSet,
    f_add: BitSet,
    f_del: BitSet,
    f_ctx: BitSet,
    ident_add_freq: Vec<u32>,
    ident_add_cnt: usize,
    file_add_cnt: Vec<u32>,
    file_add_k: usize,
    file_del_cnt: Vec<u32>,
    file_del_k: usize,
    sig_owner: Vec<i32>,
    sig_owner_k: usize,
    sig_files: Vec<FileSpan>,
    sig_files_k: usize,
    call_files: Vec<FileSpan>,
    call_files_k: usize,
    per_add: Vec<BitSet>,
    per_del: Vec<BitSet>,
    per_ctx: Vec<BitSet>,
    per_used: usize,
    hunk_calls: HunkCallState,
    arity_sum: u64,
    arity_cnt: u64,
    arity_max: u32,
    ret_throw_delta: i64,
    scratch: Vec<(u64, u32)>,
}

impl BondState {
    #[cold]
    fn reset(&mut self, prev_cls: usize) {
        for b in [
            &mut self.s_add,
            &mut self.s_del,
            &mut self.s_ctx,
            &mut self.def_add,
            &mut self.def_del,
            &mut self.sig_mut,
            &mut self.xfile_call,
            &mut self.f_add,
            &mut self.f_del,
            &mut self.f_ctx,
        ] {
            b.clear();
        }
        let n = prev_cls.max(1);
        let z = |v: &mut Vec<u32>| {
            let k = n.min(v.len());
            v[..k].fill(0);
        };
        z(&mut self.ident_add_freq);
        z(&mut self.file_add_cnt);
        z(&mut self.file_del_cnt);
        let k = n.min(self.sig_owner.len());
        self.sig_owner[..k].fill(-1);
        let k = n.min(self.sig_files.len());
        self.sig_files[..k].fill(FileSpan::EMPTY);
        let k = n.min(self.call_files.len());
        self.call_files[..k].fill(FileSpan::EMPTY);
        for i in 0..self.per_used {
            self.per_add[i].clear();
            self.per_del[i].clear();
            self.per_ctx[i].clear();
        }
        self.hunk_calls.clear();
        (
            self.ident_add_cnt,
            self.file_add_k,
            self.file_del_k,
            self.sig_owner_k,
            self.sig_files_k,
            self.call_files_k,
            self.per_used,
            self.arity_sum,
            self.arity_cnt,
            self.arity_max,
            self.ret_throw_delta,
        ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    fn heap_bytes(&self) -> usize {
        let bs = |b: &BitSet| b.heap_bytes();
        bs(&self.s_add)
            + bs(&self.s_del)
            + bs(&self.s_ctx)
            + bs(&self.def_add)
            + bs(&self.def_del)
            + bs(&self.sig_mut)
            + bs(&self.xfile_call)
            + bs(&self.f_add)
            + bs(&self.f_del)
            + bs(&self.f_ctx)
            + self
                .per_add
                .iter()
                .chain(&self.per_del)
                .chain(&self.per_ctx)
                .map(bs)
                .sum::<usize>()
            + (self.ident_add_freq.capacity()
                + self.file_add_cnt.capacity()
                + self.file_del_cnt.capacity()
                + self.sig_owner.capacity())
                * 4
            + (self.sig_files.capacity() + self.call_files.capacity())
                * std::mem::size_of::<FileSpan>()
            + self.hunk_calls.heap_bytes()
            + self.scratch.capacity() * 16
    }

    #[cold]
    fn push_prod_file(&mut self, mix_cls: &ClassMap, trunc: &mut u8) {
        let mut bump_file_cnt = |src: &BitSet, dst: &mut Vec<u32>, kcnt: &mut usize| {
            let need = src.len() as usize;
            if *kcnt + need <= MAX_DISTINCT_KEYS {
                src.iter_ones(|c| {
                    let i = c as usize;
                    if i >= dst.len() {
                        dst.resize((i + 1).next_power_of_two().max(64), 0);
                    }
                    if dst[i] == 0 {
                        *kcnt += 1;
                    }
                    dst[i] = dst[i].saturating_add(1);
                });
            } else {
                self.scratch.clear();
                src.iter_ones(|c| self.scratch.push((mix_cls.key(c), c)));
                crate::intern::heapsort_by_u64(&mut self.scratch, |e| e.0);
                for &(_, c) in &self.scratch {
                    let i = c as usize;
                    if i >= dst.len() {
                        dst.resize((i + 1).next_power_of_two().max(64), 0);
                    }
                    if dst[i] > 0 {
                        dst[i] = dst[i].saturating_add(1);
                    } else if *kcnt < MAX_DISTINCT_KEYS {
                        dst[i] = 1;
                        *kcnt += 1;
                    } else {
                        *trunc |= TRUNC_DISTINCT_KEYS;
                    }
                }
            }
        };
        bump_file_cnt(&self.f_add, &mut self.file_add_cnt, &mut self.file_add_k);
        bump_file_cnt(&self.f_del, &mut self.file_del_cnt, &mut self.file_del_k);
        let idx = self.per_used;
        if idx == self.per_add.len() {
            self.per_add.push(BitSet::default());
            self.per_del.push(BitSet::default());
            self.per_ctx.push(BitSet::default());
        }
        self.per_add[idx].copy_from(&self.f_add);
        self.per_del[idx].copy_from(&self.f_del);
        self.per_ctx[idx].copy_from(&self.f_ctx);
        self.f_add.clear();
        self.f_del.clear();
        self.f_ctx.clear();
        self.per_used += 1;
    }

    #[cold]
    fn finalize_q10(&self, fs: FeatureSet) -> [i16; VALENCE_BONDS_DIM] {
        let orphan_del_ctx = self.s_del.diff_inter_count(&self.s_add, &self.s_ctx);
        let orphan_lhs_del = self.def_del.diff_inter_count(&self.def_add, &self.s_ctx);
        let mut unused_add_def = 0u64;
        self.def_add.iter_ones(|c| {
            if !self.s_del.contains(c)
                && self.ident_add_freq.get(c as usize).copied().unwrap_or(0) <= 1
                && !self.s_ctx.contains(c)
            {
                unused_add_def += 1;
            }
        });
        let (mut orphan_xfile, nf) = (0u64, self.per_used);
        if nf >= 2 {
            let mw = self.per_del[..nf]
                .iter()
                .map(|b| b.words().len())
                .max()
                .unwrap_or(0);
            for w in 0..mw {
                let (mut any_ac, mut two_ac) = (0u64, 0u64);
                for f in 0..nf {
                    let ac = self.per_add[f].words().get(w).copied().unwrap_or(0)
                        | self.per_ctx[f].words().get(w).copied().unwrap_or(0);
                    two_ac |= any_ac & ac;
                    any_ac |= ac;
                }
                if any_ac == 0 {
                    continue;
                }
                for f in 0..nf {
                    let da = self.per_del[f].words().get(w).copied().unwrap_or(0)
                        & !self.per_add[f].words().get(w).copied().unwrap_or(0);
                    if da == 0 {
                        continue;
                    }
                    let own = self.per_ctx[f].words().get(w).copied().unwrap_or(0);
                    orphan_xfile += u64::from((da & (two_ac | (any_ac & !own))).count_ones());
                }
            }
        }
        let xfile_add2 = self.file_add_cnt.iter().filter(|&&c| c >= 2).count() as u64;
        let xfile_del2 = self.file_del_cnt.iter().filter(|&&c| c >= 2).count() as u64;
        let add_only = self.s_add.diff_count(&self.s_del);
        let del_only = self.s_del.diff_count(&self.s_add);
        let (sym_diff, uni_cnt) = (add_only + del_only, u64::from(self.s_add.len()) + del_only);
        let sig_unmatched = if fs == FeatureSet::V10 {
            self.sig_mut.diff_count(&self.xfile_call)
        } else {
            let mut u = 0u64;
            self.sig_mut.iter_ones(|c| {
                let sf = self
                    .sig_files
                    .get(c as usize)
                    .copied()
                    .unwrap_or(FileSpan::EMPTY);
                let cf = self
                    .call_files
                    .get(c as usize)
                    .copied()
                    .unwrap_or(FileSpan::EMPTY);
                if !(sf.first >= 0
                    && cf.first >= 0
                    && (sf.multi || cf.multi || sf.first != cf.first))
                {
                    u += 1;
                }
            });
            u
        };
        let s_del_den = u64::from(self.s_del.len()) + 1;
        [
            slog1p_u64_q10(orphan_del_ctx),
            ratio_q10(orphan_del_ctx, s_del_den),
            slog1p_u64_q10(orphan_xfile),
            ratio_q10(orphan_xfile, s_del_den),
            slog1p_u64_q10(orphan_lhs_del),
            slog1p_u64_q10(unused_add_def),
            ratio_q10(unused_add_def, u64::from(self.def_add.len()) + 1),
            slog1p_u64_q10(self.arity_sum),
            slog1p_u64_q10(self.arity_cnt),
            clamp_i16(i64::from(self.arity_max) << 10),
            slog1p_u64_q10(sig_unmatched),
            slog1p_u64_q10(xfile_add2),
            slog1p_u64_q10(xfile_del2),
            slog1p_u64_q10(sym_diff),
            ratio_q10(sym_diff, uni_cnt + 1),
            slog1p_i64_q10(self.ret_throw_delta),
        ]
    }
}

struct PendingRing {
    buf: [u8; 512],
    len: usize,
    hist: [u32; 256],
    tot: u32,
    g4_w: u32,
    g4_c: u32,
    g4_tot: u32,
    g4: U32Set,
}
impl Default for PendingRing {
    fn default() -> Self {
        Self {
            buf: [0; 512],
            len: 0,
            hist: [0; 256],
            tot: 0,
            g4_w: 0,
            g4_c: 0,
            g4_tot: 0,
            g4: U32Set::default(),
        }
    }
}
impl PendingRing {
    fn reset(&mut self, est: usize) {
        (
            self.len,
            self.hist,
            self.tot,
            self.g4_w,
            self.g4_c,
            self.g4_tot,
        ) = (0, [0; 256], 0, 0, 0, 0);
        self.g4.reset(est);
    }
    #[inline(always)]
    fn push(&mut self, aid: u8, seed: [u64; 2], trunc: &mut u8) {
        self.buf[self.len] = aid;
        self.len += 1;
        if self.len == 512 {
            self.flush(seed, trunc);
        }
    }
    #[cold]
    fn flush(&mut self, seed: [u64; 2], trunc: &mut u8) {
        if self.len == 0 {
            return;
        }
        let sl = &self.buf[..self.len];
        for &a in sl {
            self.hist[usize::from(a)] = self.hist[usize::from(a)].saturating_add(1);
        }
        self.tot = self.tot.saturating_add(self.len as u32);
        self.g4.push_aids_batch(
            sl,
            &mut self.g4_w,
            &mut self.g4_c,
            &mut self.g4_tot,
            seed,
            MAX_DISTINCT_KEYS,
            trunc,
        );
        self.len = 0;
    }
}

pub(crate) struct NovelState {
    fs: FeatureSet,
    full_outputs: bool,
    pub(crate) cur_role: FileRole,
    pub(crate) cur_lang: LangId,
    cur_file_idx: i32,
    in_file: bool,
    pub(crate) in_hunk: bool,
    saw_git_header: bool,
    pub(crate) hunk_old_rem: u32,
    pub(crate) hunk_new_rem: u32,
    cur_ctrl: u8,
    pub(crate) total_lines: u32,
    pub(crate) seen_lines: u32,
    pub(crate) files_seen: u32,
    pub(crate) hunks_seen: u32,
    pub(crate) truncated_flags: u8,
    bonds: BondState,
    ring_add: PendingRing,
    ring_del: PendingRing,
    hist_ctx: [u32; 256],
    pub(crate) tot_add: u32,
    pub(crate) tot_del: u32,
    pub(crate) tot_ctx: u32,
    add_lines: U64CountMap,
    line_counts_tmp: Vec<u32>,
    atom_seq: Vec<AtomToken>,
    seq_len: u32,
    code_sw: U64CountMap,
    path_sw: U64CountMap,
    pub(crate) code_sw_ub: u32,
    pub(crate) path_sw_ub: u32,
    pub(crate) sw_overflow_possible: bool,
    paren_commas: Vec<u32>,
    paren_arity: Vec<Option<u32>>,
    paren_ready: bool,
}

impl Default for NovelState {
    fn default() -> Self {
        Self {
            fs: FeatureSet::V10,
            full_outputs: false,
            cur_role: FileRole::OtherCode,
            cur_lang: LangId::Other,
            cur_file_idx: -1,
            in_file: false,
            in_hunk: false,
            saw_git_header: false,
            hunk_old_rem: 0,
            hunk_new_rem: 0,
            cur_ctrl: 0,
            total_lines: 0,
            seen_lines: 0,
            files_seen: 0,
            hunks_seen: 0,
            truncated_flags: 0,
            bonds: BondState::default(),
            ring_add: PendingRing::default(),
            ring_del: PendingRing::default(),
            hist_ctx: [0; 256],
            tot_add: 0,
            tot_del: 0,
            tot_ctx: 0,
            add_lines: U64CountMap::default(),
            line_counts_tmp: Vec::new(),
            atom_seq: Vec::new(),
            seq_len: 0,
            code_sw: U64CountMap::default(),
            path_sw: U64CountMap::default(),
            code_sw_ub: 0,
            path_sw_ub: 0,
            sw_overflow_possible: false,
            paren_commas: Vec::new(),
            paren_arity: Vec::new(),
            paren_ready: false,
        }
    }
}

impl NovelState {
    #[cold]
    pub fn reset(&mut self, fs: FeatureSet, full_outputs: bool, prev_cls: usize, est_g4: usize) {
        (
            self.fs,
            self.full_outputs,
            self.cur_role,
            self.cur_lang,
            self.cur_file_idx,
        ) = (fs, full_outputs, FileRole::OtherCode, LangId::Other, -1);
        (
            self.in_file,
            self.in_hunk,
            self.saw_git_header,
            self.hunk_old_rem,
            self.hunk_new_rem,
            self.cur_ctrl,
        ) = (false, false, false, 0, 0, 0);
        (
            self.total_lines,
            self.seen_lines,
            self.files_seen,
            self.hunks_seen,
            self.truncated_flags,
        ) = (0, 0, 0, 0, 0);
        self.bonds.reset(prev_cls);
        self.ring_add.reset(est_g4);
        self.ring_del.reset(est_g4);
        (
            self.hist_ctx,
            self.tot_add,
            self.tot_del,
            self.tot_ctx,
            self.seq_len,
        ) = ([0; 256], 0, 0, 0, 0);
        self.add_lines.reset(256);
        self.atom_seq.clear();
        if full_outputs {
            self.code_sw.reset(est_g4 / 2);
            self.path_sw.reset(64);
        }
        (
            self.code_sw_ub,
            self.path_sw_ub,
            self.sw_overflow_possible,
            self.paren_ready,
        ) = (0, 0, false, false);
    }

    pub fn heap_bytes(&self) -> usize {
        self.bonds.heap_bytes()
            + self.ring_add.g4.heap_bytes()
            + self.ring_del.g4.heap_bytes()
            + self.add_lines.heap_bytes()
            + self.code_sw.heap_bytes()
            + self.path_sw.heap_bytes()
            + (self.atom_seq.capacity()
                + self.line_counts_tmp.capacity()
                + self.paren_commas.capacity())
                * 4
            + self.paren_arity.capacity() * std::mem::size_of::<Option<u32>>()
    }

    #[inline(always)]
    pub(crate) fn bump_ret_throw(&mut self, d: i64) {
        self.bonds.ret_throw_delta = self.bonds.ret_throw_delta.saturating_add(d);
    }
    #[inline(always)]
    pub(crate) fn bump_seq_len_batch(&mut self, n: u32) {
        self.seq_len = self.seq_len.saturating_add(n);
        if self.seq_len as usize > MAX_SEQ_TOKENS {
            self.truncated_flags |= TRUNC_ATOM_SEQ;
        }
    }

    #[inline(always)]
    pub(crate) fn push_atom_stream(&mut self, aid: u8, pol: AtomPolarity, seed: [u64; 2]) {
        match pol {
            AtomPolarity::Added => self.ring_add.push(aid, seed, &mut self.truncated_flags),
            AtomPolarity::Deleted => self.ring_del.push(aid, seed, &mut self.truncated_flags),
            AtomPolarity::Context | AtomPolarity::Header => {
                self.hist_ctx[usize::from(aid)] = self.hist_ctx[usize::from(aid)].saturating_add(1);
                self.tot_ctx = self.tot_ctx.saturating_add(1);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn push_seq(&mut self, aid: u8, pol: AtomPolarity, meta: AtomMeta) {
        if self.atom_seq.len() < MAX_SEQ_TOKENS {
            self.atom_seq.push(AtomToken::pack(aid, pol, meta));
        } else {
            self.truncated_flags |= TRUNC_ATOM_SEQ;
        }
        self.seq_len = self.seq_len.saturating_add(1);
    }

    fn push_boundary(&mut self, aid: u8) {
        if self.full_outputs {
            self.push_seq(
                aid,
                AtomPolarity::Header,
                AtomMeta {
                    role: self.cur_role as u8,
                    ..AtomMeta::default()
                },
            );
        } else {
            self.bump_seq_len_batch(1);
        }
    }

    fn flush_hunk(&mut self) {
        self.bonds.hunk_calls.flush(
            self.fs,
            &mut self.bonds.arity_sum,
            &mut self.bonds.arity_cnt,
            &mut self.bonds.arity_max,
        );
        self.cur_ctrl = 0;
    }

    #[cold]
    fn flush_file(&mut self, mix_cls: &ClassMap) {
        self.flush_hunk();
        if !self.in_file {
            return;
        }
        self.in_file = false;
        if self.cur_role == FileRole::ProdJava && self.bonds.per_used < MAX_PROD_FILES_TRACKED {
            self.bonds
                .push_prod_file(mix_cls, &mut self.truncated_flags);
            return;
        }
        if self.cur_role == FileRole::ProdJava {
            self.truncated_flags |= TRUNC_PROD_FILES;
        }
        self.bonds.f_add.clear();
        self.bonds.f_del.clear();
        self.bonds.f_ctx.clear();
    }

    #[cold]
    fn open_file(
        &mut self,
        path: &str,
        shared_info: Option<FileInfo>,
        mix_cls: &ClassMap,
        path_ranges: &mut Vec<(u16, u16)>,
        seed: [u64; 2],
    ) {
        self.flush_file(mix_cls);
        self.in_file = true;
        self.cur_file_idx = self.cur_file_idx.saturating_add(1);
        self.files_seen = self.files_seen.saturating_add(1);
        let info = shared_info.unwrap_or_else(|| classify_file(path, self.fs).0);
        (self.cur_role, self.cur_lang) = (info.role, info.lang);
        let mut it = path.split('/').peekable();
        while let Some(seg) = it.next() {
            let trimmed = if it.peek().is_none() {
                seg.rsplit_once('.').map_or(seg, |(s, _)| s)
            } else {
                seg
            };
            split_camel_ranges(trimmed.as_bytes(), path_ranges);
            if self.full_outputs {
                for &(s, e) in path_ranges.iter() {
                    if e - s < 2 {
                        continue;
                    }
                    let h = fnv64_pair_lower(
                        b"pw",
                        &trimmed.as_bytes()[usize::from(s)..usize::from(e)],
                    );
                    if self.path_sw.bump_capped(h, MAX_DISTINCT_KEYS, seed) {
                        self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                    }
                }
            } else {
                let ge2 = path_ranges.iter().filter(|&&(s, e)| e - s >= 2).count() as u32;
                self.path_sw_ub = self.path_sw_ub.saturating_add(ge2);
                if self.path_sw_ub > MAX_DISTINCT_KEYS as u32 {
                    self.sw_overflow_possible = true;
                }
            }
        }
        self.push_boundary(ATOM_FILE_BOUNDARY);
    }

    #[cold]
    pub(crate) fn bump_code_sw(
        &mut self,
        pol: AtomPolarity,
        tok: &str,
        tid: u32,
        intern: &Interner,
        seed: [u64; 2],
    ) {
        let sign = if pol == AtomPolarity::Added {
            b'+'
        } else {
            b'-'
        };
        let pfx = [sign, b'0' + (self.cur_role as u8)];
        let tb = tok.as_bytes();
        for &(s, e) in intern.camel_slice(tid) {
            if e - s < 2 {
                continue;
            }
            let h = fnv64_pair_lower(&pfx, &tb[usize::from(s)..usize::from(e)]);
            if self.code_sw.bump_capped(h, MAX_DISTINCT_KEYS, seed) {
                self.truncated_flags |= TRUNC_DISTINCT_KEYS;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn record_prod_ident(
        &mut self,
        cls: u32,
        b: &[u8],
        k: usize,
        tok_idx: usize,
        pol: AtomPolarity,
        is_sig: bool,
    ) {
        let next_lp = b.get(k) == Some(&b'(');
        let next_eq = (b.get(k) == Some(&b'=')
            && b.get(k + 1) != Some(&b'=')
            && (self.fs == FeatureSet::V10 || b.get(k + 1) != Some(&b'>')))
            || (self.fs == FeatureSet::V11
                && self.cur_lang == LangId::Go
                && b.get(k) == Some(&b':')
                && b.get(k + 1) == Some(&b'='));
        let ci = cls as usize;
        match pol {
            AtomPolarity::Added => {
                if self.bonds.s_add.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if self.bonds.f_add.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if ci >= self.bonds.ident_add_freq.len() {
                    self.bonds
                        .ident_add_freq
                        .resize((ci + 1).next_power_of_two().max(64), 0);
                }
                if self.bonds.ident_add_freq[ci] > 0 {
                    self.bonds.ident_add_freq[ci] = self.bonds.ident_add_freq[ci].saturating_add(1);
                } else if self.bonds.ident_add_cnt < MAX_DISTINCT_KEYS {
                    self.bonds.ident_add_freq[ci] = 1;
                    self.bonds.ident_add_cnt += 1;
                } else {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if next_eq
                    && tok_idx <= 3
                    && self.bonds.def_add.insert_capped(cls, MAX_DISTINCT_KEYS)
                {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
            }
            AtomPolarity::Deleted => {
                if self.bonds.s_del.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if self.bonds.f_del.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if next_eq
                    && tok_idx <= 3
                    && self.bonds.def_del.insert_capped(cls, MAX_DISTINCT_KEYS)
                {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
            }
            AtomPolarity::Context | AtomPolarity::Header => {
                if self.bonds.s_ctx.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
                if self.bonds.f_ctx.insert_capped(cls, MAX_DISTINCT_KEYS) {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
            }
        }
        if next_lp && matches!(pol, AtomPolarity::Added | AtomPolarity::Deleted) {
            if !self.paren_ready {
                if self.fs == FeatureSet::V10 {
                    precompute_paren_commas_into(b, &mut self.paren_commas);
                } else {
                    precompute_paren_arity_into(b, self.cur_lang, &mut self.paren_arity);
                }
                self.paren_ready = true;
            }
            let s = usize::from(pol == AtomPolarity::Deleted);
            if self.fs == FeatureSet::V10 {
                let ar = self
                    .paren_commas
                    .get(k)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1);
                self.bonds.hunk_calls.v10[s].mark(cls, ar, &mut self.truncated_flags);
                if is_sig {
                    if self.bonds.sig_mut.insert_capped(cls, MAX_DISTINCT_KEYS) {
                        self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                    }
                    if ci >= self.bonds.sig_owner.len() {
                        self.bonds
                            .sig_owner
                            .resize((ci + 1).next_power_of_two().max(64), -1);
                    }
                    if self.bonds.sig_owner[ci] >= 0 {
                        self.bonds.sig_owner[ci] = self.cur_file_idx;
                    } else if self.bonds.sig_owner_k < MAX_DISTINCT_KEYS {
                        self.bonds.sig_owner[ci] = self.cur_file_idx;
                        self.bonds.sig_owner_k += 1;
                    } else {
                        self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                    }
                } else if self
                    .bonds
                    .sig_owner
                    .get(ci)
                    .is_some_and(|&o| o >= 0 && o != self.cur_file_idx)
                    && self.bonds.xfile_call.insert_capped(cls, MAX_DISTINCT_KEYS)
                {
                    self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                }
            } else {
                if let Some(ar) = self.paren_arity.get(k).copied().flatten() {
                    self.bonds.hunk_calls.v11[s].mark(cls, ar, &mut self.truncated_flags);
                }
                if is_sig {
                    if self.bonds.sig_mut.insert_capped(cls, MAX_DISTINCT_KEYS) {
                        self.truncated_flags |= TRUNC_DISTINCT_KEYS;
                    }
                    if ci >= self.bonds.sig_files.len() {
                        self.bonds
                            .sig_files
                            .resize((ci + 1).next_power_of_two().max(64), FileSpan::EMPTY);
                    }
                    self.bonds.sig_files[ci].record(
                        self.cur_file_idx,
                        &mut self.bonds.sig_files_k,
                        &mut self.truncated_flags,
                    );
                } else {
                    if ci >= self.bonds.call_files.len() {
                        self.bonds
                            .call_files
                            .resize((ci + 1).next_power_of_two().max(64), FileSpan::EMPTY);
                    }
                    self.bonds.call_files[ci].record(
                        self.cur_file_idx,
                        &mut self.bonds.call_files_k,
                        &mut self.truncated_flags,
                    );
                }
            }
        }
    }

    #[inline]
    pub(crate) fn skip_capped_changed_line(&mut self, pfx: u8) -> bool {
        self.total_lines += 1;
        if !self.in_hunk {
            return false;
        }
        if step_hunk_polarity(pfx, &mut self.hunk_old_rem, &mut self.hunk_new_rem).is_some() {
            self.truncated_flags |= TRUNC_CHANGED_LINES;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn consume_empty_hunk_line(&mut self, pfx: u8) {
        self.total_lines += 1;
        if let Some(pol) = step_hunk_polarity(pfx, &mut self.hunk_old_rem, &mut self.hunk_new_rem)
            && pol != AtomPolarity::Context
        {
            self.seen_lines += 1;
        }
    }

    #[inline]
    pub(crate) fn prep_fused_line(
        &mut self,
        pfx: u8,
        raw_body: &str,
        t: &str,
        lh: Option<(u64, u8)>,
        seed: [u64; 2],
    ) -> Option<(AtomPolarity, u8, u8, bool, bool)> {
        self.total_lines += 1;
        let pol = step_hunk_polarity(pfx, &mut self.hunk_old_rem, &mut self.hunk_new_rem)?;
        if pol != AtomPolarity::Context {
            self.seen_lines += 1;
        }
        let d_ind = line_indent_depth(raw_body);
        if pol != AtomPolarity::Deleted {
            update_brace_depth(t, &mut self.cur_ctrl);
        }
        if self.cur_role == FileRole::ProdJava && pol == AtomPolarity::Added && t.len() >= 4 {
            let h = lh.map_or_else(|| fnv64_mix(t.as_bytes()), |(x, _)| x);
            if self.add_lines.bump_capped(h, MAX_DISTINCT_KEYS, seed) {
                self.truncated_flags |= TRUNC_DISTINCT_KEYS;
            }
        }
        if (self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java)
            && lh.is_none_or(|(_, lf)| (lf & LF_HAS_LOWER_T) != 0)
            && (t.contains("return") || t.contains("throw"))
        {
            self.bump_ret_throw(
                i64::from(pol == AtomPolarity::Added) - i64::from(pol == AtomPolarity::Deleted),
            );
        }
        self.paren_ready = false;
        let is_sig = line_is_sig(t, d_ind, self.cur_lang, self.fs);
        let d_ctrl = self.cur_ctrl.max(d_ind).min(15);
        Some((
            pol,
            d_ind,
            d_ctrl,
            is_sig,
            self.full_outputs && self.atom_seq.len() < MAX_SEQ_TOKENS,
        ))
    }

    fn classify_meta_atom(&self, t: &str) -> Option<u8> {
        if is_comment_line(t, self.cur_lang, self.fs) || t.starts_with("*/") {
            Some(110)
        } else if is_import_line(t, self.cur_lang, self.fs) {
            Some(111)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn consume_line_prep<'a>(
        &mut self,
        no_cr: &'a str,
        shared_git: Option<(&str, FileInfo)>,
        mix_cls: &ClassMap,
        path_ranges: &mut Vec<(u16, u16)>,
        seed: [u64; 2],
    ) -> Option<(&'a str, AtomPolarity, u8, u8, bool, bool)> {
        self.total_lines += 1;
        if no_cr.len() > MAX_LINE_BYTES {
            self.truncated_flags |= TRUNC_LINE_BYTES;
        }
        let line = truncate_utf8(no_cr, MAX_LINE_BYTES);
        if line.starts_with("diff --git ") {
            (
                self.in_hunk,
                self.hunk_old_rem,
                self.hunk_new_rem,
                self.saw_git_header,
            ) = (false, 0, 0, true);
            match shared_git {
                Some((p, i)) => self.open_file(p, Some(i), mix_cls, path_ranges, seed),
                None => self.open_file(&parse_git_b_path(line), None, mix_cls, path_ranges, seed),
            }
            return None;
        }
        let at_hdr = !self.in_hunk || (self.hunk_old_rem == 0 && self.hunk_new_rem == 0);
        if at_hdr
            && !self.saw_git_header
            && let Some(rest) = line.strip_prefix("+++ ")
        {
            self.in_hunk = false;
            let tr = rest.split('\t').next().unwrap_or(rest);
            self.open_file(
                tr.strip_prefix("b/").unwrap_or(tr),
                None,
                mix_cls,
                path_ranges,
                seed,
            );
            return None;
        }
        if !self.in_file
            || line.is_empty()
            || (at_hdr
                && (line.starts_with("+++ ")
                    || line.starts_with("--- ")
                    || line.starts_with("index ")))
        {
            return None;
        }
        if line.starts_with("@@ ") {
            self.flush_hunk();
            (self.hunk_old_rem, self.hunk_new_rem) = parse_hunk_counts(line);
            self.in_hunk = true;
            self.hunks_seen = self.hunks_seen.saturating_add(1);
            self.push_boundary(ATOM_HUNK_BOUNDARY);
            return None;
        }
        if !self.in_hunk {
            return None;
        }
        let pol = step_hunk_polarity(
            line.as_bytes()[0],
            &mut self.hunk_old_rem,
            &mut self.hunk_new_rem,
        )?;
        if pol != AtomPolarity::Context {
            if self.seen_lines >= MAX_VALENCE_DIFF_LINES {
                self.truncated_flags |= TRUNC_CHANGED_LINES;
                return None;
            }
            self.seen_lines += 1;
        }
        let raw_body = &line[1..];
        let d_ind = line_indent_depth(raw_body);
        let t = raw_body.trim();
        if t.is_empty() {
            return None;
        }
        let meta_aid = self.classify_meta_atom(t);
        if pol != AtomPolarity::Deleted && meta_aid != Some(110) {
            update_brace_depth(t, &mut self.cur_ctrl);
        }
        if let Some(aid) = meta_aid {
            match pol {
                AtomPolarity::Added => {
                    self.ring_add.hist[usize::from(aid)] += 1;
                    self.ring_add.tot += 1;
                }
                AtomPolarity::Deleted => {
                    self.ring_del.hist[usize::from(aid)] += 1;
                    self.ring_del.tot += 1;
                }
                _ => {
                    self.hist_ctx[usize::from(aid)] += 1;
                    self.tot_ctx += 1;
                }
            }
            return None;
        }
        if self.cur_role == FileRole::ProdJava
            && pol == AtomPolarity::Added
            && t.len() >= 4
            && self
                .add_lines
                .bump_capped(fnv64_mix(t.as_bytes()), MAX_DISTINCT_KEYS, seed)
        {
            self.truncated_flags |= TRUNC_DISTINCT_KEYS;
        }
        if (self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java)
            && (t.contains("return") || t.contains("throw"))
        {
            self.bump_ret_throw(
                i64::from(pol == AtomPolarity::Added) - i64::from(pol == AtomPolarity::Deleted),
            );
        }
        self.paren_ready = false;
        let is_sig = line_is_sig(t, d_ind, self.cur_lang, self.fs);
        let d_ctrl = self.cur_ctrl.max(d_ind).min(15);
        Some((
            t,
            pol,
            d_ind,
            d_ctrl,
            is_sig,
            self.full_outputs && self.atom_seq.len() < MAX_SEQ_TOKENS,
        ))
    }

    #[cold]
    pub(crate) fn finalize_q10(
        &mut self,
        mix_cls: &ClassMap,
        seed: [u64; 2],
    ) -> [i16; VALENCE_NOVEL_DIM] {
        self.flush_file(mix_cls);
        self.ring_add.flush(seed, &mut self.truncated_flags);
        self.ring_del.flush(seed, &mut self.truncated_flags);
        (self.tot_add, self.tot_del) = (self.ring_add.tot, self.ring_del.tot);
        let b16 = self.bonds.finalize_q10(self.fs);
        let (h1a, h2a, ua) = entropy_h1_h2_q10(&self.ring_add.hist, self.tot_add);
        let (h1d, h2d, _) = entropy_h1_h2_q10(&self.ring_del.hist, self.tot_del);
        let (jsd_ad, l1_ad) = jsd_l1_q10(
            &self.ring_add.hist,
            self.tot_add,
            &self.ring_del.hist,
            self.tot_del,
        );
        let (jsd_ac, _) = jsd_l1_q10(
            &self.ring_add.hist,
            self.tot_add,
            &self.hist_ctx,
            self.tot_ctx,
        );
        let (ga, gd) = (self.ring_add.g4.len() as u64, self.ring_del.g4.len() as u64);
        let lz_a = ratio_q10(ga, u64::from(self.ring_add.g4_tot) + 1);
        let lz_d = ratio_q10(gd, u64::from(self.ring_del.g4_tot) + 1);
        let g4_int = self.ring_add.g4.inter_count(&self.ring_del.g4, seed);
        self.add_lines.copy_counts(&mut self.line_counts_tmp);
        let line_bits = i64::from(shannon_entropy_q12(&self.line_counts_tmp));
        let mut out = [0i16; VALENCE_NOVEL_DIM];
        out[0..16].copy_from_slice(&b16);
        out[16..32].copy_from_slice(&[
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
            slog1p_u64_q10(ga),
            ratio_q10(g4_int, ga + gd - g4_int + 1),
            clamp_i16((line_bits * LN2_Q16 + (1 << 17)) >> 18),
        ]);
        out
    }

    #[cold]
    pub(crate) fn atom_seq_clone(&self) -> Vec<AtomToken> {
        self.atom_seq.clone()
    }
    #[cold]
    pub(crate) fn code_subwords_sorted(&self) -> Vec<(u64, u16)> {
        self.code_sw.to_sorted_vec()
    }
    #[cold]
    pub(crate) fn path_subwords_sorted(&self) -> Vec<(u64, u16)> {
        self.path_sw.to_sorted_vec()
    }

    #[cold]
    pub(crate) fn build_extraction(
        &mut self,
        mix_cls: &ClassMap,
        seed: [u64; 2],
    ) -> ValenceExtraction {
        let novel_q10 = self.finalize_q10(mix_cls, seed);
        ValenceExtraction {
            novel_q10,
            atom_seq: self.atom_seq_clone(),
            code_subwords: self.code_subwords_sorted(),
            path_subwords: self.path_subwords_sorted(),
            tot_atom_add: self.tot_add,
            tot_atom_del: self.tot_del,
            tot_atom_ctx: self.tot_ctx,
            files_seen: self.files_seen,
            hunks_seen: self.hunks_seen,
            truncated_flags: self.truncated_flags,
        }
    }
}
