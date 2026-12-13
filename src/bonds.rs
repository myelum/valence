//! Pillar A orphaned def-use & call-arity bond accumulator for VALENCE v1.0 & v1.1 (pure integer).

use std::cmp::Ordering;

use crate::atoms::AtomPolarity;
use crate::lang::{FeatureSet, LangId, char_literal_end, is_lang_keyword};
use crate::math::fnv64_mix;
use crate::scan::JAVA_KEYWORDS;
use crate::stats::{
    MAX_DISTINCT_KEYS, TRUNC_DISTINCT_KEYS, U64HashMap, U64HashSet, VALENCE_BONDS_DIM,
    cap_bump_u64, cap_insert_u64, clamp_i16, count_if, ratio_q10, slog1p_i64_q10, slog1p_u64_q10,
};

const MAX_ARITY_STACK: usize = 64;
const MAX_HUNK_CALL_MULTISET: usize = 64;

/// Order-independent file-set summary `(first_file_idx, seen_in_multiple_files)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileSpan {
    pub first: i32,
    pub multi: bool,
}

impl FileSpan {
    #[inline]
    fn record(&mut self, file_idx: i32) {
        if self.first != file_idx {
            self.multi = true;
        }
    }
}

/// Accumulated Pillar A identifier and call-arity sets ready for Q10 finalization.
#[derive(Default)]
pub(crate) struct BondAccum {
    pub s_add: U64HashSet,
    pub s_del: U64HashSet,
    pub s_ctx: U64HashSet,
    pub def_add: U64HashSet,
    pub def_del: U64HashSet,
    pub ident_add_freq: U64HashMap<u32>,
    pub ident_file_add_cnt: U64HashMap<u32>,
    pub ident_file_del_cnt: U64HashMap<u32>,
    pub sig_mut_names: U64HashSet,
    pub xfile_call_mut_names: U64HashSet,
    pub file_sig_owner: U64HashMap<i32>,
    pub sig_files_v11: U64HashMap<FileSpan>,
    pub call_files_v11: U64HashMap<FileSpan>,
    pub per_file_add: Vec<U64HashSet>,
    pub per_file_del: Vec<U64HashSet>,
    pub per_file_ctx: Vec<U64HashSet>,
    pub arity_break_sum: u64,
    pub arity_break_cnt: u64,
    pub arity_max_jump: u32,
    pub ret_throw_delta: i64,
}

/// Context passed to [`BondAccum::record_prod_ident`].
pub(crate) struct ProdIdentCtx<'a> {
    pub tok: &'a str,
    pub bytes: &'a [u8],
    pub paren_commas: &'a [u32],
    pub paren_arity: &'a [Option<u32>],
    pub after_sp: usize,
    pub tok_idx: usize,
    pub pol: AtomPolarity,
    pub line_is_sig: bool,
    pub cur_file_idx: i32,
    pub lang: LangId,
    pub fs: FeatureSet,
}

/// Mutable per-hunk call arity scratch maps (v1.0 max-arity + v1.1 multiset arity).
#[derive(Default)]
pub(crate) struct HunkCallScratch {
    pub add_v10: U64HashMap<u32>,
    pub del_v10: U64HashMap<u32>,
    pub add_v11: U64HashMap<Vec<u32>>,
    pub del_v11: U64HashMap<Vec<u32>>,
}

/// Legacy v1.0 top-level comma counter for every `(` byte index into a reusable buffer.
pub(crate) fn precompute_paren_commas_into(bytes: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.resize(bytes.len(), 0);
    let mut stack = [(0usize, 0u32); MAX_ARITY_STACK];
    let mut sp = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' if sp < MAX_ARITY_STACK => {
                stack[sp] = (idx, 0);
                sp += 1;
            }
            b',' if sp > 0 => {
                stack[sp - 1].1 = stack[sp - 1].1.saturating_add(1);
            }
            b')' if sp > 0 => {
                sp -= 1;
                let (open_idx, commas) = stack[sp];
                out[open_idx] = commas;
            }
            _ => {}
        }
    }
    for &(open_idx, commas) in &stack[..sp] {
        out[open_idx] = commas;
    }
}

#[derive(Clone, Copy, Default)]
struct DelimFrame {
    open_idx: usize,
    kind: u8,
    completed: u32,
    has_cur: bool,
    valid: bool,
}

#[inline]
fn mark_top(stack: &mut [DelimFrame]) {
    if let Some(top) = stack.last_mut() {
        top.has_cur = true;
    }
}

fn scan_escaped_quote(bytes: &[u8], start: usize, quote: u8) -> Option<usize> {
    let mut j = start + 1;
    while j < bytes.len() {
        let c = bytes[j];
        if c == b'\\' {
            j = j.saturating_add(2);
            continue;
        }
        if c == b'\n' || c == b'\r' {
            return None;
        }
        if c == quote {
            return Some(j + 1);
        }
        j += 1;
    }
    None
}

/// If `bytes[start] == b'<'` begins a matched generic parameter list (`Vec<A, B>`, `::<A, B>`),
/// returns the index immediately after its matching `>`. Returns `None` for comparison `<`.
fn generic_angle_end(bytes: &[u8], start: usize) -> Option<usize> {
    if start == 0 || bytes.get(start) != Some(&b'<') {
        return None;
    }
    let prev = bytes[start - 1];
    if !(prev.is_ascii_alphanumeric() || prev == b'_' || prev == b':') {
        return None;
    }
    if matches!(bytes.get(start + 1), Some(b'<' | b'=' | b'-')) {
        return None;
    }
    let (mut depth, mut sub_delim, mut j) = (1u32, 0u32, start + 1);
    while j < bytes.len() {
        let c = bytes[j];
        match c {
            b';' | b'{' | b'}' if sub_delim == 0 => return None,
            b')' if sub_delim == 0 => return None,
            b'(' | b'[' => sub_delim += 1,
            b')' | b']' => sub_delim = sub_delim.saturating_sub(1),
            b'<' if sub_delim == 0 => {
                if bytes.get(j + 1) == Some(&b'=') {
                    return None;
                }
                depth += 1;
            }
            b'>' if sub_delim == 0 && !(j > 0 && bytes[j - 1] == b'-') => {
                depth -= 1;
                if depth == 0 {
                    let mut k = j + 1;
                    while k < bytes.len() && matches!(bytes[k], b' ' | b'\t') {
                        k += 1;
                    }
                    let ok_after = match bytes.get(k) {
                        None => true,
                        Some(&nb) => !nb.is_ascii_alphanumeric() && nb != b'_',
                    };
                    return ok_after.then_some(j + 1);
                }
            }
            _ => {}
        }
        j += 1;
    }
    None
}

enum ArityLexStep {
    Eol,
    SkipTo(usize),
    DelimOrToken,
}

fn step_arity_non_delim(
    bytes: &[u8],
    i: usize,
    lang: LangId,
    stack: &mut [DelimFrame],
) -> ArityLexStep {
    let b = bytes[i];
    if (b == b'/' && bytes.get(i + 1) == Some(&b'/')) || (b == b'#' && lang == LangId::Python) {
        return ArityLexStep::Eol;
    }
    if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
        let mut j = i + 2;
        while j + 1 < bytes.len() {
            if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                return ArityLexStep::SkipTo(j + 2);
            }
            j += 1;
        }
        return ArityLexStep::Eol;
    }
    if b == b'"' || b == b'`' || (b == b'\'' && matches!(lang, LangId::Python | LangId::TsJs)) {
        mark_top(stack);
        return scan_escaped_quote(bytes, i, b).map_or(ArityLexStep::Eol, ArityLexStep::SkipTo);
    }
    if b == b'\'' {
        mark_top(stack);
        return ArityLexStep::SkipTo(char_literal_end(bytes, i).unwrap_or(i + 1));
    }
    if b == b'<'
        && let Some(next_i) = generic_angle_end(bytes, i)
    {
        mark_top(stack);
        return ArityLexStep::SkipTo(next_i);
    }
    ArityLexStep::DelimOrToken
}

/// Bounded lexical call-arity precomputation for `FeatureSet::V11` into a reusable buffer.
pub(crate) fn precompute_paren_arity_into(bytes: &[u8], lang: LangId, out: &mut Vec<Option<u32>>) {
    out.clear();
    if !bytes.contains(&b')') {
        return;
    }
    out.resize(bytes.len(), None);
    let mut stack = [DelimFrame::default(); MAX_ARITY_STACK];
    let mut sp = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match step_arity_non_delim(bytes, i, lang, &mut stack[..sp]) {
            ArityLexStep::Eol => break,
            ArityLexStep::SkipTo(next_i) => {
                i = next_i;
                continue;
            }
            ArityLexStep::DelimOrToken => {}
        }
        let b = bytes[i];
        match b {
            b'(' | b'[' | b'{' => {
                mark_top(&mut stack[..sp]);
                if sp < MAX_ARITY_STACK {
                    stack[sp] = DelimFrame {
                        open_idx: i,
                        kind: b,
                        completed: 0,
                        has_cur: false,
                        valid: true,
                    };
                    sp += 1;
                } else {
                    for f in &mut stack[..sp] {
                        f.valid = false;
                    }
                }
            }
            b')' | b']' | b'}' => {
                let want = match b {
                    b')' => b'(',
                    b']' => b'[',
                    _ => b'{',
                };
                if sp > 0 {
                    sp -= 1;
                    let frame = stack[sp];
                    if frame.kind == want {
                        if frame.kind == b'(' && frame.valid {
                            out[frame.open_idx] =
                                Some(frame.completed.saturating_add(u32::from(frame.has_cur)));
                        }
                    } else {
                        for f in &mut stack[..sp] {
                            f.valid = false;
                        }
                    }
                }
            }
            b',' => {
                if let Some(top) = stack[..sp].last_mut() {
                    if top.kind == b'(' {
                        if top.has_cur {
                            top.completed = top.completed.saturating_add(1);
                            top.has_cur = false;
                        } else {
                            top.valid = false;
                        }
                    } else {
                        top.has_cur = true;
                    }
                }
            }
            b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => mark_top(&mut stack[..sp]),
        }
        i += 1;
    }
}

#[cfg(test)]
pub(crate) fn precompute_paren_arity(bytes: &[u8], lang: LangId) -> Vec<Option<u32>> {
    let mut out = Vec::new();
    precompute_paren_arity_into(bytes, lang, &mut out);
    if out.is_empty() {
        out.resize(bytes.len(), None);
    }
    out
}

fn push_file_span(map: &mut U64HashMap<FileSpan>, key: u64, file_idx: i32, trunc: &mut u8) {
    if let Some(sp) = map.get_mut(&key) {
        sp.record(file_idx);
    } else if map.len() < MAX_DISTINCT_KEYS {
        map.insert(
            key,
            FileSpan {
                first: file_idx,
                multi: false,
            },
        );
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

fn push_multiset_arity(map: &mut U64HashMap<Vec<u32>>, key: u64, arity: u32, trunc: &mut u8) {
    if let Some(vec) = map.get_mut(&key) {
        if vec.len() < MAX_HUNK_CALL_MULTISET {
            vec.push(arity);
        }
    } else if map.len() < MAX_DISTINCT_KEYS {
        map.insert(key, vec![arity]);
    } else {
        *trunc |= TRUNC_DISTINCT_KEYS;
    }
}

impl BondAccum {
    pub(crate) fn record_prod_ident(
        &mut self,
        ctx: &ProdIdentCtx<'_>,
        f_sets: (&mut U64HashSet, &mut U64HashSet, &mut U64HashSet),
        hunk_calls: &mut HunkCallScratch,
        trunc: &mut u8,
    ) {
        let is_kw = if ctx.fs == FeatureSet::V10 {
            (2..=26).contains(&ctx.tok.len()) && JAVA_KEYWORDS.binary_search(&ctx.tok).is_ok()
        } else {
            is_lang_keyword(ctx.tok, ctx.lang, ctx.fs)
        };
        if ctx.tok.len() < 3 || is_kw {
            return;
        }
        let next_lparen = ctx.bytes.get(ctx.after_sp) == Some(&b'(');
        let next_eq = (ctx.bytes.get(ctx.after_sp) == Some(&b'=')
            && ctx.bytes.get(ctx.after_sp + 1) != Some(&b'=')
            && (ctx.fs == FeatureSet::V10 || ctx.bytes.get(ctx.after_sp + 1) != Some(&b'>')))
            || (ctx.fs == FeatureSet::V11
                && ctx.lang == LangId::Go
                && ctx.bytes.get(ctx.after_sp) == Some(&b':')
                && ctx.bytes.get(ctx.after_sp + 1) == Some(&b'='));
        let ih = fnv64_mix(ctx.tok.as_bytes());
        match ctx.pol {
            AtomPolarity::Added => {
                cap_insert_u64(&mut self.s_add, ih, trunc);
                cap_insert_u64(f_sets.0, ih, trunc);
                cap_bump_u64(&mut self.ident_add_freq, ih, trunc);
                if next_eq && ctx.tok_idx <= 3 {
                    cap_insert_u64(&mut self.def_add, ih, trunc);
                }
            }
            AtomPolarity::Deleted => {
                cap_insert_u64(&mut self.s_del, ih, trunc);
                cap_insert_u64(f_sets.1, ih, trunc);
                if next_eq && ctx.tok_idx <= 3 {
                    cap_insert_u64(&mut self.def_del, ih, trunc);
                }
            }
            AtomPolarity::Context | AtomPolarity::Header => {
                cap_insert_u64(&mut self.s_ctx, ih, trunc);
                cap_insert_u64(f_sets.2, ih, trunc);
            }
        }
        if next_lparen && matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted) {
            if ctx.fs == FeatureSet::V10 {
                let arity = ctx
                    .paren_commas
                    .get(ctx.after_sp)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(1);
                let map = if ctx.pol == AtomPolarity::Added {
                    &mut hunk_calls.add_v10
                } else {
                    &mut hunk_calls.del_v10
                };
                if let Some(e) = map.get_mut(&ih) {
                    *e = (*e).max(arity);
                } else if map.len() < MAX_DISTINCT_KEYS {
                    map.insert(ih, arity);
                } else {
                    *trunc |= TRUNC_DISTINCT_KEYS;
                }
                if ctx.line_is_sig {
                    cap_insert_u64(&mut self.sig_mut_names, ih, trunc);
                    if self.file_sig_owner.len() < MAX_DISTINCT_KEYS
                        || self.file_sig_owner.contains_key(&ih)
                    {
                        self.file_sig_owner.insert(ih, ctx.cur_file_idx);
                    } else {
                        *trunc |= TRUNC_DISTINCT_KEYS;
                    }
                } else if self
                    .file_sig_owner
                    .get(&ih)
                    .is_some_and(|&o| o != ctx.cur_file_idx)
                {
                    cap_insert_u64(&mut self.xfile_call_mut_names, ih, trunc);
                }
            } else {
                if let Some(arity) = ctx.paren_arity.get(ctx.after_sp).copied().flatten() {
                    let map = if ctx.pol == AtomPolarity::Added {
                        &mut hunk_calls.add_v11
                    } else {
                        &mut hunk_calls.del_v11
                    };
                    push_multiset_arity(map, ih, arity, trunc);
                }
                if ctx.line_is_sig {
                    cap_insert_u64(&mut self.sig_mut_names, ih, trunc);
                    push_file_span(&mut self.sig_files_v11, ih, ctx.cur_file_idx, trunc);
                } else {
                    push_file_span(&mut self.call_files_v11, ih, ctx.cur_file_idx, trunc);
                }
            }
        }
    }

    pub(crate) fn flush_hunk(&mut self, hunk_calls: &mut HunkCallScratch, fs: FeatureSet) {
        if fs == FeatureSet::V10 {
            for (&ih, &del_arity) in &hunk_calls.del_v10 {
                if let Some(&add_arity) = hunk_calls.add_v10.get(&ih) {
                    let d = add_arity.abs_diff(del_arity);
                    if d > 0 {
                        self.arity_break_sum = self.arity_break_sum.saturating_add(u64::from(d));
                        self.arity_break_cnt = self.arity_break_cnt.saturating_add(1);
                        self.arity_max_jump = self.arity_max_jump.max(d);
                    }
                }
            }
            hunk_calls.add_v10.clear();
            hunk_calls.del_v10.clear();
            return;
        }
        let mut rem_del = Vec::new();
        let mut rem_add = Vec::new();
        for (&ih, del_vec) in &mut hunk_calls.del_v11 {
            let Some(add_vec) = hunk_calls.add_v11.get_mut(&ih) else {
                continue;
            };
            del_vec.sort_unstable();
            add_vec.sort_unstable();
            rem_del.clear();
            rem_add.clear();
            let (mut i, mut j) = (0usize, 0usize);
            while i < del_vec.len() && j < add_vec.len() {
                match del_vec[i].cmp(&add_vec[j]) {
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                    Ordering::Less => {
                        rem_del.push(del_vec[i]);
                        i += 1;
                    }
                    Ordering::Greater => {
                        rem_add.push(add_vec[j]);
                        j += 1;
                    }
                }
            }
            rem_del.extend_from_slice(&del_vec[i..]);
            rem_add.extend_from_slice(&add_vec[j..]);
            for (&da, &aa) in rem_del.iter().zip(rem_add.iter()) {
                let d = aa.abs_diff(da);
                if d > 0 {
                    self.arity_break_sum = self.arity_break_sum.saturating_add(u64::from(d));
                    self.arity_break_cnt = self.arity_break_cnt.saturating_add(1);
                    self.arity_max_jump = self.arity_max_jump.max(d);
                }
            }
        }
        hunk_calls.add_v11.clear();
        hunk_calls.del_v11.clear();
    }

    pub(crate) fn push_prod_file(
        &mut self,
        f_add: U64HashSet,
        f_del: U64HashSet,
        f_ctx: U64HashSet,
        trunc: &mut u8,
    ) {
        if self.ident_file_add_cnt.len() + f_add.len() <= MAX_DISTINCT_KEYS {
            for &h in &f_add {
                cap_bump_u64(&mut self.ident_file_add_cnt, h, trunc);
            }
        } else {
            let mut sorted: Vec<u64> = f_add.iter().copied().collect();
            sorted.sort_unstable();
            for h in sorted {
                cap_bump_u64(&mut self.ident_file_add_cnt, h, trunc);
            }
        }
        if self.ident_file_del_cnt.len() + f_del.len() <= MAX_DISTINCT_KEYS {
            for &h in &f_del {
                cap_bump_u64(&mut self.ident_file_del_cnt, h, trunc);
            }
        } else {
            let mut sorted: Vec<u64> = f_del.iter().copied().collect();
            sorted.sort_unstable();
            for h in sorted {
                cap_bump_u64(&mut self.ident_file_del_cnt, h, trunc);
            }
        }
        self.per_file_add.push(f_add);
        self.per_file_del.push(f_del);
        self.per_file_ctx.push(f_ctx);
    }

    fn count_orphan_xfile(&self) -> u64 {
        let mut total = 0u64;
        let nf = self.per_file_add.len();
        for a in 0..nf {
            for h in &self.per_file_del[a] {
                if self.per_file_add[a].contains(h) {
                    continue;
                }
                let hit = (0..nf).any(|b| {
                    b != a && (self.per_file_add[b].contains(h) || self.per_file_ctx[b].contains(h))
                });
                if hit {
                    total += 1;
                }
            }
        }
        total
    }

    fn count_sig_unmatched(&self, fs: FeatureSet) -> u64 {
        if fs == FeatureSet::V10 {
            return count_if(self.sig_mut_names.iter(), |h| {
                !self.xfile_call_mut_names.contains(h)
            });
        }
        count_if(self.sig_mut_names.iter(), |h| {
            let matched = match (self.sig_files_v11.get(h), self.call_files_v11.get(h)) {
                (Some(sf), Some(cf)) => sf.multi || cf.multi || sf.first != cf.first,
                _ => false,
            };
            !matched
        })
    }

    pub(crate) fn finalize_q10(&self, fs: FeatureSet) -> [i16; VALENCE_BONDS_DIM] {
        let orphan_del_ctx = count_if(self.s_del.iter(), |h| {
            !self.s_add.contains(h) && self.s_ctx.contains(h)
        });
        let orphan_lhs_del = count_if(self.def_del.iter(), |h| {
            !self.def_add.contains(h) && self.s_ctx.contains(h)
        });
        let unused_add_def = count_if(self.def_add.iter(), |h| {
            !self.s_del.contains(h)
                && self.ident_add_freq.get(h).copied().unwrap_or(0) <= 1
                && !self.s_ctx.contains(h)
        });
        let orphan_xfile = self.count_orphan_xfile();
        let xfile_add2 = count_if(self.ident_file_add_cnt.values(), |&&c| c >= 2);
        let xfile_del2 = count_if(self.ident_file_del_cnt.values(), |&&c| c >= 2);
        let add_only = count_if(self.s_add.iter(), |h| !self.s_del.contains(h));
        let del_only = count_if(self.s_del.iter(), |h| !self.s_add.contains(h));
        let sym_diff = add_only + del_only;
        let uni_cnt = (self.s_add.len() as u64) + del_only;
        let sig_unmatched = self.count_sig_unmatched(fs);
        let s_del_den = (self.s_del.len() as u64) + 1;
        [
            slog1p_u64_q10(orphan_del_ctx),
            ratio_q10(orphan_del_ctx, s_del_den),
            slog1p_u64_q10(orphan_xfile),
            ratio_q10(orphan_xfile, s_del_den),
            slog1p_u64_q10(orphan_lhs_del),
            slog1p_u64_q10(unused_add_def),
            ratio_q10(unused_add_def, (self.def_add.len() as u64) + 1),
            slog1p_u64_q10(self.arity_break_sum),
            slog1p_u64_q10(self.arity_break_cnt),
            clamp_i16(i64::from(self.arity_max_jump) << 10),
            slog1p_u64_q10(sig_unmatched),
            slog1p_u64_q10(xfile_add2),
            slog1p_u64_q10(xfile_del2),
            slog1p_u64_q10(sym_diff),
            ratio_q10(sym_diff, uni_cnt + 1),
            slog1p_i64_q10(self.ret_throw_delta),
        ]
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn first_call_arity(line: &str, lang: LangId) -> Option<u32> {
        let lp = line.find('(').expect("contains '('");
        precompute_paren_arity(line.as_bytes(), lang)[lp]
    }

    #[test]
    fn lexical_paren_arity_handles_empty_quotes_brackets_trailing_and_lifetimes() {
        assert_eq!(first_call_arity("foo()", LangId::Rust), Some(0));
        assert_eq!(first_call_arity("foo(   )", LangId::Rust), Some(0));
        assert_eq!(first_call_arity("foo(x)", LangId::Rust), Some(1));
        assert_eq!(first_call_arity("foo(\"a,b\")", LangId::Rust), Some(1));
        assert_eq!(
            first_call_arity("foo(\"a,\\\"b\", c)", LangId::Rust),
            Some(2)
        );
        assert_eq!(first_call_arity("foo(vec![a,b])", LangId::Rust), Some(1));
        assert_eq!(
            first_call_arity("foo(MyStruct { a: 1, b: 2 }, z)", LangId::Rust),
            Some(2)
        );
        assert_eq!(first_call_arity("foo(a,)", LangId::Rust), Some(1));
        assert_eq!(first_call_arity("foo(a, b,)", LangId::Python), Some(2));
        assert_eq!(first_call_arity("foo('a')", LangId::Rust), Some(1));
        assert_eq!(first_call_arity("foo(',')", LangId::CCpp), Some(1));
        assert_eq!(first_call_arity("foo('a,b')", LangId::Python), Some(1));
        // Rust lifetimes must NOT pair across arguments as a fake string literal!
        assert_eq!(
            first_call_arity("pub fn parse(&'a self, input: &'b str)", LangId::Rust),
            Some(2)
        );
        assert_eq!(
            first_call_arity(
                "pub fn merge(m: HashMap<String, Vec<u8>>, k: usize)",
                LangId::Rust
            ),
            Some(2)
        );
        // Comparisons with `<` and `>` must not be mistaken for generics.
        assert_eq!(first_call_arity("foo(a < b, c > d)", LangId::Rust), Some(2));
        // Incomplete multiline or comment-cut calls yield None.
        assert_eq!(first_call_arity("foo(a, b,", LangId::Rust), None);
        assert_eq!(first_call_arity("foo(a, // )", LangId::Rust), None);
        assert_eq!(first_call_arity("foo(a, # )", LangId::Python), None);
    }
}
