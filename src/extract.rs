//! Single-pass unified git diff extractor for VALENCE v1.0 (zero floats, zero `unsafe`).

use std::collections::BTreeMap;

use crate::atoms::{
    ATOM_FILE_BOUNDARY, ATOM_HUNK_BOUNDARY, AtomMeta, AtomPolarity, AtomToken, MAX_SEQ_TOKENS,
    ident_to_atom_for_lang, is_guard_word, scan_number_atom, scan_op_atom_for_lang,
    scan_quoted_atom_for_lang,
};
use crate::bonds::{
    BondAccum, HunkCallScratch, ProdIdentCtx, precompute_paren_arity_into,
    precompute_paren_commas_into,
};
use crate::full184::V05_GUARD_TOKENS;
use crate::lang::{
    FeatureSet, LangId, classify_file, is_comment_line, is_import_line, is_lang_guard, line_is_sig,
};
use crate::math::fnv64_mix;
use crate::scan::{FileRole, parse_git_b_path};
use crate::stats::{
    AtomAccum, TRUNC_ATOM_SEQ, TRUNC_CHANGED_LINES, TRUNC_DIFF_BYTES, TRUNC_LINE_BYTES,
    TRUNC_PROD_FILES, TRUNC_TOTAL_LINES, U64HashSet, VALENCE_ATOMC_DIM, VALENCE_BONDS_DIM,
    VALENCE_NOVEL_DIM, bump_path_subwords, bump_subwords, cap_bump, finalize_subwords,
    is_comment_or_import_atom, line_indent_depth, parse_hunk_counts, step_hunk_polarity,
    truncate_utf8, update_brace_depth,
};

const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

/// Maximum total diff bytes scanned by [`extract_valence_diff`] (DoS cap).
pub const MAX_DIFF_SCAN_BYTES: usize = 32 * 1024 * 1024;
/// Maximum changed diff lines (`+`/`-`) tokenized per commit (matches `extract_valence.cpp`).
pub const MAX_VALENCE_DIFF_LINES: u32 = 4000;
/// Maximum total diff lines (headers + context + changed) scanned per commit (DoS cap).
pub const MAX_TOTAL_SCAN_LINES: u32 = 32_768;
/// Maximum bytes scanned per individual diff line (truncated at a UTF-8 char boundary).
pub const MAX_LINE_BYTES: usize = 4_096;
/// Maximum `ProdJava` files tracked for cross-file orphan detection.
pub const MAX_PROD_FILES_TRACKED: usize = 48;

/// Extracted pure-integer VALENCE v1.0 representation of a unified git diff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValenceExtraction {
    /// 32 universal zero-vocab features in `Q10 i16` (`1.0 == 1024`):
    /// `0..16` = Pillar A Bonds, `16..26` = Pillar C Atom256 JSD/H1/H2, `26..32` = LZ4/LineEnt.
    pub novel_q10: [i16; VALENCE_NOVEL_DIM],
    /// Untruncated (up to [`MAX_SEQ_TOKENS`]) 4-byte packed universal `AtomToken` sequence.
    pub atom_seq: Vec<AtomToken>,
    /// Deterministic sorted `(hash, count)` code camelCase subwords (zero paths).
    pub code_subwords: Vec<(u64, u16)>,
    /// Deterministic sorted `(hash, count)` path camelCase subwords.
    pub path_subwords: Vec<(u64, u16)>,
    pub tot_atom_add: u32,
    pub tot_atom_del: u32,
    pub tot_atom_ctx: u32,
    pub files_seen: u32,
    pub hunks_seen: u32,
    /// Bitmask of `TRUNC_*` limits hit during extraction (`0` = untruncated).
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

struct LineCtx {
    pol: AtomPolarity,
    d_ind: u8,
    d_ctrl: u8,
    line_is_sig: bool,
    line_has_guard: bool,
}

#[derive(Default)]
struct ValenceExtractor {
    fs: FeatureSet,
    atom_seq: Vec<AtomToken>,
    code_sw: BTreeMap<u64, u32>,
    path_sw: BTreeMap<u64, u32>,
    tmp_parts: Vec<String>,
    bonds: BondAccum,
    atoms: AtomAccum,
    in_file: bool,
    in_hunk: bool,
    hunk_old_rem: u32,
    hunk_new_rem: u32,
    saw_git_header: bool,
    cur_role: FileRole,
    cur_lang: LangId,
    cur_file_idx: i32,
    files_seen: u32,
    hunks_seen: u32,
    seen_lines: u32,
    total_lines: u32,
    cur_ctrl: u8,
    f_add: U64HashSet,
    f_del: U64HashSet,
    f_ctx: U64HashSet,
    hunk_calls: HunkCallScratch,
    paren_commas_buf: Vec<u32>,
    paren_arity_buf: Vec<Option<u32>>,
    truncated_flags: u8,
}

impl ValenceExtractor {
    fn new(fs: FeatureSet) -> Self {
        Self {
            fs,
            atom_seq: Vec::with_capacity(256),
            tmp_parts: Vec::with_capacity(8),
            cur_role: FileRole::OtherCode,
            cur_lang: LangId::Other,
            cur_file_idx: -1,
            ..Self::default()
        }
    }

    fn flush_hunk(&mut self) {
        self.bonds.flush_hunk(&mut self.hunk_calls, self.fs);
        self.cur_ctrl = 0;
    }

    fn flush_file(&mut self) {
        self.flush_hunk();
        if !self.in_file {
            return;
        }
        self.in_file = false;
        if self.cur_role == FileRole::ProdJava
            && self.bonds.per_file_add.len() < MAX_PROD_FILES_TRACKED
        {
            self.bonds.push_prod_file(
                std::mem::take(&mut self.f_add),
                std::mem::take(&mut self.f_del),
                std::mem::take(&mut self.f_ctx),
                &mut self.truncated_flags,
            );
            return;
        }
        if self.cur_role == FileRole::ProdJava {
            self.truncated_flags |= TRUNC_PROD_FILES;
        }
        self.f_add.clear();
        self.f_del.clear();
        self.f_ctx.clear();
    }

    fn push_seq(&mut self, aid: u8, pol: AtomPolarity, meta: AtomMeta) {
        if self.atom_seq.len() < MAX_SEQ_TOKENS {
            self.atom_seq.push(AtomToken::pack(aid, pol, meta));
        } else {
            self.truncated_flags |= TRUNC_ATOM_SEQ;
        }
    }

    fn push_boundary(&mut self, aid: u8) {
        let meta = AtomMeta {
            role: self.cur_role as u8,
            ..AtomMeta::default()
        };
        self.push_seq(aid, AtomPolarity::Header, meta);
    }

    fn open_file(&mut self, path: &str) {
        self.flush_file();
        self.in_file = true;
        self.cur_file_idx = self.cur_file_idx.saturating_add(1);
        self.files_seen = self.files_seen.saturating_add(1);
        let (info, _) = classify_file(path, self.fs);
        self.cur_role = info.role;
        self.cur_lang = info.lang;
        bump_path_subwords(
            path,
            &mut self.tmp_parts,
            &mut self.path_sw,
            &mut self.truncated_flags,
        );
        self.push_boundary(ATOM_FILE_BOUNDARY);
    }

    fn base_meta(&self, ctx: &LineCtx) -> AtomMeta {
        AtomMeta {
            d_ind: ctx.d_ind,
            d_ctrl: ctx.d_ctrl,
            role: self.cur_role as u8,
            ..AtomMeta::default()
        }
    }

    fn emit_base(&mut self, aid: u8, ctx: &LineCtx) {
        self.atoms
            .record_atom(aid, ctx.pol, true, &mut self.truncated_flags);
        self.push_seq(aid, ctx.pol, self.base_meta(ctx));
    }

    fn scan_ident(
        &mut self,
        t: &str,
        paren_commas: &[u32],
        paren_arity: &[Option<u32>],
        pos: (usize, bool, usize),
        ctx: &mut LineCtx,
    ) -> usize {
        let (i, prev_dot, tok_idx) = pos;
        let bytes = t.as_bytes();
        let mut j = i + 1;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        let tok = &t[i..j];
        let mut k = j;
        while k < bytes.len() && bytes[k] == b' ' {
            k += 1;
        }
        let next_lparen = bytes.get(k) == Some(&b'(');
        let next_eq = bytes.get(k) == Some(&b'=') && bytes.get(k + 1) != Some(&b'=');
        let has_guard = if self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java {
            is_guard_word(tok)
        } else {
            is_guard_word(tok) || is_lang_guard(tok, self.cur_lang, self.fs, V05_GUARD_TOKENS)
        };
        if has_guard {
            ctx.line_has_guard = true;
        }
        if self.fs == FeatureSet::V11
            && self.cur_lang != LangId::Java
            && matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted)
            && matches!(tok, "return" | "throw" | "raise" | "panic")
        {
            let delta = i64::from(ctx.pol == AtomPolarity::Added)
                - i64::from(ctx.pol == AtomPolarity::Deleted);
            self.bonds.ret_throw_delta = self.bonds.ret_throw_delta.saturating_add(delta);
        }
        let aid = ident_to_atom_for_lang(
            tok,
            prev_dot,
            next_lparen,
            self.cur_lang,
            self.fs,
            &mut self.tmp_parts,
        );
        self.atoms
            .record_atom(aid, ctx.pol, true, &mut self.truncated_flags);
        let meta = AtomMeta {
            has_guard: ctx.line_has_guard,
            next_eq,
            next_lparen,
            ..self.base_meta(ctx)
        };
        self.push_seq(aid, ctx.pol, meta);
        if matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted)
            && self.cur_role != FileRole::Doc
        {
            let sign = if ctx.pol == AtomPolarity::Added {
                b'+'
            } else {
                b'-'
            };
            bump_subwords(
                &mut self.code_sw,
                &[sign, b'0' + (self.cur_role as u8)],
                &self.tmp_parts,
                &mut self.truncated_flags,
            );
        }
        if self.cur_role == FileRole::ProdJava {
            let info = ProdIdentCtx {
                tok,
                bytes,
                paren_commas,
                paren_arity,
                after_sp: k,
                tok_idx,
                pol: ctx.pol,
                line_is_sig: ctx.line_is_sig,
                cur_file_idx: self.cur_file_idx,
                lang: self.cur_lang,
                fs: self.fs,
            };
            self.bonds.record_prod_ident(
                &info,
                (&mut self.f_add, &mut self.f_del, &mut self.f_ctx),
                &mut self.hunk_calls,
                &mut self.truncated_flags,
            );
        }
        j
    }

    fn tokenize_code_line(&mut self, t: &str, mut ctx: LineCtx) {
        let bytes = t.as_bytes();
        let need_parens = self.cur_role == FileRole::ProdJava
            && matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted)
            && bytes.contains(&b'(');
        let mut paren_commas = std::mem::take(&mut self.paren_commas_buf);
        let mut paren_arity = std::mem::take(&mut self.paren_arity_buf);
        paren_commas.clear();
        paren_arity.clear();
        if need_parens {
            if self.fs == FeatureSet::V10 {
                precompute_paren_commas_into(bytes, &mut paren_commas);
            } else {
                precompute_paren_arity_into(bytes, self.cur_lang, &mut paren_arity);
            }
        }
        let (mut i, mut prev_dot, mut tok_idx) = (0usize, false, 0usize);
        while i < bytes.len() {
            let c = bytes[i];
            if c <= b' ' {
                i += 1;
                continue;
            }
            if self.fs == FeatureSet::V11 {
                if c == b'/' && bytes.get(i + 1) == Some(&b'/') {
                    break;
                }
                if c == b'#' && self.cur_lang == LangId::Python {
                    break;
                }
            }
            if let Some((aid, next_i)) = scan_quoted_atom_for_lang(bytes, i, self.cur_lang, self.fs)
            {
                self.emit_base(aid, &ctx);
                (i, prev_dot) = (next_i, false);
            } else if is_ident_start(c) {
                i = self.scan_ident(
                    t,
                    &paren_commas,
                    &paren_arity,
                    (i, prev_dot, tok_idx),
                    &mut ctx,
                );
                prev_dot = false;
            } else if c.is_ascii_digit() {
                let (aid, next_i) = scan_number_atom(t, i);
                self.emit_base(aid, &ctx);
                (i, prev_dot) = (next_i, false);
            } else if !c.is_ascii() {
                let ch_len = t[i..].chars().next().map_or(1, char::len_utf8);
                self.emit_base(106, &ctx);
                (i, prev_dot) = (i + ch_len, false);
            } else {
                let (aid, is_dot, is_op_guard, next_i) =
                    scan_op_atom_for_lang(t, i, self.cur_lang, self.fs);
                if is_op_guard {
                    ctx.line_has_guard = true;
                    if self.cur_lang == LangId::Rust
                        && c == b'?'
                        && matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted)
                    {
                        let delta = i64::from(ctx.pol == AtomPolarity::Added)
                            - i64::from(ctx.pol == AtomPolarity::Deleted);
                        self.bonds.ret_throw_delta =
                            self.bonds.ret_throw_delta.saturating_add(delta);
                    }
                }
                self.emit_base(aid, &ctx);
                (i, prev_dot) = (next_i, is_dot);
            }
            tok_idx += 1;
        }
        self.paren_commas_buf = paren_commas;
        self.paren_arity_buf = paren_arity;
    }

    fn classify_meta_atom(&self, t: &str) -> Option<u8> {
        if self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java {
            is_comment_or_import_atom(t)
        } else if is_comment_line(t, self.cur_lang, self.fs) {
            Some(110)
        } else if is_import_line(t, self.cur_lang, self.fs) {
            Some(111)
        } else {
            None
        }
    }

    fn consume_header_or_hunk(&mut self, line: &str) -> bool {
        if line.starts_with("diff --git ") {
            (
                self.in_hunk,
                self.hunk_old_rem,
                self.hunk_new_rem,
                self.saw_git_header,
            ) = (false, 0, 0, true);
            self.open_file(&parse_git_b_path(line));
            return true;
        }
        let at_header = !self.in_hunk || (self.hunk_old_rem == 0 && self.hunk_new_rem == 0);
        if at_header
            && !self.saw_git_header
            && let Some(rest) = line.strip_prefix("+++ ")
        {
            self.in_hunk = false;
            let trimmed = rest.split('\t').next().unwrap_or(rest);
            self.open_file(trimmed.strip_prefix("b/").unwrap_or(trimmed));
            return true;
        }
        if !self.in_file
            || line.is_empty()
            || (at_header
                && (line.starts_with("+++ ")
                    || line.starts_with("--- ")
                    || line.starts_with("index ")))
        {
            return true;
        }
        if line.starts_with("@@ ") {
            self.flush_hunk();
            (self.hunk_old_rem, self.hunk_new_rem) = parse_hunk_counts(line);
            self.in_hunk = true;
            self.hunks_seen = self.hunks_seen.saturating_add(1);
            self.push_boundary(ATOM_HUNK_BOUNDARY);
            return true;
        }
        !self.in_hunk
    }

    fn consume_line(&mut self, raw_line: &str) {
        self.total_lines += 1;
        let no_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if no_cr.len() > MAX_LINE_BYTES {
            self.truncated_flags |= TRUNC_LINE_BYTES;
        }
        let line = truncate_utf8(no_cr, MAX_LINE_BYTES);
        if self.consume_header_or_hunk(line) {
            return;
        }
        let Some(pol) = step_hunk_polarity(
            line.as_bytes()[0],
            &mut self.hunk_old_rem,
            &mut self.hunk_new_rem,
        ) else {
            return;
        };
        if pol != AtomPolarity::Context {
            if self.seen_lines >= MAX_VALENCE_DIFF_LINES {
                self.truncated_flags |= TRUNC_CHANGED_LINES;
                return;
            }
            self.seen_lines += 1;
        }
        let raw_body = &line[1..];
        let d_ind = line_indent_depth(raw_body);
        let t = raw_body.trim();
        if t.is_empty() {
            return;
        }
        let meta_aid = self.classify_meta_atom(t);
        if pol != AtomPolarity::Deleted && meta_aid != Some(110) {
            update_brace_depth(t, &mut self.cur_ctrl);
        }
        if let Some(aid) = meta_aid {
            self.atoms
                .record_atom(aid, pol, false, &mut self.truncated_flags);
            return;
        }
        if self.cur_role == FileRole::ProdJava && pol == AtomPolarity::Added && t.len() >= 4 {
            cap_bump(
                &mut self.atoms.add_line_hashes,
                fnv64_mix(t.as_bytes()),
                &mut self.truncated_flags,
            );
        }
        if (self.fs == FeatureSet::V10 || self.cur_lang == LangId::Java)
            && (t.contains("return") || t.contains("throw"))
        {
            let delta =
                i64::from(pol == AtomPolarity::Added) - i64::from(pol == AtomPolarity::Deleted);
            self.bonds.ret_throw_delta = self.bonds.ret_throw_delta.saturating_add(delta);
        }
        let is_sig = line_is_sig(t, d_ind, self.cur_lang, self.fs);
        let d_ctrl = self.cur_ctrl.max(d_ind).min(15);
        let ctx = LineCtx {
            pol,
            d_ind,
            d_ctrl,
            line_is_sig: is_sig,
            line_has_guard: false,
        };
        self.tokenize_code_line(t, ctx);
    }

    fn finish(mut self) -> ValenceExtraction {
        self.flush_file();
        let mut novel_q10 = [0i16; VALENCE_NOVEL_DIM];
        novel_q10[0..VALENCE_BONDS_DIM].copy_from_slice(&self.bonds.finalize_q10(self.fs));
        novel_q10[VALENCE_BONDS_DIM..VALENCE_BONDS_DIM + VALENCE_ATOMC_DIM]
            .copy_from_slice(&self.atoms.finalize_q10());
        ValenceExtraction {
            novel_q10,
            atom_seq: self.atom_seq,
            code_subwords: finalize_subwords(self.code_sw),
            path_subwords: finalize_subwords(self.path_sw),
            tot_atom_add: self.atoms.tot_add,
            tot_atom_del: self.atoms.tot_del,
            tot_atom_ctx: self.atoms.tot_ctx,
            files_seen: self.files_seen,
            hunks_seen: self.hunks_seen,
            truncated_flags: self.truncated_flags,
        }
    }
}

/// Extracts VALENCE v1.0 Pillar A Bonds, Pillar C Atom256 JSD/H1/H2/LZ4, `AtomToken` sequence,
/// and deterministic subword tables in a single bounded pure-integer pass (`FeatureSet::V10`).
pub fn extract_valence_diff(diff: &str) -> ValenceExtraction {
    extract_valence_diff_with_featureset(diff, FeatureSet::V10)
}

/// Extracts Pillar A Bonds, Pillar C Atom256 JSD/H1/H2/LZ4, `AtomToken` sequence, and subwords
/// under an explicit [`FeatureSet`].
pub fn extract_valence_diff_with_featureset(diff: &str, fs: FeatureSet) -> ValenceExtraction {
    let mut ext = ValenceExtractor::new(fs);
    let scan = if diff.len() > MAX_DIFF_SCAN_BYTES {
        ext.truncated_flags |= TRUNC_DIFF_BYTES;
        truncate_utf8(diff, MAX_DIFF_SCAN_BYTES)
    } else {
        diff
    };
    let sb = scan.as_bytes();
    let mut pos = 0usize;
    while pos < sb.len() {
        if ext.total_lines >= MAX_TOTAL_SCAN_LINES {
            ext.truncated_flags |= TRUNC_TOTAL_LINES;
            break;
        }
        let (end, next) = match sb[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (sb.len(), sb.len()),
        };
        ext.consume_line(&scan[pos..end]);
        pos = next;
    }
    ext.finish()
}
