//! Public v1.x compatibility wrappers and single-pass unified `DiffStream` fused lexer.

use std::cell::RefCell;

use crate::diff::{classify_file, find_newline, parse_git_b_path, truncate_utf8};
use crate::intern::{
    BYTE_CLS, IDENT_CONT, OP1_LUT, PROP_IS_KW_ATOM, PROP_KW, PROP_NOVEL_GUARD, PROP_RET_THROW_V11,
    PROP_V05_GUARD, Workspace,
};
use crate::novel::{
    AtomMeta, AtomPolarity, MAX_DIFF_SCAN_BYTES, MAX_LINE_BYTES, MAX_TOTAL_SCAN_LINES,
    MAX_VALENCE_DIFF_LINES, TRUNC_ATOM_SEQ, TRUNC_DIFF_BYTES, TRUNC_DISTINCT_KEYS,
    TRUNC_TOTAL_LINES, ValenceExtraction, scan_op_atom_for_lang, scan_quoted_atom_for_lang,
};
use crate::s4::{ATOM_IS_IDENT, ATOM_IS_KW, S4Atom};
use crate::tables::{
    FeatureSet, FileRole, LangId, is_comment_line, is_import_line, keyword_atom_for_lang,
    number_atom, s4_charge_bits, verb_atom,
};
use crate::v05::MAX_V05_SCAN_LINES;

pub const VALENCE_FULL_DIM: usize = 184;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Full184Extraction {
    pub features_q10: [i16; VALENCE_FULL_DIM],
    pub novel: ValenceExtraction,
    pub truncated_flags: u8,
}

impl Full184Extraction {
    pub const fn is_truncated(&self) -> bool {
        self.truncated_flags != 0
    }
    pub const fn is_feature_truncated(&self) -> bool {
        (self.truncated_flags & !TRUNC_ATOM_SEQ) != 0
    }
}

thread_local! { static TLS_WS: RefCell<Workspace> = RefCell::new(Workspace::new()); }

pub(crate) fn with_tls_workspace<R>(f: impl FnOnce(&mut Workspace) -> R) -> R {
    TLS_WS.with(|cell| {
        if let Ok(mut ws) = cell.try_borrow_mut() {
            f(&mut ws)
        } else {
            f(&mut Workspace::new())
        }
    })
}

pub mod scan {
    pub use crate::diff::{classify_file, classify_role, parse_git_b_path};
    pub use crate::tables::{FeatureSet, FileInfo, FileRole, JAVA_KEYWORDS, LangId};
}

pub fn split_camel_lower(s: &str, out: &mut Vec<String>) {
    out.clear();
    let (b, mut i, n) = (s.as_bytes(), 0usize, s.len());
    while i < n {
        while i < n && !b[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut j = i;
        if b[i].is_ascii_digit() {
            while j < n && b[j].is_ascii_digit() {
                j += 1;
            }
        } else if b[i].is_ascii_uppercase() {
            j += 1;
            if j < n && b[j].is_ascii_uppercase() {
                while j < n && b[j].is_ascii_uppercase() {
                    if j + 1 < n && b[j + 1].is_ascii_lowercase() {
                        break;
                    }
                    j += 1;
                }
            } else {
                while j < n && b[j].is_ascii_lowercase() {
                    j += 1;
                }
            }
        } else {
            while j < n && b[j].is_ascii_lowercase() {
                j += 1;
            }
        }
        if j > i {
            let mut part = String::with_capacity(j - i);
            for &ch in &b[i..j] {
                part.push(ch.to_ascii_lowercase() as char);
            }
            out.push(part);
        }
        i = j;
    }
}

pub fn ident_to_atom(
    tok: &str,
    prev_dot: bool,
    next_lparen: bool,
    tmp_parts: &mut Vec<String>,
) -> u8 {
    ident_to_atom_for_lang(
        tok,
        prev_dot,
        next_lparen,
        LangId::Java,
        FeatureSet::V10,
        tmp_parts,
    )
}

pub fn ident_to_atom_for_lang(
    tok: &str,
    prev_dot: bool,
    next_lparen: bool,
    lang: LangId,
    fs: FeatureSet,
    tmp_parts: &mut Vec<String>,
) -> u8 {
    if let Some(kw) = keyword_atom_for_lang(tok, lang, fs) {
        tmp_parts.clear();
        return kw;
    }
    split_camel_lower(tok, tmp_parts);
    for p in tmp_parts.iter() {
        if let Some(vid) = verb_atom(p.as_str()) {
            return vid;
        }
    }
    let bytes = tok.as_bytes();
    let all_up = bytes.len() >= 2 && !bytes.iter().any(u8::is_ascii_lowercase);
    let len_bin: u8 = match bytes.len() {
        0..=3 => 0,
        4..=7 => 1,
        8..=14 => 2,
        _ => 3,
    };
    let parts_bin = tmp_parts.len().min(3) as u8;
    if all_up {
        return 161 + len_bin * 2 + u8::from(parts_bin > 1);
    }
    if bytes.first().is_some_and(u8::is_ascii_uppercase) {
        return 169 + len_bin * 4 + parts_bin;
    }
    if next_lparen {
        return (if prev_dot { 185 } else { 201 }) + len_bin * 4 + parts_bin;
    }
    (if prev_dot { 217 } else { 233 }) + len_bin * 4 + parts_bin
}

#[inline]
const fn is_s4_op_byte(c: u8) -> bool {
    matches!(
        c,
        b'=' | b'!' | b'<' | b'>' | b'&' | b'|' | b'+' | b'-' | b'*' | b'/' | b'%' | b'^' | b'?'
    )
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn scan_raw_subslice(
    ws: &mut Workspace,
    slice: &str,
    lang: LangId,
    fs: FeatureSet,
    is_add: bool,
    want_s4_rec: bool,
    want_v05: bool,
    want_s4_chg: bool,
    dq: &mut (u16, u16, u16),
) {
    if !(want_s4_rec || want_v05 || want_s4_chg) {
        return;
    }
    let (bytes, mut i) = (slice.as_bytes(), 0usize);
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let mut j = i + 1;
            while j < bytes.len() && IDENT_CONT[usize::from(bytes[j])] != 0 {
                j += 1;
            }
            let tok = &slice[i..j];
            if want_s4_rec || want_v05 {
                let (tid, _, ent) = ws.intern.lookup_with_props(tok, lang, fs, ws.seed);
                if want_s4_rec {
                    ws.s4
                        .record_fused_ident(is_add, tok, tid, ent.props, &mut ws.intern);
                }
                if want_v05 {
                    ws.v05
                        .record_fused_ident(is_add, tok, tid, ent.props, &mut ws.intern);
                }
                if want_s4_chg {
                    let b = ent.s4_chg_bits();
                    dq.0 += u16::from((b & 1) != 0);
                    dq.1 += u16::from((b & 2) != 0);
                    dq.2 += u16::from((b & 4) != 0);
                }
            } else {
                let b = s4_charge_bits(tok, lang, fs);
                dq.0 += u16::from((b & 1) != 0);
                dq.1 += u16::from((b & 2) != 0);
                dq.2 += u16::from((b & 4) != 0);
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

struct LexLineCfg {
    fs: FeatureSet,
    role: FileRole,
    lang: LangId,
    pol: AtomPolarity,
    d_ind: u8,
    d_ctrl: u8,
    is_sig: bool,
    need_seq: bool,
    full_outputs: bool,
    lead: usize,
    want_v05: bool,
    s4_active: bool,
    s4_rec: Option<usize>,
    s4_chg: Option<usize>,
}

/// Single unified code-line lexer driving `novel`, `s4`, and `v05` from ONE byte pass
/// and ONE 16-byte inline `Interner` lookup per identifier (zero code duplication).
#[inline(never)]
#[allow(clippy::too_many_lines)]
fn lex_code_line(ws: &mut Workspace, t: &str, cfg: LexLineCfg) {
    let (fs, role, lang, pol) = (cfg.fs, cfg.role, cfg.lang, cfg.pol);
    let is_v11 = fs == FeatureSet::V11;
    let is_chg = matches!(pol, AtomPolarity::Added | AtomPolarity::Deleted);
    let is_add = pol == AtomPolarity::Added;
    let want_s4_rec = cfg.s4_active && is_chg;
    let want_s4_atoms = cfg.s4_rec.is_some();
    let want_s4_chg = cfg.s4_chg.is_some();
    let need_s4_ids = matches!(role, FileRole::ProdJava | FileRole::TestJava);
    let poly_skip = is_v11 && lang != LangId::Java;
    let (bytes, seed) = (t.as_bytes(), ws.seed);

    let mut s4_buf = [S4Atom {
        start: 0,
        end: 0,
        cls: 0,
        flags: 0,
    }; 48];
    let (mut s4_n, mut s4_stop, mut s4_dot, mut s4_skip, mut nov_dot, mut tok_idx) =
        (0usize, false, false, 0usize, false, 0usize);
    let (mut has_guard, mut dq, mut atom_dq, mut has_eq, mut seq_cnt, mut i) = (
        false,
        (0u16, 0u16, 0u16),
        (0u8, 0u8, 0u8),
        false,
        0u32,
        0usize,
    );

    macro_rules! push_nov_base {
        ($aid:expr) => {{
            let a = $aid;
            ws.novel.push_atom_stream(a, pol, seed);
            if cfg.need_seq {
                ws.novel.push_seq(
                    a,
                    pol,
                    AtomMeta {
                        d_ind: cfg.d_ind,
                        d_ctrl: cfg.d_ctrl,
                        role: role as u8,
                        ..AtomMeta::default()
                    },
                );
            } else {
                seq_cnt += 1;
            }
        }};
    }

    while i < bytes.len() {
        let c = bytes[i];
        match BYTE_CLS[usize::from(c)] {
            0 => {
                s4_dot = false;
                i += 1;
                continue;
            }
            1 => {
                let mut j = i + 1;
                while j < bytes.len() && IDENT_CONT[usize::from(bytes[j])] != 0 {
                    j += 1;
                }
                let tok = &t[i..j];
                let (k, next_lp) = match bytes.get(j) {
                    Some(&b'(') => (j, true),
                    Some(&b' ') => {
                        let mut kk = j + 1;
                        while kk < bytes.len() && bytes[kk] == b' ' {
                            kk += 1;
                        }
                        (kk, bytes.get(kk) == Some(&b'('))
                    }
                    _ => (j, false),
                };
                if j - i == 1 {
                    let aid = if c.is_ascii_uppercase() {
                        170
                    } else {
                        (if c == b'_' { 233 } else { 234 })
                            - ((nov_dot as u8) << 4)
                            - ((next_lp as u8) << 5)
                    };
                    ws.novel.push_atom_stream(aid, pol, seed);
                    if cfg.need_seq {
                        let next_eq =
                            bytes.get(k) == Some(&b'=') && bytes.get(k + 1) != Some(&b'=');
                        ws.novel.push_seq(
                            aid,
                            pol,
                            AtomMeta {
                                d_ind: cfg.d_ind,
                                d_ctrl: cfg.d_ctrl,
                                role: role as u8,
                                has_guard,
                                next_eq,
                                next_lparen: next_lp,
                            },
                        );
                    } else {
                        seq_cnt += 1;
                    }
                    if want_s4_atoms && !s4_stop && s4_n < 48 {
                        let cls = if s4_dot || matches!(bytes.get(j).copied(), Some(b'(' | b'[')) {
                            atom_dq.0 += 1;
                            1
                        } else {
                            5
                        };
                        s4_buf[s4_n] = S4Atom {
                            start: (cfg.lead + i) as u16,
                            end: (cfg.lead + j) as u16,
                            cls,
                            flags: ATOM_IS_IDENT,
                        };
                        s4_n += 1;
                    }
                    (nov_dot, s4_dot, i) = (false, false, k);
                    tok_idx += 1;
                    continue;
                }
                let (tid, slot_idx, ent) = ws.intern.lookup_with_props(tok, lang, fs, seed);
                let props = ent.props;
                if cfg.need_seq && (props & PROP_NOVEL_GUARD) != 0 {
                    has_guard = true;
                }
                if poly_skip && (props & PROP_RET_THROW_V11) != 0 && is_chg {
                    ws.novel.bump_ret_throw(if is_add { 1 } else { -1 });
                }
                let aid = ent.atom_id(nov_dot, next_lp);
                ws.novel.push_atom_stream(aid, pol, seed);
                if cfg.need_seq {
                    let next_eq = bytes.get(k) == Some(&b'=') && bytes.get(k + 1) != Some(&b'=');
                    ws.novel.push_seq(
                        aid,
                        pol,
                        AtomMeta {
                            d_ind: cfg.d_ind,
                            d_ctrl: cfg.d_ctrl,
                            role: role as u8,
                            has_guard,
                            next_eq,
                            next_lparen: next_lp,
                        },
                    );
                } else {
                    seq_cnt += 1;
                }
                if (props & PROP_IS_KW_ATOM) == 0 && is_chg && role != FileRole::Doc {
                    if cfg.full_outputs {
                        ws.novel.bump_code_sw(pol, tok, tid, &ws.intern, seed);
                    } else {
                        let bit = 1u8 << (usize::from(is_add) * 4 + role as usize);
                        if (ent.sw_seen & bit) == 0 {
                            let ge2 = ws.intern.mark_sw_seen(slot_idx, tid, bit);
                            ws.novel.code_sw_ub =
                                ws.novel.code_sw_ub.saturating_add(u32::from(ge2));
                            if ws.novel.code_sw_ub > crate::novel::MAX_DISTINCT_KEYS as u32 {
                                ws.novel.sw_overflow_possible = true;
                            }
                        }
                    }
                }
                if role == FileRole::ProdJava && tok.len() >= 3 && (props & PROP_KW) == 0 {
                    let cls = ws.intern.ensure_mix_cls(tid, tok, &mut ws.mix_cls, seed);
                    ws.novel
                        .record_prod_ident(cls, bytes, k, tok_idx, pol, cfg.is_sig);
                }
                if want_s4_atoms && !s4_stop && s4_n < 48 {
                    let base = ent.s4_base_cls();
                    let cls = if base == 5
                        && (s4_dot || matches!(bytes.get(j).copied(), Some(b'(' | b'[')))
                    {
                        1
                    } else {
                        base
                    };
                    match cls {
                        1 => atom_dq.0 += 1,
                        0 => atom_dq.1 += 1,
                        3 => atom_dq.2 += 1,
                        _ => {}
                    }
                    s4_buf[s4_n] = S4Atom {
                        start: (cfg.lead + i) as u16,
                        end: (cfg.lead + j) as u16,
                        cls,
                        flags: ATOM_IS_IDENT
                            | if (props & PROP_KW) != 0 {
                                ATOM_IS_KW
                            } else {
                                0
                            },
                    };
                    s4_n += 1;
                }
                if want_s4_rec && (need_s4_ids || (props & PROP_V05_GUARD) != 0) {
                    ws.s4
                        .record_fused_ident(is_add, tok, tid, props, &mut ws.intern);
                }
                if cfg.want_v05 {
                    ws.v05
                        .record_fused_ident(is_add, tok, tid, props, &mut ws.intern);
                }
                if want_s4_chg {
                    let b = ent.s4_chg_bits();
                    dq.0 += u16::from((b & 1) != 0);
                    dq.1 += u16::from((b & 2) != 0);
                    dq.2 += u16::from((b & 4) != 0);
                }
                (nov_dot, s4_dot, i) = (false, false, k);
            }
            2 => {
                let mut d_end = i + 1;
                while d_end < bytes.len() && bytes[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                let mut j = d_end;
                while j < bytes.len()
                    && (IDENT_CONT[usize::from(bytes[j])] != 0 || bytes[j] == b'.')
                {
                    j += 1;
                }
                push_nov_base!(number_atom(&t[i..j]));
                if want_s4_atoms && !s4_stop && s4_n < 48 {
                    s4_buf[s4_n] = S4Atom {
                        start: (cfg.lead + i) as u16,
                        end: (cfg.lead + j) as u16,
                        cls: 4,
                        flags: ATOM_IS_KW,
                    };
                    s4_n += 1;
                }
                if j > d_end {
                    scan_raw_subslice(
                        ws,
                        &t[d_end..j],
                        lang,
                        fs,
                        is_add,
                        want_s4_rec,
                        cfg.want_v05,
                        want_s4_chg,
                        &mut dq,
                    );
                }
                (nov_dot, s4_dot, i) = (false, false, j);
            }
            3 => {
                if let Some((aid, nx)) = scan_quoted_atom_for_lang(bytes, i, lang, fs) {
                    push_nov_base!(aid);
                    if want_s4_atoms && !s4_stop && s4_n < 48 {
                        s4_buf[s4_n] = S4Atom {
                            start: (cfg.lead + i) as u16,
                            end: (cfg.lead + nx) as u16,
                            cls: 5,
                            flags: ATOM_IS_KW,
                        };
                        s4_n += 1;
                    }
                    if i + 1 < nx {
                        let sub = &t[i + 1..nx];
                        if !has_eq && sub.as_bytes().contains(&b'=') {
                            has_eq = true;
                        }
                        scan_raw_subslice(
                            ws,
                            sub,
                            lang,
                            fs,
                            is_add,
                            want_s4_rec && !poly_skip,
                            cfg.want_v05 && !poly_skip,
                            want_s4_chg,
                            &mut dq,
                        );
                    }
                    (nov_dot, s4_dot, i) = (false, false, nx);
                } else {
                    let (aid, is_dot, _, nx) = scan_op_atom_for_lang(bytes, i, lang, fs);
                    push_nov_base!(aid);
                    (nov_dot, s4_dot, i) = (is_dot, false, nx);
                }
            }
            5 => {
                let ch_len = t[i..].chars().next().map_or(1, char::len_utf8);
                push_nov_base!(106);
                (nov_dot, s4_dot, i) = (false, false, i + ch_len);
            }
            6 => {
                if (c == b'/' && bytes.get(i + 1) == Some(&b'/'))
                    || (is_v11 && lang == LangId::Python && c == b'#')
                {
                    if is_v11 {
                        let tail = &t[i..];
                        if !has_eq && tail.as_bytes().contains(&b'=') {
                            has_eq = true;
                        }
                        scan_raw_subslice(
                            ws,
                            tail,
                            lang,
                            fs,
                            is_add,
                            want_s4_rec && !poly_skip,
                            cfg.want_v05 && !poly_skip,
                            want_s4_chg,
                            &mut dq,
                        );
                        break;
                    }
                    s4_stop = true;
                }
                let (aid, is_dot, _, nx) = scan_op_atom_for_lang(bytes, i, lang, fs);
                push_nov_base!(aid);
                if want_s4_atoms && !s4_stop && i >= s4_skip && c == b'/' {
                    let s4_end = i + 1 + usize::from(bytes.get(i + 1) == Some(&b'='));
                    if s4_n < 48 {
                        s4_buf[s4_n] = S4Atom {
                            start: (cfg.lead + i) as u16,
                            end: (cfg.lead + s4_end) as u16,
                            cls: 4,
                            flags: ATOM_IS_KW,
                        };
                        s4_n += 1;
                    }
                    s4_skip = s4_end;
                }
                (nov_dot, s4_dot, i) = (is_dot, false, nx);
            }
            7 => {
                push_nov_base!(OP1_LUT[usize::from(c)]);
                let is_dot = c == b'.';
                (nov_dot, s4_dot, i) = (is_dot, is_dot, i + 1);
                if !is_dot {
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                }
            }
            _ => {
                if c == b'=' || bytes.get(i + 1) == Some(&b'=') {
                    has_eq = true;
                }
                let (aid, is_dot, is_op_g, nx) = scan_op_atom_for_lang(bytes, i, lang, fs);
                if is_v11 && is_op_g {
                    if cfg.need_seq {
                        has_guard = true;
                    }
                    if lang == LangId::Rust && c == b'?' && is_chg {
                        ws.novel.bump_ret_throw(if is_add { 1 } else { -1 });
                    }
                }
                push_nov_base!(aid);
                if poly_skip && c == b'?' {
                    let nb = bytes.get(i + 1).copied();
                    if lang == LangId::TsJs && matches!(nb, Some(b'.' | b'?')) {
                        let tag: &[u8] = if nb == Some(b'.') { b"?." } else { b"??" };
                        if want_s4_rec {
                            ws.s4.record_fused_qmark(is_add, tag);
                        }
                        if cfg.want_v05 {
                            ws.v05.record_fused_qmark(
                                is_add,
                                tag,
                                if nb == Some(b'?') { 2 } else { 0 },
                            );
                        }
                    } else if lang == LangId::Rust {
                        if want_s4_rec {
                            ws.s4.record_fused_qmark(is_add, b"?");
                        }
                        if cfg.want_v05 {
                            ws.v05.record_fused_qmark(is_add, b"?", 4);
                        }
                    }
                }
                if want_s4_atoms && !s4_stop {
                    if c == b'.' {
                        s4_dot = true;
                    } else if poly_skip
                        && lang == LangId::TsJs
                        && c == b'?'
                        && nx == i + 2
                        && bytes[i + 1] == b'.'
                    {
                        if i >= s4_skip && s4_n < 48 {
                            s4_buf[s4_n] = S4Atom {
                                start: (cfg.lead + i) as u16,
                                end: (cfg.lead + i + 1) as u16,
                                cls: 4,
                                flags: ATOM_IS_KW,
                            };
                            s4_n += 1;
                        }
                        s4_dot = true;
                    } else if poly_skip
                        && matches!(lang, LangId::Rust | LangId::TsJs)
                        && c == b'='
                        && nx == i + 2
                        && bytes[i + 1] == b'>'
                    {
                        if i >= s4_skip && s4_n < 48 {
                            s4_buf[s4_n] = S4Atom {
                                start: (cfg.lead + i) as u16,
                                end: (cfg.lead + i + 1) as u16,
                                cls: 4,
                                flags: ATOM_IS_KW,
                            };
                            s4_n += 1;
                        }
                        if s4_n < 48 {
                            s4_buf[s4_n] = S4Atom {
                                start: (cfg.lead + i + 1) as u16,
                                end: (cfg.lead + i + 2) as u16,
                                cls: 4,
                                flags: ATOM_IS_KW,
                            };
                            s4_n += 1;
                        }
                        s4_dot = false;
                    } else if poly_skip
                        && lang == LangId::Go
                        && c == b':'
                        && nx == i + 2
                        && bytes[i + 1] == b'='
                    {
                        if i + 1 >= s4_skip && s4_n < 48 {
                            s4_buf[s4_n] = S4Atom {
                                start: (cfg.lead + i + 1) as u16,
                                end: (cfg.lead + i + 2) as u16,
                                cls: 4,
                                flags: ATOM_IS_KW,
                            };
                            s4_n += 1;
                        }
                        s4_dot = false;
                    } else if i >= s4_skip && is_s4_op_byte(c) {
                        let s4_end = i
                            + 1
                            + usize::from(
                                i + 1 < bytes.len()
                                    && (bytes[i + 1] == b'='
                                        || bytes[i + 1] == c
                                        || (c == b'-' && bytes[i + 1] == b'>')),
                            );
                        if s4_n < 48 {
                            s4_buf[s4_n] = S4Atom {
                                start: (cfg.lead + i) as u16,
                                end: (cfg.lead + s4_end) as u16,
                                cls: 4,
                                flags: ATOM_IS_KW,
                            };
                            s4_n += 1;
                        }
                        (s4_skip, s4_dot) = (s4_end, false);
                    } else {
                        s4_dot = false;
                    }
                }
                (nov_dot, i) = (is_dot, nx);
            }
        }
        tok_idx += 1;
    }
    if seq_cnt > 0 {
        ws.novel.bump_seq_len_batch(seq_cnt);
    }
    if cfg.s4_active {
        if s4_n > 0 {
            ws.s4.extend_fused_atoms(&s4_buf[..s4_n]);
        }
        ws.s4
            .finish_fused_rec(cfg.s4_rec, cfg.s4_chg, dq.0, dq.1, dq.2, atom_dq, has_eq);
    }
}

fn try_fused_line(
    ws: &mut Workspace,
    no_cr: &str,
    pos: usize,
    end: usize,
    fs: FeatureSet,
    full_outputs: bool,
) -> bool {
    if no_cr.len() < 2 || no_cr.len() > MAX_LINE_BYTES || !ws.novel.in_hunk {
        return false;
    }
    let pfx = no_cr.as_bytes()[0];
    if !matches!(pfx, b'+' | b'-' | b' ') || no_cr.starts_with("+++") || no_cr.starts_with("---") {
        return false;
    }
    let s4_active = !ws.s4.done;
    if s4_active
        && (!ws.s4.in_hunk
            || ws.novel.cur_role != ws.s4.cur_role
            || ws.novel.cur_lang != ws.s4.cur_lang
            || ws.s4.seen_lines >= 4_000)
    {
        return false;
    }
    if pfx != b' ' {
        if ws.novel.seen_lines >= MAX_VALENCE_DIFF_LINES
            || ws.v05.cur_role != Some(ws.novel.cur_role)
            || ws.v05.cur_lang != ws.novel.cur_lang
        {
            return false;
        }
        if (pfx == b'+' && ws.novel.hunk_new_rem == 0)
            || (pfx == b'-' && ws.novel.hunk_old_rem == 0)
        {
            return false;
        }
    } else if ws.novel.hunk_old_rem == 0 || ws.novel.hunk_new_rem == 0 {
        return false;
    }

    let raw_body = &no_cr[1..];
    let t = raw_body.trim_ascii();
    if t.is_empty() {
        let _ = ws.v05.consume_line_defer(no_cr, None, ws.seed);
        if s4_active {
            let _ = ws.s4.prep_fused_line(pfx, pos + 1, end, t, None);
        }
        ws.novel.consume_empty_hunk_line(pfx);
        return true;
    }
    if !t.as_bytes()[0].is_ascii() || !t.as_bytes()[t.len() - 1].is_ascii() {
        return false;
    }
    let (role, lang) = (ws.novel.cur_role, ws.novel.cur_lang);
    if t.starts_with("*/") || is_comment_line(t, lang, fs) || is_import_line(t, lang, fs) {
        return false;
    }

    let (want_v05, v05_lh) = ws.v05.consume_fused_line(pfx, raw_body.len() as u64, t);
    let (s4_rec, s4_chg, lh) = if s4_active {
        ws.s4.prep_fused_line(pfx, pos + 1, end, t, v05_lh)
    } else {
        (None, None, v05_lh)
    };
    let Some((pol, d_ind, d_ctrl, is_sig, need_seq)) =
        ws.novel.prep_fused_line(pfx, raw_body, t, lh, ws.seed)
    else {
        return false;
    };
    let lead = raw_body.len() - raw_body.trim_ascii_start().len();
    lex_code_line(
        ws,
        t,
        LexLineCfg {
            fs,
            role,
            lang,
            pol,
            d_ind,
            d_ctrl,
            is_sig,
            need_seq,
            full_outputs,
            lead,
            want_v05,
            s4_active,
            s4_rec,
            s4_chg,
        },
    );
    true
}

fn consume_novel_only_line(
    ws: &mut Workspace,
    no_cr: &str,
    shared_git: Option<(&str, crate::FileInfo)>,
    fs: FeatureSet,
    full_outputs: bool,
) {
    let prep =
        ws.novel
            .consume_line_prep(no_cr, shared_git, &ws.mix_cls, &mut ws.path_ranges, ws.seed);
    if let Some((t, pol, d_ind, d_ctrl, is_sig, need_seq)) = prep {
        let (role, lang) = (ws.novel.cur_role, ws.novel.cur_lang);
        lex_code_line(
            ws,
            t,
            LexLineCfg {
                fs,
                role,
                lang,
                pol,
                d_ind,
                d_ctrl,
                is_sig,
                need_seq,
                full_outputs,
                lead: 0,
                want_v05: false,
                s4_active: false,
                s4_rec: None,
                s4_chg: None,
            },
        );
    }
}

fn run_novel_only(ws: &mut Workspace, scan: &str, fs: FeatureSet, full_outputs: bool) {
    let prev = ws.mix_cls.len();
    ws.novel.reset(fs, full_outputs, prev, scan.len() / 10);
    let (sb, mut pos) = (scan.as_bytes(), 0usize);
    while pos < sb.len() {
        if ws.novel.total_lines >= MAX_TOTAL_SCAN_LINES {
            ws.novel.truncated_flags |= TRUNC_TOTAL_LINES;
            break;
        }
        let (end, next) = match find_newline(sb, pos) {
            Some(nl) => (nl, nl + 1),
            None => (sb.len(), sb.len()),
        };
        let no_cr = scan[pos..end].strip_suffix('\r').unwrap_or(&scan[pos..end]);
        consume_novel_only_line(ws, no_cr, None, fs, full_outputs);
        pos = next;
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn extract_full184_into(
    ws: &mut Workspace,
    diff: &str,
    fs: FeatureSet,
    full_outputs: bool,
) -> ([i16; VALENCE_FULL_DIM], u8, u32, u32) {
    let mut trunc = 0u8;
    let scan = if diff.len() > MAX_DIFF_SCAN_BYTES {
        trunc |= TRUNC_DIFF_BYTES;
        truncate_utf8(diff, MAX_DIFF_SCAN_BYTES)
    } else {
        diff
    };
    ws.reset_for_diff(scan.len(), fs, full_outputs);
    let (sb, mut pos, mut novel_done, mut v05_done) = (scan.as_bytes(), 0usize, false, false);

    while pos < sb.len() {
        if !novel_done && ws.novel.total_lines >= MAX_TOTAL_SCAN_LINES {
            ws.novel.truncated_flags |= TRUNC_TOTAL_LINES;
            novel_done = true;
        }
        if !v05_done && ws.v05.total_lines >= MAX_V05_SCAN_LINES {
            ws.v05.truncated_flags |= TRUNC_TOTAL_LINES;
            v05_done = true;
        }
        if novel_done && v05_done && ws.s4.done {
            break;
        }
        let (end, next) = match find_newline(sb, pos) {
            Some(nl) => (nl, nl + 1),
            None => (sb.len(), sb.len()),
        };
        let raw = &scan[pos..end];
        let has_cr = raw.ends_with('\r');
        let no_cr = if has_cr { &raw[..raw.len() - 1] } else { raw };

        if !has_cr && !novel_done && !v05_done {
            if ws.s4.done
                && ws.novel.seen_lines >= MAX_VALENCE_DIFF_LINES
                && ws.v05.seen_lines >= 4_000
                && no_cr.len() <= MAX_LINE_BYTES
                && let Some(&b0) = no_cr.as_bytes().first()
                && (b0 == b'+' || b0 == b'-')
                && !no_cr.starts_with("+++")
                && !no_cr.starts_with("---")
                && ws.novel.skip_capped_changed_line(b0)
            {
                let _ = ws.v05.consume_fused_line(b0, (no_cr.len() - 1) as u64, "");
                pos = next;
                continue;
            }
            if try_fused_line(ws, no_cr, pos, end, fs, full_outputs) {
                pos = next;
                continue;
            }
        }

        let shared_git = no_cr.starts_with("diff --git ").then(|| {
            let bp = parse_git_b_path(no_cr);
            let (info, _) = classify_file(&bp, fs);
            (bp, info)
        });
        let shared_ref = shared_git.as_ref().map(|(p, i)| (p.as_ref(), *i));
        let shared_info = shared_git.as_ref().map(|(_, i)| *i);

        let v05_defer = if !v05_done {
            ws.v05.consume_line_defer(no_cr, shared_ref, ws.seed)
        } else {
            None
        };
        let fused_v05 = if !ws.s4.done {
            let sink = v05_defer.as_ref().map(|_| &mut ws.v05);
            ws.s4.consume_line(
                scan,
                pos,
                end,
                has_cr,
                shared_info,
                sink,
                &mut ws.intern,
                ws.seed,
            )
        } else {
            false
        };
        if let Some((body, is_add)) = v05_defer
            && !fused_v05
        {
            ws.v05.scan_deferred(body, is_add, &mut ws.intern, ws.seed);
        }
        if !novel_done {
            let nov_git = if no_cr.len() <= MAX_LINE_BYTES {
                shared_ref
            } else {
                None
            };
            consume_novel_only_line(ws, no_cr, nov_git, fs, full_outputs);
        }
        pos = next;
    }

    let (core_geo28, extra_geo32, v05_t) = ws.v05.finalize();
    let (s15_exact28, struct_lo28, struct_hi36, s4_t) = ws.s4.finalize(scan);
    let mut novel_q10 = ws.novel.finalize_q10(&ws.mix_cls, ws.seed);
    let mut novel_t = ws.novel.truncated_flags;

    if !full_outputs
        && ws.novel.sw_overflow_possible
        && ((trunc | v05_t | s4_t | novel_t) & TRUNC_DISTINCT_KEYS) == 0
    {
        run_novel_only(ws, scan, fs, true);
        novel_q10 = ws.novel.finalize_q10(&ws.mix_cls, ws.seed);
        novel_t = ws.novel.truncated_flags;
    }

    let mut features_q10 = [0i16; VALENCE_FULL_DIM];
    features_q10[0..28].copy_from_slice(&core_geo28);
    features_q10[28..56].copy_from_slice(&s15_exact28);
    features_q10[56..88].copy_from_slice(&extra_geo32);
    features_q10[88..116].copy_from_slice(&struct_lo28);
    features_q10[116..152].copy_from_slice(&struct_hi36);
    features_q10[152..184].copy_from_slice(&novel_q10);
    (
        features_q10,
        trunc | v05_t | s4_t | novel_t,
        ws.novel.files_seen,
        ws.novel.hunks_seen,
    )
}

pub fn extract_valence_diff(diff: &str) -> ValenceExtraction {
    extract_valence_diff_with_featureset(diff, FeatureSet::V10)
}

pub fn extract_valence_diff_with_featureset(diff: &str, fs: FeatureSet) -> ValenceExtraction {
    with_tls_workspace(|ws| {
        ws.intern.reset(diff.len() / 40);
        ws.mix_cls.reset(diff.len() / 40);
        let mut extra = 0u8;
        let scan = if diff.len() > MAX_DIFF_SCAN_BYTES {
            extra |= TRUNC_DIFF_BYTES;
            truncate_utf8(diff, MAX_DIFF_SCAN_BYTES)
        } else {
            diff
        };
        run_novel_only(ws, scan, fs, true);
        let mut ext = ws.novel.build_extraction(&ws.mix_cls, ws.seed);
        ext.truncated_flags |= extra;
        ext
    })
}

pub fn extract_full184_diff(diff: &str) -> Full184Extraction {
    extract_full184_diff_with_featureset(diff, FeatureSet::V10)
}

pub fn extract_full184_diff_with_featureset(diff: &str, fs: FeatureSet) -> Full184Extraction {
    with_tls_workspace(|ws| {
        let (features_q10, truncated_flags, _, _) = extract_full184_into(ws, diff, fs, true);
        let novel = ValenceExtraction {
            novel_q10: features_q10[152..184].try_into().unwrap_or([0; 32]),
            atom_seq: ws.novel.atom_seq_clone(),
            code_subwords: ws.novel.code_subwords_sorted(),
            path_subwords: ws.novel.path_subwords_sorted(),
            tot_atom_add: ws.novel.tot_add,
            tot_atom_del: ws.novel.tot_del,
            tot_atom_ctx: ws.novel.tot_ctx,
            files_seen: ws.novel.files_seen,
            hunks_seen: ws.novel.hunks_seen,
            truncated_flags: ws.novel.truncated_flags,
        };
        Full184Extraction {
            features_q10,
            novel,
            truncated_flags,
        }
    })
}
