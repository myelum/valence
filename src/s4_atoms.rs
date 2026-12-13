//! Pure-integer Stage-4 line atomization and pre/post hunk image analysis.
//!
//! Computes exact catch-swallow counts, unguarded dereferences, 5x5 class transition bigrams,
//! and exact half-integer Levy areas (`2 * Area`) matching `extract_stage4.cpp`.

use std::cmp::Ordering;

use crate::lang::{
    FeatureSet, LangId, char_literal_end, is_comment_line, is_import_line, is_lang_keyword,
};
use crate::math::{fnv64_mix, fnv64_pair};
use crate::scan::JAVA_KEYWORDS;
use crate::stats::MAX_DISTINCT_KEYS;

#[derive(Clone, Copy)]
pub(crate) struct S4Atom {
    pub hash: u64,
    pub cls: u8,
    pub is_ident: bool,
    pub is_kw: bool,
}

#[inline]
pub(crate) const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
pub(crate) const fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
pub(crate) fn is_lock_acq(tok: &str) -> bool {
    matches!(
        tok,
        "synchronized"
            | "lock"
            | "tryLock"
            | "lockInterruptibly"
            | "acquire"
            | "acquireUninterruptibly"
            | "await"
            | "wait"
    )
}

#[inline]
pub(crate) fn is_lock_rel(tok: &str) -> bool {
    matches!(
        tok,
        "unlock"
            | "release"
            | "close"
            | "finally"
            | "signal"
            | "signalAll"
            | "notify"
            | "notifyAll"
            | "countDown"
    )
}

#[inline]
pub(crate) fn is_lock_acq_for_lang(tok: &str, lang: LangId, fs: FeatureSet) -> bool {
    if fs == FeatureSet::V10 || lang == LangId::Java {
        return is_lock_acq(tok);
    }
    is_lock_acq(tok)
        || matches!(
            tok,
            "RLock"
                | "Lock"
                | "try_lock"
                | "pthread_mutex_lock"
                | "pthread_mutex_trylock"
                | "mtx_lock"
                | "uv_mutex_lock"
        )
}

#[inline]
pub(crate) fn is_lock_rel_for_lang(tok: &str, lang: LangId, fs: FeatureSet) -> bool {
    if fs == FeatureSet::V10 || lang == LangId::Java {
        return is_lock_rel(tok);
    }
    is_lock_rel(tok)
        || matches!(
            tok,
            "RUnlock"
                | "Unlock"
                | "defer"
                | "pthread_mutex_unlock"
                | "mtx_unlock"
                | "uv_mutex_unlock"
                | "free"
                | "fclose"
        )
}

#[inline]
pub(crate) fn trim_s4(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\r'])
}

#[inline]
pub(crate) fn is_ignorable_line(t: &str, lang: LangId, fs: FeatureSet) -> bool {
    t.len() < 4 || is_comment_line(t, lang, fs) || is_import_line(t, lang, fs)
}

pub(crate) fn parse_hunk_start_c(line: &str) -> u32 {
    let Some(plus) = line.find('+') else {
        return 0;
    };
    let mut start_c: u32 = 0;
    for &b in &line.as_bytes()[plus + 1..] {
        if b.is_ascii_digit() {
            start_c = start_c
                .saturating_mul(10)
                .saturating_add(u32::from(b - b'0'));
        } else {
            break;
        }
    }
    start_c
}

pub(crate) fn sorted_inter(a: &[u64], b: &[u64]) -> u64 {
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

pub(crate) fn rle_counts(raw: &mut [u64]) -> Vec<(u64, u32)> {
    if raw.is_empty() {
        return Vec::new();
    }
    raw.sort_unstable();
    let mut out = Vec::with_capacity(raw.len().min(MAX_DISTINCT_KEYS));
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
    out
}

pub(crate) fn lookup_sorted(pairs: &[(u64, u32)], cursor: &mut usize, key: u64) -> u32 {
    while *cursor < pairs.len() && pairs[*cursor].0 < key {
        *cursor += 1;
    }
    if *cursor < pairs.len() && pairs[*cursor].0 == key {
        pairs[*cursor].1
    } else {
        0
    }
}

#[derive(Default)]
pub(crate) struct HunkLines<'a> {
    pub pre: Vec<&'a str>,
    pub post: Vec<&'a str>,
    pub add: Vec<&'a str>,
    pub del: Vec<&'a str>,
    pub ctx: Vec<&'a str>,
}

impl HunkLines<'_> {
    pub fn clear(&mut self) {
        self.pre.clear();
        self.post.clear();
        self.add.clear();
        self.del.clear();
        self.ctx.clear();
    }
}

fn classify_ident_cls(
    tok: &str,
    lang: LangId,
    fs: FeatureSet,
    prev_dot: bool,
    next_byte: Option<u8>,
) -> u8 {
    let poly = fs == FeatureSet::V11 && lang != LangId::Java;
    if matches!(
        tok,
        "if" | "else" | "null" | "assert" | "Objects" | "Preconditions" | "Optional"
    ) || (poly
        && matches!(
            tok,
            "elif"
                | "match"
                | "select"
                | "None"
                | "Some"
                | "Ok"
                | "nil"
                | "undefined"
                | "NULL"
                | "nullptr"
                | "assert_eq"
                | "debug_assert"
                | "isinstance"
                | "hasattr"
                | "is_some"
                | "is_none"
                | "is_ok"
                | "is_err"
        ))
    {
        0
    } else if is_lock_acq_for_lang(tok, lang, fs)
        || is_lock_rel_for_lang(tok, lang, fs)
        || matches!(tok, "volatile" | "Lock" | "ReentrantLock")
        || (poly && matches!(tok, "Mutex" | "RwLock" | "RWMutex" | "unsafe" | "with"))
    {
        2
    } else if matches!(
        tok,
        "try" | "catch" | "throw" | "throws" | "Exception" | "Throwable"
    ) || (poly
        && matches!(
            tok,
            "except"
                | "raise"
                | "panic"
                | "recover"
                | "unwrap"
                | "expect"
                | "Err"
                | "Error"
                | "errno"
        ))
    {
        3
    } else if prev_dot || matches!(next_byte, Some(b'(' | b'[')) {
        1
    } else {
        5
    }
}

fn try_scan_s4_quoted(bytes: &[u8], i: usize, lang: LangId, fs: FeatureSet) -> Option<usize> {
    let c = bytes[i];
    let n = bytes.len();
    let full_quote = if fs == FeatureSet::V10 || lang == LangId::Java {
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
    if !full_quote {
        return None;
    }
    let mut j = i + 1;
    while j < n {
        if bytes[j] == b'\\' && j + 1 < n {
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

/// Tokenizes a single line into up to 48 Stage-4 structural atoms.
pub(crate) fn tokenize_line_atoms(line: &str, lang: LangId, fs: FeatureSet, out: &mut Vec<S4Atom>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let (mut i, mut prev_dot) = (0usize, false);
    while i < n && out.len() < 48 {
        let c = bytes[i];
        if (c == b'/' && i + 1 < n && bytes[i + 1] == b'/')
            || (fs == FeatureSet::V11 && lang == LangId::Python && c == b'#')
        {
            break;
        }
        if let Some(end_i) = try_scan_s4_quoted(bytes, i, lang, fs) {
            out.push(S4Atom {
                hash: fnv64_mix(b"STR_LIT"),
                cls: 5,
                is_ident: false,
                is_kw: true,
            });
            (prev_dot, i) = (false, end_i);
        } else if is_ident_start(c) {
            let mut j = i + 1;
            while j < n && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let tok = &line[i..j];
            let is_kw = if fs == FeatureSet::V10 || lang == LangId::Java {
                JAVA_KEYWORDS.binary_search(&tok).is_ok()
            } else {
                is_lang_keyword(tok, lang, fs)
            };
            let cls = classify_ident_cls(tok, lang, fs, prev_dot, bytes.get(j).copied());
            out.push(S4Atom {
                hash: fnv64_pair(b"T", tok.as_bytes()),
                cls,
                is_ident: true,
                is_kw,
            });
            (prev_dot, i) = (false, j);
        } else if c.is_ascii_digit() {
            let mut j = i + 1;
            while j < n && (is_ident_cont(bytes[j]) || bytes[j] == b'.') {
                j += 1;
            }
            out.push(S4Atom {
                hash: 0,
                cls: 4,
                is_ident: false,
                is_kw: true,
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
            let mut j = i + 1;
            if j < n && (bytes[j] == b'=' || bytes[j] == c || (c == b'-' && bytes[j] == b'>')) {
                j += 1;
            }
            out.push(S4Atom {
                hash: 0,
                cls: 4,
                is_ident: false,
                is_kw: true,
            });
            (prev_dot, i) = (false, j);
        } else {
            (prev_dot, i) = (false, i + 1);
        }
    }
}

#[derive(Default)]
pub(crate) struct ImageStats {
    pub catch_swallow: i64,
    pub unguarded_deref: i64,
    pub levy_ij_2x: i64,
    pub levy_jk_2x: i64,
    pub levy_ki_2x: i64,
    pub cls_bi: [i64; 25],
}

fn is_catch_swallow(lines: &[&str], li: usize, sv: &str, lang: LangId, fs: FeatureSet) -> bool {
    if fs == FeatureSet::V11
        && lang == LangId::Python
        && sv.starts_with("except")
        && sv.ends_with(':')
    {
        if li + 1 >= lines.len() {
            return false;
        }
        let nx = trim_s4(lines[li + 1]);
        return nx == "pass" || nx == "..." || nx.starts_with('#');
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
    let nx = trim_s4(lines[li + 1]);
    let swallow_body = nx == "}"
        || nx.starts_with("//")
        || nx.starts_with("LOG.")
        || nx.starts_with("log.")
        || nx.starts_with("logger.");
    swallow_body && (li + 2 >= lines.len() || trim_s4(lines[li + 2]) == "}" || nx == "}")
}

fn line_establishes_null_guard(sv: &str, lang: LangId, fs: FeatureSet) -> bool {
    if fs == FeatureSet::V10 || lang == LangId::Java {
        return sv.contains("null") && (sv.contains("if") || sv.contains('?'));
    }
    match lang {
        LangId::Rust => {
            (sv.contains("if let Some") || sv.contains("if let Ok"))
                || ((sv.contains("is_some") || sv.contains("is_none") || sv.contains("None"))
                    && (sv.contains("if") || sv.contains("match")))
        }
        LangId::Python => sv.contains("None") && (sv.contains("if") || sv.contains("elif")),
        LangId::Go => sv.contains("nil") && sv.contains("if"),
        LangId::TsJs => {
            (sv.contains("null") || sv.contains("undefined"))
                && (sv.contains("if") || sv.contains('?'))
                || sv.contains("?.")
        }
        LangId::CCpp => {
            (sv.contains("NULL") || sv.contains("nullptr"))
                && (sv.contains("if") || sv.contains('?'))
        }
        LangId::Java | LangId::Other => {
            sv.contains("null") && (sv.contains("if") || sv.contains('?'))
        }
    }
}

/// Analyzes a pre-image or post-image hunk slice into exact integer structural statistics.
pub(crate) fn analyze_hunk_image(
    lines: &[&str],
    lang: LangId,
    fs: FeatureSet,
    atoms: &mut Vec<S4Atom>,
    guarded: &mut Vec<u64>,
) -> ImageStats {
    let mut st = ImageStats::default();
    let (mut ci, mut cj, mut ck): (i64, i64, i64) = (0, 0, 0);
    let mut prev_cls: Option<usize> = None;
    guarded.clear();
    for (li, &raw) in lines.iter().enumerate() {
        let sv = trim_s4(raw);
        if sv.is_empty() {
            continue;
        }
        if is_catch_swallow(lines, li, sv, lang, fs) {
            st.catch_swallow += 1;
        }
        tokenize_line_atoms(sv, lang, fs, atoms);
        if line_establishes_null_guard(sv, lang, fs) {
            for a in atoms.iter() {
                if a.is_ident && !a.is_kw && !guarded.contains(&a.hash) {
                    guarded.push(a.hash);
                }
            }
        }
        for a in atoms.iter() {
            let c_idx = usize::from(a.cls);
            if c_idx < 5 {
                if let Some(p) = prev_cls {
                    st.cls_bi[p * 5 + c_idx] += 1;
                }
                prev_cls = Some(c_idx);
            }
            let (di, dj, dk) = (
                i64::from(a.cls == 0),
                i64::from(a.cls == 1),
                i64::from(a.cls == 2 || a.cls == 3),
            );
            if (di | dj | dk) != 0 {
                st.levy_ij_2x += ci * dj - cj * di;
                st.levy_jk_2x += cj * dk - ck * dj;
                st.levy_ki_2x += ck * di - ci * dk;
                (ci, cj, ck) = (ci + di, cj + dj, ck + dk);
            }
            if a.cls == 1 && a.is_ident && !a.is_kw && !guarded.contains(&a.hash) {
                st.unguarded_deref += 1;
            }
        }
    }
    st
}
