//! Safe SWAR newline scanner, path role/language classifier, and git header utilities.

use std::borrow::Cow;

use crate::novel::{AtomPolarity, TRUNC_DIFF_BYTES};
use crate::tables::{FeatureSet, FileInfo, FileRole, LangId};

pub const MAX_GUARD_STDIN_BYTES: usize = 2 * 1024 * 1024;

#[inline]
pub(crate) fn find_newline(bytes: &[u8], start: usize) -> Option<usize> {
    let slice = bytes.get(start..)?;
    let (chunks, rem) = slice.as_chunks::<8>();
    for (ci, chunk) in chunks.iter().enumerate() {
        let x = u64::from_le_bytes(*chunk) ^ 0x0A0A_0A0A_0A0A_0A0A;
        let m = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if m != 0 {
            return Some(start + ci * 8 + (m.trailing_zeros() as usize >> 3));
        }
    }
    rem.iter()
        .position(|&b| b == b'\n')
        .map(|i| start + chunks.len() * 8 + i)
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

pub(crate) fn bounded_diff_text(diff: &[u8]) -> (Cow<'_, str>, u8) {
    let (slice, trunc) = if diff.len() > MAX_GUARD_STDIN_BYTES {
        let mut end = MAX_GUARD_STDIN_BYTES;
        let floor = end.saturating_sub(3);
        while end > floor && (diff[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        (&diff[..end], TRUNC_DIFF_BYTES)
    } else {
        (diff, 0u8)
    };
    let text = match std::str::from_utf8(slice) {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => String::from_utf8_lossy(slice),
    };
    (text, trunc)
}

fn has_test_dir(path: &str, poly: bool) -> bool {
    let mut it = path.split('/').peekable();
    while let Some(seg) = it.next() {
        if it.peek().is_some()
            && (seg.eq_ignore_ascii_case("test")
                || seg.eq_ignore_ascii_case("tests")
                || (poly
                    && (seg.eq_ignore_ascii_case("__tests__")
                        || seg.eq_ignore_ascii_case("benches"))))
        {
            return true;
        }
    }
    false
}

fn is_polyglot_test_path(path: &str, stem: &str) -> bool {
    if has_test_dir(path, true) {
        return true;
    }
    let b = stem.as_bytes();
    stem.eq_ignore_ascii_case("test")
        || stem.eq_ignore_ascii_case("conftest")
        || (b.len() >= 5 && b[..5].eq_ignore_ascii_case(b"test_"))
        || (b.len() >= 5 && b[b.len() - 5..].eq_ignore_ascii_case(b"_test"))
        || (b.len() >= 6 && b[b.len() - 6..].eq_ignore_ascii_case(b"_tests"))
        || (b.len() >= 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".spec"))
        || (b.len() >= 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".test"))
        || stem.starts_with("Test")
        || stem.ends_with("Test")
        || stem.ends_with("Tests")
        || stem.ends_with("TestCase")
}

fn ext_lower<const N: usize>(ext: &str, buf: &mut [u8; N]) -> Option<usize> {
    if ext.is_empty() || ext.len() > N {
        return None;
    }
    for (d, &s) in buf.iter_mut().zip(ext.as_bytes()) {
        *d = s.to_ascii_lowercase();
    }
    Some(ext.len())
}

pub fn classify_role(path: &str) -> (FileRole, &str) {
    let fname = path.rsplit('/').next().unwrap_or(path);
    let (stem, ext) = fname.rsplit_once('.').unwrap_or((fname, ""));
    if ext.eq_ignore_ascii_case("java") {
        let is_t = has_test_dir(path, false)
            || stem.starts_with("Test")
            || stem.ends_with("Test")
            || stem.ends_with("Tests")
            || stem.ends_with("IT")
            || stem.ends_with("TestCase");
        return (
            if is_t {
                FileRole::TestJava
            } else {
                FileRole::ProdJava
            },
            ext,
        );
    }
    let mut buf = [0u8; 12];
    let role = match ext_lower(ext, &mut buf).map(|n| &buf[..n]) {
        Some(
            b"xml" | b"properties" | b"yml" | b"yaml" | b"json" | b"gradle" | b"sh" | b"bat"
            | b"conf" | b"cfg" | b"ini" | b"toml" | b"proto" | b"thrift" | b"avsc" | b"sql"
            | b"cmake" | b"mk",
        ) => FileRole::Config,
        Some(
            b"md" | b"txt" | b"rst" | b"adoc" | b"html" | b"htm" | b"css" | b"svg" | b"png"
            | b"jpg" | b"gif" | b"pdf",
        ) => FileRole::Doc,
        _ => FileRole::OtherCode,
    };
    (role, ext)
}

#[cold]
#[must_use]
pub fn classify_file(path: &str, fs: FeatureSet) -> (FileInfo, &str) {
    let (legacy, ext) = classify_role(path);
    let mut buf = [0u8; 8];
    let lang = match ext_lower(ext, &mut buf).map(|n| &buf[..n]) {
        Some(b"java") => LangId::Java,
        Some(b"rs") => LangId::Rust,
        Some(b"py" | b"pyi") => LangId::Python,
        Some(b"go") => LangId::Go,
        Some(b"ts" | b"tsx" | b"js" | b"jsx" | b"mjs" | b"cjs") => LangId::TsJs,
        Some(b"c" | b"cc" | b"cpp" | b"cxx" | b"h" | b"hpp" | b"hxx") => LangId::CCpp,
        _ => LangId::Other,
    };
    if fs == FeatureSet::V10 || lang == LangId::Java {
        let is_source = matches!(legacy, FileRole::ProdJava | FileRole::TestJava);
        let is_test = legacy == FileRole::TestJava;
        return (
            FileInfo {
                role: legacy,
                lang: if is_source {
                    LangId::Java
                } else {
                    LangId::Other
                },
                is_source,
                is_test,
            },
            ext,
        );
    }
    if lang != LangId::Other {
        let fname = path.rsplit('/').next().unwrap_or(path);
        let stem = fname.rsplit_once('.').map_or(fname, |(s, _)| s);
        let is_test = is_polyglot_test_path(path, stem);
        return (
            FileInfo {
                role: if is_test {
                    FileRole::TestJava
                } else {
                    FileRole::ProdJava
                },
                lang,
                is_source: true,
                is_test,
            },
            ext,
        );
    }
    (
        FileInfo {
            role: legacy,
            lang: LangId::Other,
            is_source: false,
            is_test: false,
        },
        ext,
    )
}

#[cold]
fn unescape_c_quoted(s: &str) -> Option<(String, usize)> {
    let b = s.as_bytes();
    if b.first() != Some(&b'"') {
        return None;
    }
    let (mut out, mut i) = (Vec::with_capacity(b.len().saturating_sub(2)), 1usize);
    while i < b.len() {
        if b[i] == b'"' {
            return Some((
                String::from_utf8(out)
                    .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
                i + 1,
            ));
        }
        if b[i] == b'\\' && i + 1 < b.len() {
            let nx = b[i + 1];
            if i + 3 < b.len()
                && matches!(nx, b'0'..=b'7')
                && matches!(b[i + 2], b'0'..=b'7')
                && matches!(b[i + 3], b'0'..=b'7')
            {
                out.push(
                    (((u16::from(nx - b'0') << 6)
                        | (u16::from(b[i + 2] - b'0') << 3)
                        | u16::from(b[i + 3] - b'0'))
                        & 0xFF) as u8,
                );
                i += 4;
                continue;
            }
            out.push(match nx {
                b'"' => b'"',
                b'\\' => b'\\',
                b'a' => 0x07,
                b'b' => 0x08,
                b'f' => 0x0C,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'v' => 0x0B,
                o => o,
            });
            i += 2;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    None
}

#[cold]
pub fn parse_git_b_path(line: &str) -> Cow<'_, str> {
    let rest = line.strip_prefix("diff --git ").unwrap_or(line);
    if !rest.starts_with('"') && !rest.ends_with('"') && rest.len() >= 5 && rest.len() % 2 == 1 {
        let mid = rest.len() / 2;
        if rest.as_bytes()[mid] == b' '
            && let (Some(a), Some(b)) = (
                rest[..mid].strip_prefix("a/"),
                rest[mid + 1..].strip_prefix("b/"),
            )
            && a == b
        {
            return Cow::Borrowed(b);
        }
    }
    if rest.starts_with('"')
        && let Some((_, end)) = unescape_c_quoted(rest)
        && let Some(tail) = rest[end..].strip_prefix(' ')
    {
        if tail.starts_with('"')
            && let Some((raw, _)) = unescape_c_quoted(tail)
        {
            return Cow::Owned(raw.strip_prefix("b/").unwrap_or(&raw).to_owned());
        }
        return Cow::Borrowed(tail.strip_prefix("b/").unwrap_or(tail));
    }
    if rest.ends_with('"')
        && let Some(pos) = rest.find(" \"")
        && let Some((raw, _)) = unescape_c_quoted(&rest[pos + 1..])
    {
        return Cow::Owned(raw.strip_prefix("b/").unwrap_or(&raw).to_owned());
    }
    rest.split_once(" b/")
        .map_or(Cow::Borrowed(line), |(_, rhs)| Cow::Borrowed(rhs))
}

pub(crate) fn parse_hunk_counts(line: &str) -> (u32, u32) {
    let span = |tok: &str, pfx: char| -> Option<u32> {
        let r = tok.strip_prefix(pfx)?;
        match r.split_once(',') {
            Some((_, c)) => c.parse().ok(),
            None => Some(1),
        }
    };
    let mut parts = line.split_whitespace();
    let _ = parts.next();
    match (
        parts.next().and_then(|t| span(t, '-')),
        parts.next().and_then(|t| span(t, '+')),
    ) {
        (Some(o), Some(n)) => (o, n),
        _ => (u32::MAX, u32::MAX),
    }
}

pub(crate) fn parse_hunk_start_c(line: &str) -> u32 {
    let Some(plus) = line.find('+') else {
        return 0;
    };
    let mut v: u32 = 0;
    for &b in &line.as_bytes()[plus + 1..] {
        if b.is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add(u32::from(b - b'0'));
        } else {
            break;
        }
    }
    v
}

#[inline]
pub(crate) fn line_indent_depth(s: &str) -> u8 {
    let mut sp = 0u32;
    for b in s.bytes() {
        match b {
            b' ' => sp += 1,
            b'\t' => sp += 4,
            _ => break,
        }
    }
    (sp / 4).min(12) as u8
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
pub(crate) fn step_hunk_polarity(
    pfx: u8,
    old_rem: &mut u32,
    new_rem: &mut u32,
) -> Option<AtomPolarity> {
    match pfx {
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
