//! Path role classification, Java keyword filter, and `diff --git` path unescaping.

use std::borrow::Cow;

pub use crate::lang::{FeatureSet, FileInfo, LangId, classify_file};

/// Path-derived file role used across VALENCE feature extractors.
///
/// Under [`FeatureSet::V11`], `ProdJava (0)` and `TestJava (1)` serve as the universal
/// production-source and test-source role slots (`FileRole::PROD_CODE` / `FileRole::TEST_CODE`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FileRole {
    ProdJava = 0,
    TestJava = 1,
    Config = 2,
    #[default]
    OtherCode = 3,
    Doc = 4,
}

impl FileRole {
    pub const PROD_CODE: Self = Self::ProdJava;
    pub const TEST_CODE: Self = Self::TestJava;

    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Sorted ASCII table of 67 Java keywords, literals, and standard type/annotation identifiers.
pub const JAVA_KEYWORDS: &[&str] = &[
    "Boolean",
    "Deprecated",
    "Exception",
    "IOException",
    "IllegalArgumentException",
    "Integer",
    "List",
    "Long",
    "Map",
    "Object",
    "Override",
    "RuntimeException",
    "Set",
    "String",
    "SuppressWarnings",
    "Test",
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "double",
    "else",
    "enum",
    "extends",
    "false",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "null",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "true",
    "try",
    "void",
    "volatile",
    "while",
];

fn is_test_path(path: &str, stem: &str) -> bool {
    let mut parts = path.split('/').peekable();
    while let Some(seg) = parts.next() {
        if parts.peek().is_some()
            && (seg.eq_ignore_ascii_case("test") || seg.eq_ignore_ascii_case("tests"))
        {
            return true;
        }
    }
    stem.starts_with("Test")
        || stem.ends_with("Test")
        || stem.ends_with("Tests")
        || stem.ends_with("IT")
        || stem.ends_with("TestCase")
}

fn match_ext_role(ext_raw: &str) -> FileRole {
    if ext_raw.is_empty() || ext_raw.len() > 12 {
        return FileRole::OtherCode;
    }
    let mut buf = [0u8; 12];
    for (dst, &src) in buf.iter_mut().zip(ext_raw.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    match &buf[..ext_raw.len()] {
        b"xml" | b"properties" | b"yml" | b"yaml" | b"json" | b"gradle" | b"sh" | b"bat"
        | b"conf" | b"cfg" | b"ini" | b"toml" | b"proto" | b"thrift" | b"avsc" | b"sql"
        | b"cmake" | b"mk" => FileRole::Config,
        b"md" | b"txt" | b"rst" | b"adoc" | b"html" | b"htm" | b"css" | b"svg" | b"png"
        | b"jpg" | b"gif" | b"pdf" => FileRole::Doc,
        _ => FileRole::OtherCode,
    }
}

/// Classifies a repository-relative path into its frozen `FileRole` and raw extension slice.
pub fn classify_role(path: &str) -> (FileRole, &str) {
    let fname = path.rsplit('/').next().unwrap_or(path);
    let (stem, ext_raw) = match fname.rsplit_once('.') {
        Some((s, e)) => (s, e),
        None => (fname, ""),
    };
    if ext_raw.eq_ignore_ascii_case("java") {
        let role = if is_test_path(path, stem) {
            FileRole::TestJava
        } else {
            FileRole::ProdJava
        };
        return (role, ext_raw);
    }
    (match_ext_role(ext_raw), ext_raw)
}

fn unescape_c_quoted(s: &str) -> Option<(String, usize)> {
    let b = s.as_bytes();
    if b.first() != Some(&b'"') {
        return None;
    }
    let mut out = Vec::with_capacity(b.len().saturating_sub(2));
    let mut i = 1;
    while i < b.len() {
        if b[i] == b'"' {
            let decoded = String::from_utf8(out)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
            return Some((decoded, i + 1));
        }
        if b[i] == b'\\' && i + 1 < b.len() {
            let next = b[i + 1];
            if i + 3 < b.len()
                && matches!(next, b'0'..=b'7')
                && matches!(b[i + 2], b'0'..=b'7')
                && matches!(b[i + 3], b'0'..=b'7')
            {
                let oct = (u16::from(next - b'0') << 6)
                    | (u16::from(b[i + 2] - b'0') << 3)
                    | u16::from(b[i + 3] - b'0');
                out.push(oct as u8);
                i += 4;
                continue;
            }
            let ch = match next {
                b'"' => b'"',
                b'\\' => b'\\',
                b'a' => 0x07,
                b'b' => 0x08,
                b'f' => 0x0C,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'v' => 0x0B,
                other => other,
            };
            out.push(ch);
            i += 2;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    None
}

/// Extracts the `b/` destination path from a `diff --git` header without corrupting
/// quoted filenames or paths containing embedded `" b/"`.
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
