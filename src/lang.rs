//! Versioned feature-set selector (`V10` vs `V11`), language identification (`LangId`),
//! polyglot source/test role promotion, and strictly sorted language-scoped keyword/guard tables.

use crate::scan::{FileRole, JAVA_KEYWORDS, classify_role};

/// Versioned feature extraction contract bound to `.valence1` model weights via `FLAG_FEATSET_V11`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureSet {
    /// Frozen VALENCE v1.0 Java-centric extractor (bit-exact with shipped v1.0 `.valence1` weights).
    #[default]
    V10 = 0,
    /// VALENCE v1.1 Polyglot extractor (multi-language roles, language-scoped tables, lexical arity).
    V11 = 1,
}

impl FeatureSet {
    /// Stable CLI/wire name (`"v10"` or `"v11"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V10 => "v10",
            Self::V11 => "v11",
        }
    }

    /// Parses `--featureset` CLI value (`"v10"` or `"v11"`).
    #[must_use]
    pub fn parse_cli(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("v10") {
            Some(Self::V10)
        } else if raw.eq_ignore_ascii_case("v11") {
            Some(Self::V11)
        } else {
            None
        }
    }
}

/// Source language detected from repository file path under [`FeatureSet::V11`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LangId {
    Java = 0,
    Rust = 1,
    Python = 2,
    Go = 3,
    TsJs = 4,
    CCpp = 5,
    #[default]
    Other = 6,
}

/// Path-derived role and language classification for a changed file in a unified diff.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileInfo {
    pub role: FileRole,
    pub lang: LangId,
    pub is_source: bool,
    pub is_test: bool,
}

/// Strictly sorted ASCII table of Rust keywords and core prelude types (`len >= 2`).
pub const RUST_KEYWORDS: &[&str] = &[
    "Box", "Err", "None", "Ok", "Option", "Result", "Self", "Some", "String", "Vec", "as", "async",
    "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false", "fn",
    "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
    "return", "self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use",
    "where", "while",
];

/// Strictly sorted ASCII table of Rust control, synchronization, and error-handling guards.
pub const RUST_GUARDS: &[&str] = &[
    "Arc",
    "Condvar",
    "Err",
    "Mutex",
    "None",
    "Ok",
    "OnceLock",
    "Option",
    "Result",
    "RwLock",
    "Some",
    "assert",
    "assert_eq",
    "assert_ne",
    "await",
    "break",
    "continue",
    "debug_assert",
    "debug_assert_eq",
    "else",
    "expect",
    "for",
    "if",
    "is_err",
    "is_none",
    "is_ok",
    "is_some",
    "lock",
    "loop",
    "match",
    "ok_or",
    "ok_or_else",
    "panic",
    "read",
    "return",
    "try_lock",
    "unlock",
    "unsafe",
    "unwrap",
    "unwrap_or",
    "unwrap_or_default",
    "unwrap_or_else",
    "while",
    "write",
];

/// Strictly sorted ASCII table of Python keywords, literals, and builtin exception types.
pub const PYTHON_KEYWORDS: &[&str] = &[
    "Exception",
    "False",
    "None",
    "True",
    "TypeError",
    "ValueError",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "cls",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "self",
    "try",
    "while",
    "with",
    "yield",
];

/// Strictly sorted ASCII table of Python control, lock, context-manager, and guard tokens.
pub const PYTHON_GUARDS: &[&str] = &[
    "Exception",
    "KeyError",
    "Lock",
    "None",
    "Optional",
    "RLock",
    "RuntimeError",
    "Semaphore",
    "TypeError",
    "ValueError",
    "acquire",
    "assert",
    "await",
    "break",
    "close",
    "continue",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "getattr",
    "hasattr",
    "if",
    "isinstance",
    "lock",
    "not",
    "raise",
    "release",
    "return",
    "try",
    "while",
    "with",
];

/// Strictly sorted ASCII table of Go keywords and builtin types/functions (excludes `err` so
/// unchecked `err := ...` assignments remain visible to unused-definition bond detectors).
pub const GO_KEYWORDS: &[&str] = &[
    "bool",
    "break",
    "byte",
    "case",
    "chan",
    "const",
    "continue",
    "default",
    "defer",
    "else",
    "error",
    "fallthrough",
    "false",
    "float32",
    "float64",
    "for",
    "func",
    "go",
    "goto",
    "if",
    "import",
    "int",
    "int32",
    "int64",
    "interface",
    "iota",
    "make",
    "map",
    "new",
    "nil",
    "package",
    "panic",
    "range",
    "recover",
    "return",
    "select",
    "string",
    "struct",
    "switch",
    "true",
    "type",
    "uint",
    "uint32",
    "uint64",
    "var",
];

/// Strictly sorted ASCII table of Go error, concurrency, and cleanup guard tokens.
pub const GO_GUARDS: &[&str] = &[
    "Close",
    "Context",
    "Done",
    "Err",
    "Lock",
    "Mutex",
    "Once",
    "RLock",
    "RUnlock",
    "RWMutex",
    "Unlock",
    "Wait",
    "WaitGroup",
    "break",
    "case",
    "chan",
    "close",
    "context",
    "continue",
    "defer",
    "else",
    "err",
    "for",
    "go",
    "goto",
    "if",
    "lock",
    "nil",
    "panic",
    "recover",
    "return",
    "select",
    "switch",
    "sync",
    "unlock",
];

/// Strictly sorted ASCII table of TypeScript and JavaScript keywords and core builtin types.
pub const TSJS_KEYWORDS: &[&str] = &[
    "Array",
    "Boolean",
    "Error",
    "Map",
    "Number",
    "Object",
    "Promise",
    "Record",
    "Set",
    "String",
    "any",
    "as",
    "async",
    "await",
    "boolean",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "debugger",
    "declare",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "from",
    "function",
    "if",
    "implements",
    "import",
    "in",
    "instanceof",
    "interface",
    "keyof",
    "let",
    "namespace",
    "new",
    "null",
    "number",
    "of",
    "private",
    "protected",
    "public",
    "readonly",
    "return",
    "static",
    "string",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "type",
    "typeof",
    "undefined",
    "unknown",
    "var",
    "void",
    "while",
    "yield",
];

/// Strictly sorted ASCII table of TypeScript and JavaScript nullability, async, and error guards.
pub const TSJS_GUARDS: &[&str] = &[
    "AbortController",
    "Error",
    "Promise",
    "TypeError",
    "assert",
    "async",
    "await",
    "break",
    "case",
    "catch",
    "close",
    "continue",
    "else",
    "finally",
    "for",
    "if",
    "instanceof",
    "null",
    "reject",
    "return",
    "switch",
    "throw",
    "try",
    "typeof",
    "undefined",
    "while",
];

/// Strictly sorted ASCII table of C and C++ keywords and fixed-width standard types.
pub const CCPP_KEYWORDS: &[&str] = &[
    "BOOL",
    "FALSE",
    "NULL",
    "TRUE",
    "alignas",
    "alignof",
    "auto",
    "bool",
    "break",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "constexpr",
    "continue",
    "default",
    "delete",
    "do",
    "double",
    "else",
    "enum",
    "explicit",
    "extern",
    "false",
    "float",
    "for",
    "friend",
    "goto",
    "if",
    "inline",
    "int",
    "int16_t",
    "int32_t",
    "int64_t",
    "int8_t",
    "long",
    "mutable",
    "namespace",
    "new",
    "noexcept",
    "nullptr",
    "operator",
    "override",
    "private",
    "protected",
    "public",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "size_t",
    "sizeof",
    "ssize_t",
    "static",
    "static_assert",
    "struct",
    "switch",
    "template",
    "this",
    "throw",
    "true",
    "try",
    "typedef",
    "typename",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "uint8_t",
    "union",
    "unsigned",
    "using",
    "virtual",
    "void",
    "volatile",
    "while",
];

/// Strictly sorted ASCII table of C and C++ pointer, memory, errno, and mutex guard tokens.
pub const CCPP_GUARDS: &[&str] = &[
    "EACCES",
    "EAGAIN",
    "EBUSY",
    "EINVAL",
    "EIO",
    "ENOENT",
    "ENOMEM",
    "ENOSPC",
    "EPERM",
    "ETIMEDOUT",
    "NULL",
    "abort",
    "assert",
    "atomic_load",
    "atomic_store",
    "break",
    "calloc",
    "case",
    "catch",
    "close",
    "continue",
    "else",
    "errno",
    "exit",
    "fclose",
    "for",
    "free",
    "goto",
    "if",
    "lock",
    "malloc",
    "memcpy",
    "memmove",
    "memset",
    "mtx_lock",
    "mtx_unlock",
    "nullptr",
    "pthread_mutex_lock",
    "pthread_mutex_trylock",
    "pthread_mutex_unlock",
    "realloc",
    "return",
    "sizeof",
    "static_assert",
    "switch",
    "throw",
    "try",
    "unlock",
    "uv_mutex_lock",
    "uv_mutex_unlock",
    "volatile",
    "while",
];

fn match_lang_ext(ext_raw: &str) -> LangId {
    if ext_raw.is_empty() || ext_raw.len() > 8 {
        return LangId::Other;
    }
    let mut buf = [0u8; 8];
    for (dst, &src) in buf.iter_mut().zip(ext_raw.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    match &buf[..ext_raw.len()] {
        b"java" => LangId::Java,
        b"rs" => LangId::Rust,
        b"py" | b"pyi" => LangId::Python,
        b"go" => LangId::Go,
        b"ts" | b"tsx" | b"js" | b"jsx" | b"mjs" | b"cjs" => LangId::TsJs,
        b"c" | b"cc" | b"cpp" | b"cxx" | b"h" | b"hpp" | b"hxx" => LangId::CCpp,
        _ => LangId::Other,
    }
}

fn is_polyglot_test_path(path: &str, stem: &str) -> bool {
    let mut parts = path.split('/').peekable();
    while let Some(seg) = parts.next() {
        if parts.peek().is_some()
            && (seg.eq_ignore_ascii_case("test")
                || seg.eq_ignore_ascii_case("tests")
                || seg.eq_ignore_ascii_case("__tests__")
                || seg.eq_ignore_ascii_case("benches"))
        {
            return true;
        }
    }
    let lower: Vec<u8> = stem.bytes().map(|b| b.to_ascii_lowercase()).collect();
    let ls = lower.as_slice();
    ls == b"test"
        || ls == b"conftest"
        || ls.starts_with(b"test_")
        || ls.ends_with(b"_test")
        || ls.ends_with(b"_tests")
        || ls.ends_with(b".spec")
        || ls.ends_with(b".test")
        || stem.starts_with("Test")
        || stem.ends_with("Test")
        || stem.ends_with("Tests")
        || stem.ends_with("TestCase")
}

/// Classifies a repository-relative path under `fs`, preserving 100% legacy behavior for `V10`
/// and `LangId::Java` while promoting polyglot source/test files under `V11`.
#[must_use]
pub fn classify_file(path: &str, fs: FeatureSet) -> (FileInfo, &str) {
    let (legacy_role, ext_raw) = classify_role(path);
    let fname = path.rsplit('/').next().unwrap_or(path);
    let stem = fname.rsplit_once('.').map_or(fname, |(s, _)| s);
    let lang = match_lang_ext(ext_raw);
    if fs == FeatureSet::V10 || lang == LangId::Java {
        let is_source = matches!(legacy_role, FileRole::ProdJava | FileRole::TestJava);
        let is_test = legacy_role == FileRole::TestJava;
        let out_lang = if is_source {
            LangId::Java
        } else {
            LangId::Other
        };
        return (
            FileInfo {
                role: legacy_role,
                lang: out_lang,
                is_source,
                is_test,
            },
            ext_raw,
        );
    }
    if lang != LangId::Other {
        let is_test = is_polyglot_test_path(path, stem);
        let role = if is_test {
            FileRole::TestJava
        } else {
            FileRole::ProdJava
        };
        return (
            FileInfo {
                role,
                lang,
                is_source: true,
                is_test,
            },
            ext_raw,
        );
    }
    (
        FileInfo {
            role: legacy_role,
            lang: LangId::Other,
            is_source: false,
            is_test: false,
        },
        ext_raw,
    )
}

/// Language-scoped keyword membership (`O(log K)` binary search on static tables).
#[inline]
#[must_use]
pub fn is_lang_keyword(tok: &str, lang: LangId, fs: FeatureSet) -> bool {
    if !(2..=26).contains(&tok.len()) {
        return false;
    }
    if fs == FeatureSet::V10 {
        return JAVA_KEYWORDS.binary_search(&tok).is_ok();
    }
    let table = match lang {
        LangId::Java | LangId::Other => JAVA_KEYWORDS,
        LangId::Rust => RUST_KEYWORDS,
        LangId::Python => PYTHON_KEYWORDS,
        LangId::Go => GO_KEYWORDS,
        LangId::TsJs => TSJS_KEYWORDS,
        LangId::CCpp => CCPP_KEYWORDS,
    };
    table.binary_search(&tok).is_ok()
}

/// Language-scoped guard token membership (`O(log K)` binary search on static tables).
#[inline]
#[must_use]
pub fn is_lang_guard(tok: &str, lang: LangId, fs: FeatureSet, legacy_v05: &[&str]) -> bool {
    if !(2..=26).contains(&tok.len()) {
        return false;
    }
    if fs == FeatureSet::V10 {
        return legacy_v05.binary_search(&tok).is_ok();
    }
    let table = match lang {
        LangId::Java | LangId::Other => legacy_v05,
        LangId::Rust => RUST_GUARDS,
        LangId::Python => PYTHON_GUARDS,
        LangId::Go => GO_GUARDS,
        LangId::TsJs => TSJS_GUARDS,
        LangId::CCpp => CCPP_GUARDS,
    };
    table.binary_search(&tok).is_ok()
}

/// Returns `true` if a trimmed diff line is a line/block comment in `lang`.
#[inline]
#[must_use]
pub fn is_comment_line(trimmed: &str, lang: LangId, fs: FeatureSet) -> bool {
    let c_style = trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with("*/")
        || trimmed.starts_with('*');
    if fs == FeatureSet::V10 {
        return c_style;
    }
    match lang {
        LangId::Python => trimmed.starts_with('#'),
        _ => c_style,
    }
}

/// Returns `true` if a trimmed diff line is an import/module/preprocessor header in `lang`.
#[inline]
#[must_use]
pub fn is_import_line(trimmed: &str, lang: LangId, fs: FeatureSet) -> bool {
    let java_imp = trimmed.starts_with("import ") || trimmed.starts_with("package ");
    if fs == FeatureSet::V10 {
        return java_imp;
    }
    match lang {
        LangId::Java | LangId::Go | LangId::Other => java_imp,
        LangId::Rust => {
            trimmed.starts_with("use ")
                || trimmed.starts_with("pub use ")
                || trimmed.starts_with("extern crate ")
        }
        LangId::Python => trimmed.starts_with("import ") || trimmed.starts_with("from "),
        LangId::TsJs => java_imp || (trimmed.starts_with("export ") && trimmed.contains(" from ")),
        LangId::CCpp => {
            trimmed.starts_with("#include ")
                || trimmed.starts_with("#include<")
                || trimmed.starts_with("#pragma ")
        }
    }
}

/// Detects function/method declaration lines across Java, Rust, Go, Python, TS/JS, and C/C++.
#[inline]
#[must_use]
pub fn line_is_sig(trimmed: &str, d_ind: u8, lang: LangId, fs: FeatureSet) -> bool {
    let java_sig = trimmed.starts_with("public ")
        || trimmed.starts_with("protected ")
        || trimmed.starts_with("private ");
    if fs == FeatureSet::V10 || lang == LangId::Java {
        return java_sig;
    }
    match lang {
        LangId::Rust => {
            trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("async fn ")
                || trimmed.starts_with("pub async fn ")
                || trimmed.starts_with("const fn ")
                || trimmed.starts_with("pub const fn ")
                || trimmed.starts_with("unsafe fn ")
                || trimmed.starts_with("pub unsafe fn ")
                || (trimmed.starts_with("pub(") && trimmed.contains(") fn "))
                || (trimmed.starts_with("pub(") && trimmed.contains(") async fn "))
        }
        LangId::Python => trimmed.starts_with("def ") || trimmed.starts_with("async def "),
        LangId::Go => trimmed.starts_with("func "),
        LangId::TsJs => {
            java_sig
                || trimmed.starts_with("function ")
                || trimmed.starts_with("async function ")
                || trimmed.starts_with("export function ")
                || trimmed.starts_with("export async function ")
                || trimmed.starts_with("export default function ")
        }
        LangId::CCpp => {
            d_ind == 0
                && trimmed.contains('(')
                && (trimmed.ends_with('{') || trimmed.ends_with(')'))
                && !trimmed.starts_with('#')
                && !trimmed.starts_with("if ")
                && !trimmed.starts_with("if(")
                && !trimmed.starts_with("for ")
                && !trimmed.starts_with("for(")
                && !trimmed.starts_with("while ")
                && !trimmed.starts_with("while(")
                && !trimmed.starts_with("switch ")
                && !trimmed.starts_with("return ")
        }
        LangId::Java | LangId::Other => java_sig,
    }
}

/// If `bytes[i] == b'\''` starts a valid char literal (`'x'` or `'\...'`), returns the byte index
/// immediately after the closing `'`; returns `None` for Rust lifetimes (`'a`, `'static`, `'_`).
#[must_use]
pub fn char_literal_end(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'\'') {
        return None;
    }
    if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
        return None;
    }
    let next = *bytes.get(i + 1)?;
    if next == b'\\' {
        let mut j = i + 2;
        let lim = (i + 14).min(bytes.len());
        while j < lim {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            j += 1;
        }
        return None;
    }
    if next == b'\'' || next == b'\n' || next == b'\r' {
        return None;
    }
    let ch_len = if next < 0x80 {
        1
    } else if (next & 0xE0) == 0xC0 {
        2
    } else if (next & 0xF0) == 0xE0 {
        3
    } else {
        4
    };
    if bytes.get(i + 1 + ch_len) == Some(&b'\'') {
        Some(i + 2 + ch_len)
    } else {
        None
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::full184::V05_GUARD_TOKENS;
    use crate::s4_exact::COMMON_SKIP_ID;

    #[test]
    fn tables_sorted_dedup() {
        let tables: &[(&str, &[&str])] = &[
            ("JAVA_KEYWORDS", JAVA_KEYWORDS),
            ("V05_GUARD_TOKENS", V05_GUARD_TOKENS),
            ("COMMON_SKIP_ID", COMMON_SKIP_ID),
            ("RUST_KEYWORDS", RUST_KEYWORDS),
            ("RUST_GUARDS", RUST_GUARDS),
            ("PYTHON_KEYWORDS", PYTHON_KEYWORDS),
            ("PYTHON_GUARDS", PYTHON_GUARDS),
            ("GO_KEYWORDS", GO_KEYWORDS),
            ("GO_GUARDS", GO_GUARDS),
            ("TSJS_KEYWORDS", TSJS_KEYWORDS),
            ("TSJS_GUARDS", TSJS_GUARDS),
            ("CCPP_KEYWORDS", CCPP_KEYWORDS),
            ("CCPP_GUARDS", CCPP_GUARDS),
        ];
        for &(name, tbl) in tables {
            assert!(!tbl.is_empty(), "table {name} must not be empty");
            for (idx, pair) in tbl.windows(2).enumerate() {
                assert!(
                    pair[0] < pair[1],
                    "table {name} not strictly sorted/dedup at {idx}: {:?} >= {:?}",
                    pair[0],
                    pair[1]
                );
            }
            for &entry in tbl {
                assert_eq!(entry.trim(), entry, "whitespace in {name} entry {entry:?}");
                assert!(
                    tbl.binary_search(&entry).is_ok(),
                    "binary_search failed on {name} entry {entry:?}"
                );
            }
        }
    }
}
