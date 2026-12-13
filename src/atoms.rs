//! Universal 256-Atom Periodic Table (`A_256`) and 4-byte packed `AtomToken`.
//!
//! Strictly zero repository-private strings and zero floating-point arithmetic.
//! Mirrors `extract_valence.cpp` (`VALENCE v1.0`) atom assignments deterministically.

use crate::lang::{FeatureSet, LangId, char_literal_end};

/// Maximum packed atom tokens retained per commit sequence.
pub const MAX_SEQ_TOKENS: usize = 2048;

/// Delimiter atom ID emitted at file boundaries (`diff --git`).
pub const ATOM_FILE_BOUNDARY: u8 = 254;

/// Delimiter atom ID emitted at hunk boundaries (`@@`).
pub const ATOM_HUNK_BOUNDARY: u8 = 255;

/// Line polarity encoded into bits `8..15` of [`AtomToken`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomPolarity {
    Context = 0,
    Added = 1,
    Deleted = 2,
    Header = 3,
}

/// Packed 4-byte universal diff token (`aid[0..7] | pol[8..15] | shell[16..23] | flags[24..29]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomToken(pub u32);

/// Structural context metadata packed into bits `16..29` of [`AtomToken`].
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
    pub const fn pack(aid: u8, pol: AtomPolarity, meta: AtomMeta) -> Self {
        let shell = ((meta.d_ind & 0x0F) as u32) | (((meta.d_ctrl & 0x0F) as u32) << 4);
        let flags = ((meta.role & 0x07) as u32)
            | (if meta.has_guard { 8 } else { 0 })
            | (if meta.next_eq { 16 } else { 0 })
            | (if meta.next_lparen { 32 } else { 0 });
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

/// Maps exact Java keywords and core stdlib types to atom IDs `1..=64`.
pub fn keyword_atom(tok: &str) -> Option<u8> {
    let id = match tok {
        "if" => 1,
        "else" => 2,
        "for" => 3,
        "while" => 4,
        "do" => 5,
        "switch" => 6,
        "case" => 7,
        "default" => 8,
        "try" => 9,
        "catch" => 10,
        "finally" => 11,
        "throw" => 12,
        "throws" => 13,
        "return" => 14,
        "break" => 15,
        "continue" => 16,
        "synchronized" => 17,
        "volatile" => 18,
        "final" => 19,
        "static" => 20,
        "public" => 21,
        "private" => 22,
        "protected" => 23,
        "class" => 24,
        "interface" => 25,
        "enum" => 26,
        "extends" => 27,
        "implements" => 28,
        "new" => 29,
        "null" => 30,
        "true" => 31,
        "false" => 32,
        "this" => 33,
        "super" => 34,
        "assert" => 35,
        "instanceof" => 36,
        "void" => 37,
        "boolean" => 38,
        "byte" => 39,
        "short" => 40,
        "int" => 41,
        "long" => 42,
        "float" => 43,
        "double" => 44,
        "char" => 45,
        "abstract" => 46,
        "transient" => 47,
        "native" => 48,
        "package" => 49,
        "import" => 50,
        "String" => 51,
        "Object" => 52,
        "List" => 53,
        "Map" => 54,
        "Set" => 55,
        "Optional" => 56,
        "Exception" => 57,
        "RuntimeException" => 58,
        "IOException" => 59,
        "IllegalArgumentException" => 60,
        "Override" => 61,
        "Deprecated" => 62,
        "Integer" => 63,
        "Long" => 64,
        _ => return None,
    };
    Some(id)
}

/// Maps polyglot keywords onto universal `1..=64` atom slots under [`FeatureSet::V11`],
/// keeping `V10` and `LangId::Java` scoped exclusively to [`keyword_atom`].
pub fn keyword_atom_for_lang(tok: &str, lang: LangId, fs: FeatureSet) -> Option<u8> {
    if fs == FeatureSet::V10 || matches!(lang, LangId::Java | LangId::Other) {
        return keyword_atom(tok);
    }
    if let Some(id) = keyword_atom(tok) {
        return Some(id);
    }
    let id = match tok {
        "elif" => 2,
        "loop" | "range" => 3,
        "match" | "select" => 6,
        "except" | "recover" => 10,
        "defer" | "with" => 11,
        "raise" | "panic" => 12,
        "yield" => 14,
        "fallthrough" => 16,
        "unsafe" | "async" | "await" | "go" | "chan" => 17,
        "mut" => 18,
        "const" | "let" | "var" | "readonly" | "constexpr" => 19,
        "pub" | "export" => 21,
        "struct" | "union" => 24,
        "trait" | "type" | "typedef" => 25,
        "impl" => 28,
        "make" | "Box" => 29,
        "None" | "nil" | "undefined" | "NULL" | "nullptr" => 30,
        "True" | "TRUE" => 31,
        "False" | "FALSE" => 32,
        "self" | "Self" | "cls" => 33,
        "fn" | "func" | "def" | "function" | "lambda" => 37,
        "bool" | "BOOL" => 38,
        "i32" | "u32" | "isize" | "usize" | "int32" | "uint32" | "int32_t" | "uint32_t"
        | "size_t" | "ssize_t" => 41,
        "i64" | "u64" | "int64" | "uint64" | "int64_t" | "uint64_t" => 42,
        "f32" | "f64" | "float32" | "float64" | "number" => 44,
        "use" | "from" | "mod" | "crate" | "namespace" => 50,
        "str" | "string" => 51,
        "Vec" | "Array" => 53,
        "Record" => 54,
        "Some" | "Ok" | "Option" | "Result" | "Promise" => 56,
        "Err" | "Error" | "TypeError" | "ValueError" => 57,
        _ => return None,
    };
    Some(id)
}

/// Maps universal operator and delimiter tokens to atom IDs `65..=106`.
pub fn op_atom(op: &str) -> u8 {
    match op {
        "==" => 65,
        "!=" => 66,
        "<=" => 67,
        ">=" => 68,
        "&&" => 69,
        "||" => 70,
        "->" => 71,
        "::" => 72,
        "+=" => 73,
        "-=" => 74,
        "*=" => 75,
        "/=" => 76,
        "++" => 77,
        "--" => 78,
        "<<" => 79,
        ">>" => 80,
        "=" => 81,
        "+" => 82,
        "-" => 83,
        "*" => 84,
        "/" => 85,
        "%" => 86,
        "&" => 87,
        "|" => 88,
        "^" => 89,
        "!" => 90,
        "~" => 91,
        "?" => 92,
        ":" => 93,
        "<" => 94,
        ">" => 95,
        "(" => 96,
        ")" => 97,
        "[" => 98,
        "]" => 99,
        "{" => 100,
        "}" => 101,
        ";" => 102,
        "," => 103,
        "." => 104,
        "@" => 105,
        _ => 106,
    }
}

/// Maps lowercased universal software engineering verb/subsystem subwords to atom IDs `113..=160`.
pub fn verb_atom(part: &str) -> Option<u8> {
    let id = match part {
        "lock" | "unlock" | "sync" | "atomic" | "mutex" | "latch" | "sem" => 113,
        "read" | "stream" | "buf" | "buffer" | "byte" => 114,
        "sock" | "socket" | "http" | "rpc" | "ipc" | "netty" | "conn" | "client" | "server" => 115,
        "thread" | "exec" | "executor" | "future" | "async" | "task" | "worker" | "pool" => 116,
        "check" | "valid" | "guard" | "verify" | "assert" | "precond" | "empty" => 117,
        "log" | "logger" | "debug" | "warn" | "info" | "trace" | "error" => 118,
        "get" | "fetch" | "load" | "find" | "lookup" | "select" => 119,
        "set" | "put" | "store" | "save" | "update" | "write" => 120,
        "add" | "append" | "push" | "insert" | "offer" | "create" => 121,
        "rem" | "remove" | "del" | "delete" | "pop" | "drop" | "clear" | "evict" => 122,
        "is" | "has" | "can" | "should" | "contains" | "exists" => 123,
        "size" | "len" | "length" | "count" | "num" | "max" | "min" | "limit" => 124,
        "init" | "open" | "begin" | "setup" | "build" => 125,
        "close" | "stop" | "shutdown" | "finish" | "release" | "dispose" => 126,
        "parse" | "encode" | "decode" | "serial" | "deserial" | "format" | "marshal" => 127,
        "cache" | "queue" | "deque" | "ring" | "heap" | "index" => 128,
        "tx" | "txn" | "transact" | "commit" | "rollback" | "wal" | "checkpoint" => 129,
        "sql" | "query" | "table" | "row" | "col" | "column" | "schema" | "partition" => 130,
        "compact" | "merge" | "split" | "flush" | "rebalance" | "replicate" | "leader" => 131,
        "timeout" | "retry" | "backoff" | "sleep" | "wait" | "delay" | "expire" | "ttl" => 132,
        "metric" | "stat" | "counter" | "gauge" | "timer" | "monitor" => 133,
        "conf" | "config" | "opt" | "option" | "prop" | "param" | "flag" => 134,
        "ctx" | "context" | "env" | "session" | "state" | "status" | "mode" => 135,
        "node" | "host" | "peer" | "cluster" | "broker" | "master" | "region" | "shard" => 136,
        "key" | "val" | "value" | "entry" | "record" | "msg" | "message" | "event" => 137,
        "file" | "path" | "dir" | "fs" | "disk" | "block" | "chunk" | "segment" => 138,
        "auth" | "token" | "perm" | "acl" | "sec" | "ssl" | "tls" | "kerb" => 139,
        "test" | "mock" | "stub" | "fake" | "dummy" | "bench" => 140,
        "handle" | "process" | "dispatch" | "route" | "schedule" | "submit" | "invoke" => 141,
        "copy" | "clone" | "swap" | "move" | "shift" | "reset" | "rewind" => 142,
        "iter" | "next" | "prev" | "cursor" | "scan" | "seek" | "skip" => 143,
        "map" | "filter" | "reduce" | "collect" | "sort" | "join" => 144,
        "fail" | "abort" | "cancel" | "reject" | "corrupt" | "invalid" | "illegal" => 145,
        "factory" | "builder" | "manager" | "service" | "provider" | "registry" | "impl" => 146,
        "req" | "request" | "resp" | "response" | "reply" | "ack" | "heartbeat" => 147,
        "mem" | "memory" | "alloc" | "free" | "gc" | "offheap" | "direct" => 148,
        "idx" | "pos" | "off" | "offset" | "start" | "end" | "range" | "span" => 149,
        "id" | "uid" | "uuid" | "name" | "tag" | "label" | "type" | "kind" => 150,
        "batch" | "bulk" | "group" | "window" | "frame" | "slice" => 151,
        "snap" | "snapshot" | "backup" | "restore" | "recover" | "replay" => 152,
        "compress" | "codec" | "crc" | "checksum" | "hash" | "digest" => 153,
        "notify" | "signal" | "listen" | "callback" | "watch" | "observer" => 154,
        "compare" | "equals" | "hashcode" | "tostring" | "match" => 155,
        "version" | "ver" | "epoch" | "gen" | "seq" | "ts" | "time" | "clock" => 156,
        "null" | "none" | "nil" | "default" | "unknown" | "missing" => 157,
        "result" | "res" | "ret" | "out" | "in" | "data" | "tmp" | "item" => 158,
        "err" | "exc" | "cause" | "reason" | "stack" | "throwable" => 159,
        "meta" | "header" | "footer" | "magic" | "proto" | "spec" => 160,
        _ => return None,
    };
    Some(id)
}

/// Splits an ASCII identifier into lowercased camelCase/snake_case/digit segments.
pub fn split_camel_lower(s: &str, out: &mut Vec<String>) {
    out.clear();
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0usize;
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

/// Maps an identifier to its universal 256-Atom Periodic Table ID (`1..=248`).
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

/// Language-aware identifier-to-atom mapper used under [`FeatureSet::V11`].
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
    let all_up = bytes.len() >= 2 && !bytes.iter().any(|c| c.is_ascii_lowercase());
    let len_bin: u8 = match bytes.len() {
        0..=3 => 0,
        4..=7 => 1,
        8..=14 => 2,
        _ => 3,
    };
    let parts_bin: u8 = tmp_parts.len().min(3) as u8;
    if all_up {
        return 161 + len_bin * 2 + u8::from(parts_bin > 1);
    }
    if bytes.first().is_some_and(u8::is_ascii_uppercase) {
        return 169 + len_bin * 4 + parts_bin;
    }
    if next_lparen {
        let base = if prev_dot { 185 } else { 201 };
        return base + len_bin * 4 + parts_bin;
    }
    if prev_dot {
        return 217 + len_bin * 4 + parts_bin;
    }
    233 + len_bin * 4 + parts_bin
}

/// Maps a numeric literal token to atom IDs `249..=253`.
#[inline]
pub fn number_atom(num: &str) -> u8 {
    if num == "0" {
        249
    } else if num == "1" {
        250
    } else if num.as_bytes().contains(&b'.') {
        251
    } else if num.len() <= 2 {
        252
    } else {
        253
    }
}

/// Returns `true` if `tok` is a universal guard/control/synchronization word.
pub fn is_guard_word(tok: &str) -> bool {
    matches!(
        tok,
        "if" | "else"
            | "null"
            | "try"
            | "catch"
            | "finally"
            | "throw"
            | "throws"
            | "synchronized"
            | "volatile"
            | "assert"
            | "instanceof"
            | "Lock"
            | "ReentrantLock"
            | "AtomicBoolean"
            | "AtomicInteger"
            | "AtomicLong"
            | "AtomicReference"
            | "ConcurrentHashMap"
            | "Optional"
            | "Objects"
            | "Preconditions"
            | "close"
            | "unlock"
            | "lock"
            | "await"
    )
}

pub(crate) fn scan_quoted_atom(bytes: &[u8], i: usize) -> (u8, usize) {
    let c = bytes[i];
    let mut j = i + 1;
    while j < bytes.len() && bytes[j] != c {
        j += 1 + usize::from(bytes[j] == b'\\' && j + 1 < bytes.len());
    }
    let aid = match (c, j.saturating_sub(i + 1)) {
        (b'\'', _) => 109,
        (_, 0) => 107,
        (_, 1..=12) => 108,
        _ => 112,
    };
    (aid, (j + 1).min(bytes.len()))
}

pub(crate) fn scan_quoted_atom_for_lang(
    bytes: &[u8],
    i: usize,
    lang: LangId,
    fs: FeatureSet,
) -> Option<(u8, usize)> {
    let c = bytes[i];
    if fs == FeatureSet::V10 {
        return (c == b'"' || c == b'\'').then(|| scan_quoted_atom(bytes, i));
    }
    if c == b'"' || c == b'`' {
        return Some(scan_quoted_atom(bytes, i));
    }
    if c == b'\'' {
        if matches!(lang, LangId::Python | LangId::TsJs) {
            return Some(scan_quoted_atom(bytes, i));
        }
        return char_literal_end(bytes, i).map(|end| (109, end));
    }
    None
}

pub(crate) fn scan_number_atom(t: &str, i: usize) -> (u8, usize) {
    let bytes = t.as_bytes();
    let mut j = i + 1;
    while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'.')) {
        j += 1;
    }
    (number_atom(&t[i..j]), j)
}

pub(crate) fn scan_op_atom(t: &str, i: usize) -> (u8, bool, usize) {
    let bytes = t.as_bytes();
    let c = bytes[i];
    let two = i + 1 < bytes.len()
        && ((bytes[i + 1] == b'='
            && matches!(c, b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/'))
            || (bytes[i + 1] == c && matches!(c, b'&' | b'|' | b'+' | b'-' | b'<' | b'>' | b':'))
            || (c == b'-' && bytes[i + 1] == b'>'));
    let j = i + 1 + usize::from(two);
    (op_atom(&t[i..j]), &t[i..j] == ".", j)
}

pub(crate) fn scan_op_atom_for_lang(
    t: &str,
    i: usize,
    lang: LangId,
    fs: FeatureSet,
) -> (u8, bool, bool, usize) {
    if fs == FeatureSet::V10 || lang == LangId::Java {
        let (aid, is_dot, next_i) = scan_op_atom(t, i);
        return (aid, is_dot, false, next_i);
    }
    let bytes = t.as_bytes();
    let c = bytes[i];
    let next = bytes.get(i + 1).copied();
    if c == b'?' && next == Some(b'.') && lang == LangId::TsJs {
        return (92, true, true, i + 2);
    }
    if c == b'?' && next == Some(b'?') && lang == LangId::TsJs {
        return (92, false, true, i + 2);
    }
    if c == b':' && next == Some(b'=') && lang == LangId::Go {
        return (81, false, false, i + 2);
    }
    if c == b'=' && next == Some(b'>') && matches!(lang, LangId::Rust | LangId::TsJs) {
        return (71, false, false, i + 2);
    }
    let (aid, is_dot, next_i) = scan_op_atom(t, i);
    let is_guard = c == b'?' && lang == LangId::Rust;
    (aid, is_dot, is_guard, next_i)
}
