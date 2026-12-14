//! Zero-relocation compile-time `u32` hash tables (`4 B/slot`) and Bloom pre-filters.

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureSet {
    #[default]
    V10 = 0,
    V11 = 1,
}

impl FeatureSet {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V10 => "v10",
            Self::V11 => "v11",
        }
    }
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileInfo {
    pub role: FileRole,
    pub lang: LangId,
    pub is_source: bool,
    pub is_test: bool,
}

#[rustfmt::skip]
pub const JAVA_KEYWORDS: &[&str] = &[
    "Boolean", "Deprecated", "Exception", "IOException", "IllegalArgumentException", "Integer",
    "List", "Long", "Map", "Object", "Override", "RuntimeException", "Set", "String",
    "SuppressWarnings", "Test", "abstract", "assert", "boolean", "break", "byte", "case", "catch",
    "char", "class", "const", "continue", "default", "double", "else", "enum", "extends", "false",
    "final", "finally", "float", "for", "goto", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "null", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this", "throw",
    "throws", "transient", "true", "try", "void", "volatile", "while",
];

// Flat zero-relocation word blobs (0 bytes in .rela.dyn / .data.rel.ro).
const JAVA_KW_B: &[u8] = b"Boolean Deprecated Exception IOException IllegalArgumentException Integer List Long Map Object Override RuntimeException Set String SuppressWarnings Test abstract assert boolean break byte case catch char class const continue default double else enum extends false final finally float for goto implements import instanceof int interface long native new null package private protected public return short static strictfp super switch synchronized this throw throws transient true try void volatile while";
const RUST_KW_B: &[u8] = b"Box Err None Ok Option Result Self Some String Vec as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self static struct super trait true type unsafe use where while";
const PY_KW_B: &[u8] = b"Exception False None True TypeError ValueError and as assert async await break class cls continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return self try while with yield";
const GO_KW_B: &[u8] = b"bool break byte case chan const continue default defer else error fallthrough false float32 float64 for func go goto if import int int32 int64 interface iota make map new nil package panic range recover return select string struct switch true type uint uint32 uint64 var";
const TSJS_KW_B: &[u8] = b"Array Boolean Error Map Number Object Promise Record Set String any as async await boolean break case catch class const continue debugger declare default delete do else enum export extends false finally for from function if implements import in instanceof interface keyof let namespace new null number of private protected public readonly return static string super switch this throw true try type typeof undefined unknown var void while yield";
const CCPP_KW_B: &[u8] = b"BOOL FALSE NULL TRUE alignas alignof auto bool break case catch char class const constexpr continue default delete do double else enum explicit extern false float for friend goto if inline int int16_t int32_t int64_t int8_t long mutable namespace new noexcept nullptr operator override private protected public register restrict return short signed size_t sizeof ssize_t static static_assert struct switch template this throw true try typedef typename uint16_t uint32_t uint64_t uint8_t union unsigned using virtual void volatile while";

const V05_G_B: &[u8] = b"AtomicBoolean AtomicInteger AtomicLong AtomicReference CompletableFuture ConcurrentHashMap CountDownLatch ExecutorService Future Lock Objects Optional Preconditions ReentrantLock Semaphore assert await break case catch close continue else finally for if instanceof lock new notify null return signal switch synchronized throw throws try unlock volatile wait while";
const RUST_G_B: &[u8] = b"Arc Condvar Err Mutex None Ok OnceLock Option Result RwLock Some assert assert_eq assert_ne await break continue debug_assert debug_assert_eq else expect for if is_err is_none is_ok is_some lock loop match ok_or ok_or_else panic read return try_lock unlock unsafe unwrap unwrap_or unwrap_or_default unwrap_or_else while write";
const PY_G_B: &[u8] = b"Exception KeyError Lock None Optional RLock RuntimeError Semaphore TypeError ValueError acquire assert await break close continue elif else except finally for getattr hasattr if isinstance lock not raise release return try while with";
const GO_G_B: &[u8] = b"Close Context Done Err Lock Mutex Once RLock RUnlock RWMutex Unlock Wait WaitGroup break case chan close context continue defer else err for go goto if lock nil panic recover return select switch sync unlock";
const TSJS_G_B: &[u8] = b"AbortController Error Promise TypeError assert async await break case catch close continue else finally for if instanceof null reject return switch throw try typeof undefined while";
const CCPP_G_B: &[u8] = b"EACCES EAGAIN EBUSY EINVAL EIO ENOENT ENOMEM ENOSPC EPERM ETIMEDOUT NULL abort assert atomic_load atomic_store break calloc case catch close continue else errno exit fclose for free goto if lock malloc memcpy memmove memset mtx_lock mtx_unlock nullptr pthread_mutex_lock pthread_mutex_trylock pthread_mutex_unlock realloc return sizeof static_assert switch throw try unlock uv_mutex_lock uv_mutex_unlock volatile while";

const COMMON_SKIP_B: &[u8] = b"LOG LOGGER add buf bytes conf config context ctx data end equals err get hashCode id idx in key len length log logger msg name off out pos put res result ret sb set size start tmp toString val value";
const GUARD_WORDS_B: &[u8] = b"AtomicBoolean AtomicInteger AtomicLong AtomicReference ConcurrentHashMap Lock Objects Optional Preconditions ReentrantLock assert await catch close else finally if instanceof lock null synchronized throw throws try unlock volatile";
const LOCK_ACQ_V10_B: &[u8] =
    b"acquire acquireUninterruptibly await lock lockInterruptibly synchronized tryLock wait";
const LOCK_ACQ_V11_B: &[u8] =
    b"Lock RLock mtx_lock pthread_mutex_lock pthread_mutex_trylock try_lock uv_mutex_lock";
const LOCK_REL_V10_B: &[u8] =
    b"close countDown finally notify notifyAll release signal signalAll unlock";
const LOCK_REL_V11_B: &[u8] =
    b"RUnlock Unlock defer fclose free mtx_unlock pthread_mutex_unlock uv_mutex_unlock";
const KW_JAVA_G: &[u8] = b"if|else|for|while|do|switch|case|default|try|catch|finally|throw|throws|return|break|continue|synchronized|volatile|final|static|public|private|protected|class|interface|enum|extends|implements|new|null|true|false|this|super|assert|instanceof|void|boolean|byte|short|int|long|float|double|char|abstract|transient|native|package|import|String|Object|List|Map|Set|Optional|Exception|RuntimeException|IOException|IllegalArgumentException|Override|Deprecated|Integer|Long";
const VERB_G: &[u8] = b"lock unlock sync atomic mutex latch sem|read stream buf buffer byte|sock socket http rpc ipc netty conn client server|thread exec executor future async task worker pool|check valid guard verify assert precond empty|log logger debug warn info trace error|get fetch load find lookup select|set put store save update write|add append push insert offer create|rem remove del delete pop drop clear evict|is has can should contains exists|size len length count num max min limit|init open begin setup build|close stop shutdown finish release dispose|parse encode decode serial deserial format marshal|cache queue deque ring heap index|tx txn transact commit rollback wal checkpoint|sql query table row col column schema partition|compact merge split flush rebalance replicate leader|timeout retry backoff sleep wait delay expire ttl|metric stat counter gauge timer monitor|conf config opt option prop param flag|ctx context env session state status mode|node host peer cluster broker master region shard|key val value entry record msg message event|file path dir fs disk block chunk segment|auth token perm acl sec ssl tls kerb|test mock stub fake dummy bench|handle process dispatch route schedule submit invoke|copy clone swap move shift reset rewind|iter next prev cursor scan seek skip|map filter reduce collect sort join|fail abort cancel reject corrupt invalid illegal|factory builder manager service provider registry impl|req request resp response reply ack heartbeat|mem memory alloc free gc offheap direct|idx pos off offset start end range span|id uid uuid name tag label type kind|batch bulk group window frame slice|snap snapshot backup restore recover replay|compress codec crc checksum hash digest|notify signal listen callback watch observer|compare equals hashcode tostring match|version ver epoch gen seq ts time clock|null none nil default unknown missing|result res ret out in data tmp item|err exc cause reason stack throwable|meta header footer magic proto spec";

#[inline(always)]
const fn hash32(b: &[u8], s: usize, e: usize, lower: bool) -> u32 {
    let (mut h, mut i) = (0x811c_9dc5u32, s);
    while i < e {
        let mut c = b[i];
        if lower && c >= b'A' && c <= b'Z' {
            c += 32;
        }
        h = (h ^ (c as u32)).wrapping_mul(0x0100_0193);
        i += 1;
    }
    h ^ (h >> 16)
}

const fn build_ht<const N: usize>(blob: &[u8], base: u8, grouped: bool, lower: bool) -> [u32; N] {
    let (mut tbl, mask, mut grp, mut i) = ([0u32; N], N - 1, 0u8, 0usize);
    while i < blob.len() {
        let s = i;
        while i < blob.len() && blob[i] != b' ' && blob[i] != b'|' {
            i += 1;
        }
        if i > s {
            let mut idx = (hash32(blob, s, i, lower) as usize) & mask;
            while tbl[idx] != 0 {
                idx = (idx + 1) & mask;
            }
            let val = if grouped { base + grp } else { base };
            tbl[idx] = (s as u32) | (((i - s) as u32) << 16) | ((val as u32) << 24);
        }
        if i < blob.len() {
            if blob[i] == b'|' {
                grp += 1;
            }
            i += 1;
        }
    }
    tbl
}

#[inline]
fn ht_lookup(tbl: &[u32], blob: &[u8], tok: &[u8], icase: bool) -> u8 {
    let (mask, n) = (tbl.len() - 1, tok.len());
    let mut idx = (hash32(tok, 0, n, icase) as usize) & mask;
    loop {
        let slot = tbl[idx];
        if slot == 0 {
            return 0;
        }
        if ((slot >> 16) & 0xFF) as usize == n {
            let off = (slot & 0xFFFF) as usize;
            let eq = if icase {
                blob[off..off + n].eq_ignore_ascii_case(tok)
            } else {
                &blob[off..off + n] == tok
            };
            if eq {
                return (slot >> 24) as u8;
            }
        }
        idx = (idx + 1) & mask;
    }
}

#[rustfmt::skip]
static JAVA_KW_HT: [u32; 128] = build_ht(JAVA_KW_B, 1, false, false);
#[rustfmt::skip]
static RUST_KW_HT: [u32; 128] = build_ht(RUST_KW_B, 1, false, false);
#[rustfmt::skip]
static PY_KW_HT: [u32; 128] = build_ht(PY_KW_B, 1, false, false);
#[rustfmt::skip]
static GO_KW_HT: [u32; 128] = build_ht(GO_KW_B, 1, false, false);
#[rustfmt::skip]
static TSJS_KW_HT: [u32; 128] = build_ht(TSJS_KW_B, 1, false, false);
#[rustfmt::skip]
static CCPP_KW_HT: [u32; 256] = build_ht(CCPP_KW_B, 1, false, false);
#[rustfmt::skip]
static V05_G_HT: [u32; 128] = build_ht(V05_G_B, 1, false, false);
#[rustfmt::skip]
static RUST_G_HT: [u32; 128] = build_ht(RUST_G_B, 1, false, false);
#[rustfmt::skip]
static PY_G_HT: [u32; 64] = build_ht(PY_G_B, 1, false, false);
#[rustfmt::skip]
static GO_G_HT: [u32; 64] = build_ht(GO_G_B, 1, false, false);
#[rustfmt::skip]
static TSJS_G_HT: [u32; 64] = build_ht(TSJS_G_B, 1, false, false);
#[rustfmt::skip]
static CCPP_G_HT: [u32; 128] = build_ht(CCPP_G_B, 1, false, false);
#[rustfmt::skip]
static COMMON_SKIP_HT: [u32; 64] = build_ht(COMMON_SKIP_B, 1, false, false);
#[rustfmt::skip]
static GUARD_WORDS_HT: [u32; 64] = build_ht(GUARD_WORDS_B, 1, false, false);
#[rustfmt::skip]
static LOCK_ACQ_V10_HT: [u32; 16] = build_ht(LOCK_ACQ_V10_B, 1, false, false);
#[rustfmt::skip]
static LOCK_ACQ_V11_HT: [u32; 16] = build_ht(LOCK_ACQ_V11_B, 1, false, false);
#[rustfmt::skip]
static LOCK_REL_V10_HT: [u32; 16] = build_ht(LOCK_REL_V10_B, 1, false, false);
#[rustfmt::skip]
static LOCK_REL_V11_HT: [u32; 16] = build_ht(LOCK_REL_V11_B, 1, false, false);
#[rustfmt::skip]
static KW_JAVA_HT: [u32; 128] = build_ht(KW_JAVA_G, 1, true, false);
#[rustfmt::skip]
static VERB_HT: [u32; 512] = build_ht(VERB_G, 113, true, true);

const fn bloom_hashes(b: &[u8], s: usize, e: usize) -> (usize, usize) {
    let (mut h1, mut h2, mut i) = (0x811c_9dc5u32, 0x9e37_79b9u32, s);
    while i < e {
        let c = b[i] as u32;
        h1 = (h1 ^ c).wrapping_mul(0x0100_0193);
        h2 = h2.wrapping_mul(33).wrapping_add(c);
        i += 1;
    }
    (
        ((h1 ^ (h1 >> 16)) & 4095) as usize,
        ((h2 ^ (h2 >> 16)) & 4095) as usize,
    )
}

const fn bloom_add(tbl: &mut [u64; 64], blob: &[u8]) {
    let mut i = 0;
    while i < blob.len() {
        while i < blob.len() && (blob[i] == b' ' || blob[i] == b'|') {
            i += 1;
        }
        let s = i;
        while i < blob.len() && blob[i] != b' ' && blob[i] != b'|' {
            i += 1;
        }
        if i > s {
            let (a, b) = bloom_hashes(blob, s, i);
            tbl[a >> 6] |= 1u64 << (a & 63);
            tbl[b >> 6] |= 1u64 << (b & 63);
        }
    }
}

const fn build_bloom(v11: bool) -> [u64; 64] {
    let mut t = [0u64; 64];
    let b10: &[&[u8]] = &[
        JAVA_KW_B,
        V05_G_B,
        COMMON_SKIP_B,
        GUARD_WORDS_B,
        LOCK_ACQ_V10_B,
        LOCK_REL_V10_B,
        KW_JAVA_G,
        b"Throwable",
    ];
    let mut i = 0;
    while i < b10.len() {
        bloom_add(&mut t, b10[i]);
        i += 1;
    }
    if v11 {
        let b11: &[&[u8]] = &[
            RUST_KW_B,
            PY_KW_B,
            GO_KW_B,
            TSJS_KW_B,
            CCPP_KW_B,
            RUST_G_B,
            PY_G_B,
            GO_G_B,
            TSJS_G_B,
            CCPP_G_B,
            LOCK_ACQ_V11_B,
            LOCK_REL_V11_B,
            b"i32 u32 isize usize int32 uint32 i64 u64 int64 uint64 f32 f64 str",
        ];
        i = 0;
        while i < b11.len() {
            bloom_add(&mut t, b11[i]);
            i += 1;
        }
    }
    t
}

static SPECIAL_V10_BLOOM: [u64; 64] = build_bloom(false);
static SPECIAL_V11_BLOOM: [u64; 64] = build_bloom(true);

#[inline(always)]
fn bloom_hit(tbl: &[u64; 64], b: &[u8]) -> bool {
    let (x, y) = bloom_hashes(b, 0, b.len());
    ((tbl[x >> 6] >> (x & 63)) & (tbl[y >> 6] >> (y & 63)) & 1) != 0
}

#[inline(always)]
pub(crate) fn may_be_v10_special(tok: &str) -> bool {
    (2..=24).contains(&tok.len()) && bloom_hit(&SPECIAL_V10_BLOOM, tok.as_bytes())
}
#[inline(always)]
pub(crate) fn may_be_v11_special(tok: &str) -> bool {
    (2..=24).contains(&tok.len()) && bloom_hit(&SPECIAL_V11_BLOOM, tok.as_bytes())
}
pub(crate) fn is_common_skip_id(tok: &str) -> bool {
    ht_lookup(&COMMON_SKIP_HT, COMMON_SKIP_B, tok.as_bytes(), false) != 0
}

#[must_use]
pub fn is_lang_keyword(tok: &str, lang: LangId, fs: FeatureSet) -> bool {
    if !(2..=26).contains(&tok.len()) {
        return false;
    }
    let (ht, b): (&[u32], &[u8]) = match if fs == FeatureSet::V10 {
        LangId::Java
    } else {
        lang
    } {
        LangId::Java | LangId::Other => (&JAVA_KW_HT, JAVA_KW_B),
        LangId::Rust => (&RUST_KW_HT, RUST_KW_B),
        LangId::Python => (&PY_KW_HT, PY_KW_B),
        LangId::Go => (&GO_KW_HT, GO_KW_B),
        LangId::TsJs => (&TSJS_KW_HT, TSJS_KW_B),
        LangId::CCpp => (&CCPP_KW_HT, CCPP_KW_B),
    };
    ht_lookup(ht, b, tok.as_bytes(), false) != 0
}

#[must_use]
pub fn is_lang_guard(tok: &str, lang: LangId, fs: FeatureSet) -> bool {
    if !(2..=26).contains(&tok.len()) {
        return false;
    }
    let (ht, b): (&[u32], &[u8]) = match if fs == FeatureSet::V10 {
        LangId::Java
    } else {
        lang
    } {
        LangId::Java | LangId::Other => (&V05_G_HT, V05_G_B),
        LangId::Rust => (&RUST_G_HT, RUST_G_B),
        LangId::Python => (&PY_G_HT, PY_G_B),
        LangId::Go => (&GO_G_HT, GO_G_B),
        LangId::TsJs => (&TSJS_G_HT, TSJS_G_B),
        LangId::CCpp => (&CCPP_G_HT, CCPP_G_B),
    };
    ht_lookup(ht, b, tok.as_bytes(), false) != 0
}

#[must_use]
pub fn is_guard_word(tok: &str) -> bool {
    ht_lookup(&GUARD_WORDS_HT, GUARD_WORDS_B, tok.as_bytes(), false) != 0
}

fn is_lock_acq(tb: &[u8], poly: bool) -> bool {
    ht_lookup(&LOCK_ACQ_V10_HT, LOCK_ACQ_V10_B, tb, false) != 0
        || (poly && ht_lookup(&LOCK_ACQ_V11_HT, LOCK_ACQ_V11_B, tb, false) != 0)
}
fn is_lock_rel(tb: &[u8], poly: bool) -> bool {
    ht_lookup(&LOCK_REL_V10_HT, LOCK_REL_V10_B, tb, false) != 0
        || (poly && ht_lookup(&LOCK_REL_V11_HT, LOCK_REL_V11_B, tb, false) != 0)
}

pub(crate) fn s4_charge_bits(tok: &str, lang: LangId, fs: FeatureSet) -> u8 {
    if !(2..=24).contains(&tok.len()) {
        return 0;
    }
    let (poly, tb) = (
        fs == FeatureSet::V11 && lang != LangId::Java,
        tok.as_bytes(),
    );
    if is_lock_acq(tb, poly) {
        1
    } else if is_lock_rel(tb, poly) {
        2
    } else if matches!(tok, "if" | "else" | "for" | "while" | "case" | "catch")
        || (poly && matches!(tok, "elif" | "match" | "select" | "loop" | "except"))
    {
        4
    } else {
        0
    }
}

pub(crate) fn s4_v10_guard_charge(tok: &str) -> u8 {
    if !may_be_v10_special(tok) {
        return 0;
    }
    s4_charge_bits(tok, LangId::Java, FeatureSet::V10)
        | if ht_lookup(&V05_G_HT, V05_G_B, tok.as_bytes(), false) != 0 {
            8
        } else {
            0
        }
}

#[rustfmt::skip]
pub(crate) fn v05_kw_slot(tok: &str, lang: LangId, fs: FeatureSet) -> u8 {
    let poly = fs == FeatureSet::V11 && lang != LangId::Java;
    match tok {
        "if" | "else" => 1,
        "elif" | "match" | "select" | "assert" | "assert_eq" | "debug_assert" if poly => 1,
        "null" => 2,
        "None" | "nil" | "undefined" | "NULL" | "nullptr" if poly => 2,
        "try" | "catch" | "finally" | "throw" | "throws" => 3,
        "except" | "raise" | "panic" | "recover" | "unwrap" | "expect" | "Err" | "errno" | "goto" if poly => 3,
        "synchronized" | "volatile" | "lock" | "unlock" => 4,
        "unsafe" | "Mutex" | "RwLock" | "RWMutex" | "defer" | "with" | "go" | "async" | "await"
        | "pthread_mutex_lock" | "pthread_mutex_unlock" | "uv_mutex_lock" | "uv_mutex_unlock" if poly => 4,
        "return" | "break" | "continue" => 5,
        "yield" | "fallthrough" if poly => 5,
        "for" | "while" | "switch" | "case" => 6,
        "loop" if poly => 6,
        "new" => 7,
        "make" | "Box" | "malloc" | "calloc" | "realloc" | "free" if poly => 7,
        _ => 0,
    }
}

#[rustfmt::skip]
pub(crate) fn s4_ident_base_cls(tok: &str, lang: LangId, fs: FeatureSet) -> u8 {
    let (poly, tb) = (fs == FeatureSet::V11 && lang != LangId::Java, tok.as_bytes());
    if matches!(tok, "if" | "else" | "null" | "assert" | "Objects" | "Preconditions" | "Optional")
        || (poly && matches!(tok, "elif" | "match" | "select" | "None" | "Some" | "Ok" | "nil" | "undefined" | "NULL"
            | "nullptr" | "assert_eq" | "debug_assert" | "isinstance" | "hasattr" | "is_some" | "is_none" | "is_ok" | "is_err")) { 0 }
    else if is_lock_acq(tb, poly) || is_lock_rel(tb, poly) || matches!(tok, "volatile" | "Lock" | "ReentrantLock")
        || (poly && matches!(tok, "Mutex" | "RwLock" | "RWMutex" | "unsafe" | "with")) { 2 }
    else if matches!(tok, "try" | "catch" | "throw" | "throws" | "Exception" | "Throwable")
        || (poly && matches!(tok, "except" | "raise" | "panic" | "recover" | "unwrap" | "expect" | "Err" | "Error" | "errno")) { 3 }
    else { 5 }
}

pub(crate) fn s4_ident_info(tok: &str, lang: LangId, fs: FeatureSet) -> (bool, u8) {
    let may = if fs == FeatureSet::V10 || lang == LangId::Java {
        may_be_v10_special(tok)
    } else {
        may_be_v11_special(tok)
    };
    if !may {
        return (false, 5);
    }
    (
        is_lang_keyword(tok, lang, fs),
        s4_ident_base_cls(tok, lang, fs),
    )
}

pub fn keyword_atom(tok: &str) -> Option<u8> {
    let v = ht_lookup(&KW_JAVA_HT, KW_JAVA_G, tok.as_bytes(), false);
    (v != 0).then_some(v)
}

#[rustfmt::skip]
pub fn keyword_atom_for_lang(tok: &str, lang: LangId, fs: FeatureSet) -> Option<u8> {
    if let Some(id) = keyword_atom(tok) { return Some(id); }
    if fs == FeatureSet::V10 || matches!(lang, LangId::Java | LangId::Other) { return None; }
    Some(match tok {
        "elif" => 2, "loop" | "range" => 3, "match" | "select" => 6, "except" | "recover" => 10,
        "defer" | "with" => 11, "raise" | "panic" => 12, "yield" => 14, "fallthrough" => 16,
        "unsafe" | "async" | "await" | "go" | "chan" => 17, "mut" => 18,
        "const" | "let" | "var" | "readonly" | "constexpr" => 19, "pub" | "export" => 21,
        "struct" | "union" => 24, "trait" | "type" | "typedef" => 25, "impl" => 28,
        "make" | "Box" => 29, "None" | "nil" | "undefined" | "NULL" | "nullptr" => 30,
        "True" | "TRUE" => 31, "False" | "FALSE" => 32, "self" | "Self" | "cls" => 33,
        "fn" | "func" | "def" | "function" | "lambda" => 37, "bool" | "BOOL" => 38,
        "i32" | "u32" | "isize" | "usize" | "int32" | "uint32" | "int32_t" | "uint32_t" | "size_t" | "ssize_t" => 41,
        "i64" | "u64" | "int64" | "uint64" | "int64_t" | "uint64_t" => 42,
        "f32" | "f64" | "float32" | "float64" | "number" => 44,
        "use" | "from" | "mod" | "crate" | "namespace" => 50, "str" | "string" => 51,
        "Vec" | "Array" => 53, "Record" => 54, "Some" | "Ok" | "Option" | "Result" | "Promise" => 56,
        "Err" | "Error" | "TypeError" | "ValueError" => 57, _ => return None,
    })
}

pub fn verb_atom(part: &str) -> Option<u8> {
    let b = part.as_bytes();
    if !(2..=10).contains(&b.len()) {
        return None;
    }
    let v = ht_lookup(&VERB_HT, VERB_G, b, false);
    (v != 0).then_some(v)
}

#[inline]
pub(crate) fn verb_atom_ascii_bytes(b: &[u8]) -> Option<u8> {
    if !(2..=10).contains(&b.len()) {
        return None;
    }
    let v = ht_lookup(&VERB_HT, VERB_G, b, true);
    (v != 0).then_some(v)
}

#[inline]
pub fn op_atom(op: &str) -> u8 {
    let b = op.as_bytes();
    match b.len() {
        1 => op_atom_1b(b[0]),
        2 => op_atom_2b(b[0], b[1]).unwrap_or(106),
        _ => 106,
    }
}
#[inline]
pub(crate) fn op_atom_1b(c: u8) -> u8 {
    if c < 128 {
        crate::intern::OP1_LUT[usize::from(c)]
    } else {
        106
    }
}
#[inline]
#[rustfmt::skip]
pub(crate) fn op_atom_2b(a: u8, b: u8) -> Option<u8> {
    Some(match (a, b) {
        (b'=', b'=') => 65, (b'!', b'=') => 66, (b'<', b'=') => 67, (b'>', b'=') => 68,
        (b'&', b'&') => 69, (b'|', b'|') => 70, (b'-', b'>') => 71, (b':', b':') => 72,
        (b'+', b'=') => 73, (b'-', b'=') => 74, (b'*', b'=') => 75, (b'/', b'=') => 76,
        (b'+', b'+') => 77, (b'-', b'-') => 78, (b'<', b'<') => 79, (b'>', b'>') => 80, _ => return None,
    })
}

#[inline]
pub fn number_atom(num: &str) -> u8 {
    let b = num.as_bytes();
    if b.len() == 1 {
        if b[0] == b'0' {
            249
        } else if b[0] == b'1' {
            250
        } else {
            252
        }
    } else if b.contains(&b'.') {
        251
    } else if b.len() <= 2 {
        252
    } else {
        253
    }
}

#[inline]
#[must_use]
pub fn is_comment_line(trimmed: &str, lang: LangId, fs: FeatureSet) -> bool {
    let b = trimmed.as_bytes();
    let c = match b.first().copied() {
        Some(b'*') => true,
        Some(b'/') => matches!(b.get(1), Some(b'/' | b'*')),
        _ => false,
    };
    if fs == FeatureSet::V10 || lang != LangId::Python {
        c
    } else {
        b.first() == Some(&b'#')
    }
}

#[inline]
#[must_use]
pub fn is_import_line(trimmed: &str, lang: LangId, fs: FeatureSet) -> bool {
    let j = trimmed.starts_with("import ") || trimmed.starts_with("package ");
    if fs == FeatureSet::V10 {
        return j;
    }
    match lang {
        LangId::Java | LangId::Go | LangId::Other => j,
        LangId::Rust => {
            trimmed.starts_with("use ")
                || trimmed.starts_with("pub use ")
                || trimmed.starts_with("extern crate ")
        }
        LangId::Python => trimmed.starts_with("import ") || trimmed.starts_with("from "),
        LangId::TsJs => j || (trimmed.starts_with("export ") && trimmed.contains(" from ")),
        LangId::CCpp => {
            trimmed.starts_with("#include ")
                || trimmed.starts_with("#include<")
                || trimmed.starts_with("#pragma ")
        }
    }
}

#[must_use]
pub fn line_is_sig(trimmed: &str, d_ind: u8, lang: LangId, fs: FeatureSet) -> bool {
    let j = trimmed.starts_with("public ")
        || trimmed.starts_with("protected ")
        || trimmed.starts_with("private ");
    if fs == FeatureSet::V10 || lang == LangId::Java {
        return j;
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
                || (trimmed.starts_with("pub(")
                    && (trimmed.contains(") fn ") || trimmed.contains(") async fn ")))
        }
        LangId::Python => trimmed.starts_with("def ") || trimmed.starts_with("async def "),
        LangId::Go => trimmed.starts_with("func "),
        LangId::TsJs => {
            j || trimmed.starts_with("function ")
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
        LangId::Java | LangId::Other => j,
    }
}

#[must_use]
pub fn char_literal_end(bytes: &[u8], i: usize) -> Option<usize> {
    if bytes.get(i) != Some(&b'\'') || (i > 0 && bytes[i - 1].is_ascii_alphanumeric()) {
        return None;
    }
    let next = *bytes.get(i + 1)?;
    if next == b'\\' {
        return ((i + 2)..(i + 14).min(bytes.len()))
            .find(|&k| bytes[k] == b'\'')
            .map(|k| k + 1);
    }
    if matches!(next, b'\'' | b'\n' | b'\r') {
        return None;
    }
    let n = if next < 0x80 {
        1
    } else if (next & 0xE0) == 0xC0 {
        2
    } else if (next & 0xF0) == 0xE0 {
        3
    } else {
        4
    };
    (bytes.get(i + 1 + n) == Some(&b'\'')).then_some(i + 2 + n)
}
