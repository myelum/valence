//! Per-process seeded `Interner`, `ClassMap`, HW-POPCNT `BitSet`, `U32Set`, `U64CountMap`,
//! and reusable `Workspace`.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use crate::math::fnv64_mix;
use crate::novel::NovelState;
use crate::s4::S4State;
use crate::simd_x86::bitset_popcnt_op;
use crate::tables::{
    FeatureSet, LangId, is_common_skip_id, is_guard_word, is_lang_guard, is_lang_keyword,
    keyword_atom_for_lang, may_be_v10_special, may_be_v11_special, s4_charge_bits,
    s4_ident_base_cls, v05_kw_slot, verb_atom_ascii_bytes,
};
use crate::v05::V05State;

const EMPTY_SLOT: u32 = u32::MAX;
const EMPTY_KEY64: u64 = u64::MAX;

pub(crate) const PROP_KW: u16 = 1 << 0;
pub(crate) const PROP_V05_GUARD: u16 = 1 << 1;
pub(crate) const PROP_NOVEL_GUARD: u16 = 1 << 2;
pub(crate) const PROP_COMMON_SKIP: u16 = 1 << 3;
pub(crate) const PROP_RET_THROW_V11: u16 = 1 << 4;
pub(crate) const PROP_IS_KW_ATOM: u16 = 1 << 5;
pub(crate) const PROP_V05_KW_SHIFT: u16 = 6;
pub(crate) const PROP_S4_CLS_SHIFT: u16 = 9;
pub(crate) const PROP_S4_CHG_SHIFT: u16 = 12;

const fn build_ident_cont() -> [u8; 256] {
    let (mut t, mut i) = ([0u8; 256], 0usize);
    while i < 256 {
        t[i] = if matches!(i as u8, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_') {
            1
        } else {
            0
        };
        i += 1;
    }
    t
}
pub(crate) static IDENT_CONT: [u8; 256] = build_ident_cont();

#[rustfmt::skip]
const fn build_op1_lut() -> [u8; 128] {
    let mut t = [106u8; 128];
    t[b'=' as usize] = 81; t[b'+' as usize] = 82; t[b'-' as usize] = 83; t[b'*' as usize] = 84;
    t[b'/' as usize] = 85; t[b'%' as usize] = 86; t[b'&' as usize] = 87; t[b'|' as usize] = 88;
    t[b'^' as usize] = 89; t[b'!' as usize] = 90; t[b'~' as usize] = 91; t[b'?' as usize] = 92;
    t[b':' as usize] = 93; t[b'<' as usize] = 94; t[b'>' as usize] = 95; t[b'(' as usize] = 96;
    t[b')' as usize] = 97; t[b'[' as usize] = 98; t[b']' as usize] = 99; t[b'{' as usize] = 100;
    t[b'}' as usize] = 101; t[b';' as usize] = 102; t[b',' as usize] = 103; t[b'.' as usize] = 104;
    t[b'@' as usize] = 105;
    t
}
pub(crate) static OP1_LUT: [u8; 128] = build_op1_lut();

const fn build_byte_cls() -> [u8; 256] {
    let (mut t, mut i) = ([4u8; 256], 0usize);
    while i < 256 {
        t[i] = match i as u8 {
            b' ' | b'\t' | b'\r' | b'\n' => 0,
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => 1,
            b'0'..=b'9' => 2,
            b'"' | b'\'' | b'`' => 3,
            b'/' | b'#' => 6,
            b'(' | b')' | b'{' | b'}' | b'[' | b']' | b';' | b',' | b'.' | b'@' => 7,
            b if b >= 0x80 => 5,
            _ => 4,
        };
        i += 1;
    }
    t
}
pub(crate) static BYTE_CLS: [u8; 256] = build_byte_cls();

static SEED: OnceLock<[u64; 2]> = OnceLock::new();

#[inline]
pub(crate) fn process_hash_seed() -> [u64; 2] {
    *SEED.get_or_init(|| {
        let rs = RandomState::new();
        let mut h1 = rs.build_hasher();
        h1.write_u64(0x9E37_79B9_7F4A_7C15);
        let k1 = h1.finish() | 1;
        let mut h2 = rs.build_hasher();
        h2.write_u64(k1 ^ 0xBF58_476D_1CE4_E5B9);
        [k1, h2.finish() | 1]
    })
}

#[inline(always)]
pub(crate) fn mix_u64(x: u64, seed: [u64; 2]) -> usize {
    let v = (x ^ seed[0]).wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ seed[1]);
    (v ^ (v >> 32)) as usize
}

#[inline(always)]
pub(crate) fn mix_u32(x: u32, seed: [u64; 2]) -> usize {
    mix_u64(u64::from(x), seed)
}

#[inline(always)]
fn hash_bytes(bytes: &[u8], seed: [u64; 2]) -> u64 {
    let mut h = seed[0] ^ ((bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        h = (h ^ u64::from_le_bytes(*c)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^ (h >> 32)
}

#[inline(always)]
fn pack_short_key(b: &[u8]) -> u64 {
    let mut k = 0u64;
    for (i, &ch) in b.iter().enumerate() {
        k |= u64::from(ch) << (i * 8);
    }
    k
}

#[inline(always)]
fn pow2_cap(n: usize, min: usize) -> usize {
    n.saturating_mul(2).next_power_of_two().max(min)
}

pub(crate) fn split_camel_ranges(b: &[u8], out: &mut Vec<(u16, u16)>) {
    out.clear();
    let (mut i, n) = (0usize, b.len());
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
            out.push((i as u16, j as u16));
        }
        i = j;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TokInfo {
    pub props: u16,
    pub aid_base: u8,
    pub sw_seen: u8,
}

impl TokInfo {
    #[inline(always)]
    pub const fn atom_id(self, prev_dot: bool, next_lparen: bool) -> u8 {
        if self.aid_base < 185 {
            self.aid_base
        } else {
            self.aid_base - ((prev_dot as u8) << 4) - ((next_lparen as u8) << 5)
        }
    }
    #[inline(always)]
    pub const fn s4_base_cls(self) -> u8 {
        ((self.props >> PROP_S4_CLS_SHIFT) & 7) as u8
    }
    #[inline(always)]
    pub const fn s4_chg_bits(self) -> u8 {
        ((self.props >> PROP_S4_CHG_SHIFT) & 7) as u8
    }
}

/// 16-byte L1-resident slot (`key_or_hash`, `tid`, `props`, `aid_base`, `sw_seen`).
#[derive(Clone, Copy)]
struct InternSlot {
    key_or_hash: u64,
    tid_flag: u32,
    props: u16,
    aid_base: u8,
    sw_seen: u8,
}

impl InternSlot {
    const EMPTY: Self = Self {
        key_or_hash: 0,
        tid_flag: EMPTY_SLOT,
        props: 0,
        aid_base: 0,
        sw_seen: 0,
    };
    #[inline(always)]
    const fn info(self) -> TokInfo {
        TokInfo {
            props: self.props,
            aid_base: self.aid_base,
            sw_seen: self.sw_seen,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TokCold {
    mix_hash: u64,
    off: u32,
    camel_off: u32,
    mix_cls: u32,
    len: u16,
    camel_len: u16,
    camel_ge2: u16,
    pub(crate) s4_gen_add: u16,
    pub(crate) s4_gen_del: u16,
    pub(crate) s4_gen_gp: u16,
    pub(crate) s4_gen_gn: u16,
    pub(crate) s4_gen_graph: u16,
    lang_fs: u8,
}

#[derive(Default)]
pub(crate) struct Interner {
    arena: Vec<u8>,
    slots: Vec<InternSlot>,
    cold: Vec<TokCold>,
    camel_ranges: Vec<(u16, u16)>,
    tmp_ranges: Vec<(u16, u16)>,
}

impl Interner {
    pub fn reset(&mut self, est: usize) {
        self.arena.clear();
        self.cold.clear();
        self.camel_ranges.clear();
        let cap = pow2_cap(est.clamp(32, 4096), 64);
        if self.slots.len() < cap {
            self.slots.resize(cap, InternSlot::EMPTY);
        }
        self.slots.fill(InternSlot::EMPTY);
    }

    pub fn heap_bytes(&self) -> usize {
        self.arena.capacity()
            + self.slots.capacity() * std::mem::size_of::<InternSlot>()
            + self.cold.capacity() * std::mem::size_of::<TokCold>()
            + (self.camel_ranges.capacity() + self.tmp_ranges.capacity()) * 4
    }

    #[inline(always)]
    pub(crate) fn cold(&self, tid: u32) -> &TokCold {
        &self.cold[tid as usize]
    }
    #[inline(always)]
    pub(crate) fn cold_mut(&mut self, tid: u32) -> &mut TokCold {
        &mut self.cold[tid as usize]
    }
    #[inline(always)]
    pub(crate) fn camel_slice(&self, tid: u32) -> &[(u16, u16)] {
        let c = &self.cold[tid as usize];
        let o = c.camel_off as usize;
        &self.camel_ranges[o..o + usize::from(c.camel_len)]
    }

    #[inline(always)]
    pub(crate) fn mark_sw_seen(&mut self, slot_idx: usize, tid: u32, bit: u8) -> u16 {
        self.slots[slot_idx].sw_seen |= bit;
        self.cold[tid as usize].camel_ge2
    }

    #[inline(always)]
    pub(crate) fn ensure_mix(&mut self, tid: u32, tok: &str) -> u64 {
        let c = &mut self.cold[tid as usize];
        if c.mix_hash == 0 {
            c.mix_hash = fnv64_mix(tok.as_bytes());
        }
        c.mix_hash
    }

    #[inline(always)]
    pub(crate) fn ensure_mix_cls(
        &mut self,
        tid: u32,
        tok: &str,
        map: &mut ClassMap,
        seed: [u64; 2],
    ) -> u32 {
        let c = &mut self.cold[tid as usize];
        if c.mix_cls == EMPTY_SLOT {
            if c.mix_hash == 0 {
                c.mix_hash = fnv64_mix(tok.as_bytes());
            }
            c.mix_cls = map.intern(c.mix_hash, seed);
        }
        c.mix_cls
    }

    #[inline(always)]
    pub(crate) fn lookup_with_props(
        &mut self,
        tok: &str,
        lang: LangId,
        fs: FeatureSet,
        seed: [u64; 2],
    ) -> (u32, usize, TokInfo) {
        let b = tok.as_bytes();
        let is_short = b.len() <= 8;
        let (key_or_hash, mut idx) = if is_short {
            let k = pack_short_key(b);
            (k, mix_u64(k, seed))
        } else {
            let h = hash_bytes(b, seed);
            (h, h as usize)
        };
        let (mask, lf) = (self.slots.len() - 1, ((fs as u8) << 4) | (lang as u8));
        idx &= mask;
        loop {
            let sl = self.slots[idx];
            if sl.tid_flag == EMPTY_SLOT {
                return self.insert_miss(idx, key_or_hash, is_short, tok, lang, fs, lf, seed);
            }
            let matched = if is_short {
                (sl.tid_flag & 0x8000_0000) == 0 && sl.key_or_hash == key_or_hash
            } else if (sl.tid_flag & 0x8000_0000) != 0 && sl.key_or_hash == key_or_hash {
                let c = &self.cold[(sl.tid_flag & 0x7FFF_FFFF) as usize];
                usize::from(c.len) == b.len()
                    && &self.arena[c.off as usize..c.off as usize + b.len()] == b
            } else {
                false
            };
            if matched {
                let tid = sl.tid_flag & 0x7FFF_FFFF;
                if self.cold[tid as usize].lang_fs != lf {
                    let info = self.recompute_lang(idx, tid, tok, lang, fs, lf);
                    return (tid, idx, info);
                }
                return (tid, idx, sl.info());
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn insert_miss(
        &mut self,
        mut idx: usize,
        key_or_hash: u64,
        is_short: bool,
        tok: &str,
        lang: LangId,
        fs: FeatureSet,
        lf: u8,
        seed: [u64; 2],
    ) -> (u32, usize, TokInfo) {
        if self.cold.len() * 10 >= self.slots.len() * 7 {
            self.grow(seed);
            let mask = self.slots.len() - 1;
            idx = if is_short {
                mix_u64(key_or_hash, seed)
            } else {
                key_or_hash as usize
            } & mask;
            while self.slots[idx].tid_flag != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
        }
        let b = tok.as_bytes();
        let (off, tid) = if is_short {
            (0, self.cold.len() as u32)
        } else {
            let o = self.arena.len() as u32;
            self.arena.extend_from_slice(b);
            (o, self.cold.len() as u32)
        };
        let camel_off = self.camel_ranges.len() as u32;
        let (props, aid_base, camel_ge2) = self.compute_props(tok, lang, fs);
        let camel_len = self.tmp_ranges.len().min(u16::MAX as usize) as u16;
        self.camel_ranges
            .extend_from_slice(&self.tmp_ranges[..usize::from(camel_len)]);
        self.cold.push(TokCold {
            mix_hash: 0,
            off,
            camel_off,
            mix_cls: EMPTY_SLOT,
            len: b.len().min(u16::MAX as usize) as u16,
            camel_len,
            camel_ge2,
            s4_gen_add: 0,
            s4_gen_del: 0,
            s4_gen_gp: 0,
            s4_gen_gn: 0,
            s4_gen_graph: 0,
            lang_fs: lf,
        });
        let sl = InternSlot {
            key_or_hash,
            tid_flag: if is_short { tid } else { tid | 0x8000_0000 },
            props,
            aid_base,
            sw_seen: 0,
        };
        self.slots[idx] = sl;
        (tid, idx, sl.info())
    }

    #[cold]
    fn recompute_lang(
        &mut self,
        idx: usize,
        tid: u32,
        tok: &str,
        lang: LangId,
        fs: FeatureSet,
        lf: u8,
    ) -> TokInfo {
        let (props, aid_base, _) = self.compute_props(tok, lang, fs);
        self.cold[tid as usize].lang_fs = lf;
        self.slots[idx].props = props;
        self.slots[idx].aid_base = aid_base;
        self.slots[idx].info()
    }

    #[cold]
    fn compute_props(&mut self, tok: &str, lang: LangId, fs: FeatureSet) -> (u16, u8, u16) {
        let b = tok.as_bytes();
        let may = if fs == FeatureSet::V10 || lang == LangId::Java {
            may_be_v10_special(tok)
        } else {
            may_be_v11_special(tok)
        };
        let mut props = 0u16;
        let mut kw_aid = None;
        if may {
            kw_aid = keyword_atom_for_lang(tok, lang, fs);
            if kw_aid.is_some() {
                props |= PROP_IS_KW_ATOM;
            }
            if is_lang_keyword(tok, lang, fs) {
                props |= PROP_KW;
            }
            if is_lang_guard(tok, lang, fs) {
                props |= PROP_V05_GUARD;
            }
            if is_common_skip_id(tok) {
                props |= PROP_COMMON_SKIP;
            }
            if is_guard_word(tok)
                || (fs == FeatureSet::V11 && lang != LangId::Java && (props & PROP_V05_GUARD) != 0)
            {
                props |= PROP_NOVEL_GUARD;
            }
            if fs == FeatureSet::V11
                && lang != LangId::Java
                && matches!(tok, "return" | "throw" | "raise" | "panic")
            {
                props |= PROP_RET_THROW_V11;
            }
            props |= u16::from(v05_kw_slot(tok, lang, fs)) << PROP_V05_KW_SHIFT;
            props |= u16::from(s4_ident_base_cls(tok, lang, fs)) << PROP_S4_CLS_SHIFT;
            props |= u16::from(s4_charge_bits(tok, lang, fs)) << PROP_S4_CHG_SHIFT;
        } else {
            props |= 5u16 << PROP_S4_CLS_SHIFT;
        }
        split_camel_ranges(b, &mut self.tmp_ranges);
        let ge2 = self
            .tmp_ranges
            .iter()
            .filter(|&&(s, e)| e - s >= 2)
            .count()
            .min(u16::MAX as usize) as u16;
        let aid_base = if let Some(ka) = kw_aid {
            ka
        } else {
            let verb = self
                .tmp_ranges
                .iter()
                .find_map(|&(s, e)| verb_atom_ascii_bytes(&b[usize::from(s)..usize::from(e)]));
            if let Some(vid) = verb {
                vid
            } else {
                let all_up = b.len() >= 2 && !b.iter().any(u8::is_ascii_lowercase);
                let lb = match b.len() {
                    0..=3 => 0u8,
                    4..=7 => 1,
                    8..=14 => 2,
                    _ => 3,
                };
                let pb = self.tmp_ranges.len().min(3) as u8;
                if all_up {
                    161 + lb * 2 + u8::from(pb > 1)
                } else if b.first().is_some_and(u8::is_ascii_uppercase) {
                    169 + lb * 4 + pb
                } else {
                    233 + lb * 4 + pb
                }
            }
        };
        (props, aid_base, ge2)
    }

    #[cold]
    fn grow(&mut self, seed: [u64; 2]) {
        let new_cap = (self.slots.len() * 2).max(128);
        let (mut ns, mask) = (vec![InternSlot::EMPTY; new_cap], new_cap - 1);
        for &sl in &self.slots {
            if sl.tid_flag == EMPTY_SLOT {
                continue;
            }
            let mut idx = if (sl.tid_flag & 0x8000_0000) == 0 {
                mix_u64(sl.key_or_hash, seed)
            } else {
                sl.key_or_hash as usize
            } & mask;
            while ns[idx].tid_flag != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            ns[idx] = sl;
        }
        self.slots = ns;
    }
}

/// Seeded `u64 -> u32` class map (P1 DoS fix).
#[derive(Default)]
pub(crate) struct ClassMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    by_id: Vec<u64>,
}

impl ClassMap {
    pub fn reset(&mut self, est: usize) {
        self.by_id.clear();
        let cap = pow2_cap(est.clamp(32, 2048), 64);
        if self.keys.len() < cap {
            self.keys.resize(cap, EMPTY_KEY64);
            self.vals.resize(cap, EMPTY_SLOT);
        }
        self.keys.fill(EMPTY_KEY64);
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.by_id.len()
    }
    #[inline]
    pub fn key(&self, id: u32) -> u64 {
        self.by_id[id as usize]
    }
    pub fn heap_bytes(&self) -> usize {
        self.keys.capacity() * 8 + self.vals.capacity() * 4 + self.by_id.capacity() * 8
    }

    #[inline]
    pub fn intern(&mut self, key: u64, seed: [u64; 2]) -> u32 {
        let k = if key == EMPTY_KEY64 { key ^ 1 } else { key };
        if self.by_id.len() * 10 >= self.keys.len() * 7 {
            self.grow(seed);
        }
        let mask = self.keys.len() - 1;
        let mut idx = mix_u64(k, seed) & mask;
        loop {
            let slot = self.keys[idx];
            if slot == k {
                return self.vals[idx];
            }
            if slot == EMPTY_KEY64 {
                let id = self.by_id.len() as u32;
                self.keys[idx] = k;
                self.vals[idx] = id;
                self.by_id.push(key);
                return id;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self, seed: [u64; 2]) {
        let ncap = (self.keys.len() * 2).max(128);
        let (mut nk, mut nv, mask) = (vec![EMPTY_KEY64; ncap], vec![EMPTY_SLOT; ncap], ncap - 1);
        for (&k, &v) in self.keys.iter().zip(&self.vals) {
            if k == EMPTY_KEY64 {
                continue;
            }
            let mut idx = mix_u64(k, seed) & mask;
            while nk[idx] != EMPTY_KEY64 {
                idx = (idx + 1) & mask;
            }
            nk[idx] = k;
            nv[idx] = v;
        }
        (self.keys, self.vals) = (nk, nv);
    }
}

/// Flat `Vec<u64>` bitset with HW-POPCNT set-difference/intersection.
#[derive(Default)]
pub(crate) struct BitSet {
    words: Vec<u64>,
    used: usize,
    len: u32,
}

impl BitSet {
    #[inline]
    pub fn clear(&mut self) {
        self.words[..self.used].fill(0);
        self.used = 0;
        self.len = 0;
    }
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.clear();
        if src.used > self.words.len() {
            self.words.resize(src.used.next_power_of_two(), 0);
        }
        self.words[..src.used].copy_from_slice(&src.words[..src.used]);
        self.used = src.used;
        self.len = src.len;
    }
    #[inline]
    pub fn len(&self) -> u32 {
        self.len
    }
    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words[..self.used]
    }
    pub fn heap_bytes(&self) -> usize {
        self.words.capacity() * 8
    }

    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        let w = (id as usize) >> 6;
        w < self.used && ((self.words[w] >> (id & 63)) & 1) != 0
    }
    #[inline]
    pub fn insert(&mut self, id: u32) -> bool {
        let w = (id as usize) >> 6;
        if w >= self.words.len() {
            self.words.resize((w + 1).next_power_of_two().max(8), 0);
        }
        if w >= self.used {
            self.used = w + 1;
        }
        let bit = 1u64 << (id & 63);
        let fresh = (self.words[w] & bit) == 0;
        self.words[w] |= bit;
        self.len += u32::from(fresh);
        fresh
    }
    #[inline]
    pub fn insert_capped(&mut self, id: u32, cap: usize) -> bool {
        if self.contains(id) {
            return false;
        }
        if (self.len as usize) >= cap {
            return true;
        }
        self.insert(id);
        false
    }
    #[inline]
    pub fn diff_count(&self, sub: &Self) -> u64 {
        bitset_popcnt_op(&self.words[..self.used], &sub.words[..sub.used], None)
    }
    #[inline]
    pub fn diff_inter_count(&self, sub: &Self, mask: &Self) -> u64 {
        bitset_popcnt_op(
            &self.words[..self.used],
            &sub.words[..sub.used],
            Some(&mask.words[..mask.used]),
        )
    }
    #[inline]
    pub fn iter_ones(&self, mut f: impl FnMut(u32)) {
        for (wi, &word) in self.words[..self.used].iter().enumerate() {
            let mut w = word;
            while w != 0 {
                f(((wi << 6) + w.trailing_zeros() as usize) as u32);
                w &= w - 1;
            }
        }
    }
}

/// Seeded `u32` set with dirty-slot clear for zero-allocation 4-gram tracking.
#[derive(Default)]
pub(crate) struct U32Set {
    slots: Vec<u32>,
    used: Vec<u32>,
}

impl U32Set {
    pub fn reset(&mut self, est: usize) {
        let cap = pow2_cap(est.clamp(32, 4096), 64);
        if self.slots.len() < cap {
            self.slots.resize(cap, EMPTY_SLOT);
        }
        if self.used.len() * 4 <= self.slots.len() {
            for &i in &self.used {
                self.slots[i as usize] = EMPTY_SLOT;
            }
        } else {
            self.slots.fill(EMPTY_SLOT);
        }
        self.used.clear();
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.used.len()
    }
    pub fn heap_bytes(&self) -> usize {
        (self.slots.capacity() + self.used.capacity()) * 4
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_aids_batch(
        &mut self,
        aids: &[u8],
        w: &mut u32,
        cnt: &mut u32,
        tot: &mut u32,
        seed: [u64; 2],
        cap: usize,
        trunc: &mut u8,
    ) {
        let (mut cw, mut cc, mut ct) = (*w, *cnt, *tot);
        let need = self.used.len().saturating_add(aids.len()).min(cap);
        if need * 10 >= self.slots.len() * 7 {
            while need * 10 >= self.slots.len() * 7 {
                self.grow(seed);
            }
        }
        let mask = self.slots.len() - 1;
        for &a in aids {
            cw = (cw << 8) | u32::from(a);
            cc = cc.saturating_add(1);
            if cc < 4 {
                continue;
            }
            ct = ct.saturating_add(1);
            let k = if cw == EMPTY_SLOT { cw ^ 1 } else { cw };
            let mut idx = mix_u32(k, seed) & mask;
            loop {
                let s = self.slots[idx];
                if s == k {
                    break;
                }
                if s == EMPTY_SLOT {
                    if self.used.len() >= cap {
                        *trunc |= crate::novel::TRUNC_DISTINCT_KEYS;
                        break;
                    }
                    self.slots[idx] = k;
                    self.used.push(idx as u32);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        (*w, *cnt, *tot) = (cw, cc, ct);
    }

    #[inline]
    pub fn contains(&self, key: u32, seed: [u64; 2]) -> bool {
        if self.used.is_empty() {
            return false;
        }
        let k = if key == EMPTY_SLOT { key ^ 1 } else { key };
        let mask = self.slots.len() - 1;
        let mut idx = mix_u32(k, seed) & mask;
        loop {
            let s = self.slots[idx];
            if s == k {
                return true;
            }
            if s == EMPTY_SLOT {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn inter_count(&self, o: &Self, seed: [u64; 2]) -> u64 {
        let (sm, lg) = if self.used.len() <= o.used.len() {
            (self, o)
        } else {
            (o, self)
        };
        sm.used
            .iter()
            .filter(|&&i| lg.contains(sm.slots[i as usize], seed))
            .count() as u64
    }

    #[cold]
    fn grow(&mut self, seed: [u64; 2]) {
        let ncap = (self.slots.len() * 2).max(128);
        let (mut ns, mask) = (vec![EMPTY_SLOT; ncap], ncap - 1);
        let mut nu = Vec::with_capacity(self.used.capacity().max(self.used.len()));
        for &old in &self.used {
            let k = self.slots[old as usize];
            let mut idx = mix_u32(k, seed) & mask;
            while ns[idx] != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            ns[idx] = k;
            nu.push(idx as u32);
        }
        (self.slots, self.used) = (ns, nu);
    }
}

/// Seeded `u64 -> u32` frequency map with deterministic sorted export.
#[derive(Default)]
pub(crate) struct U64CountMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    used: Vec<u32>,
}

impl U64CountMap {
    pub fn reset(&mut self, est: usize) {
        let cap = pow2_cap(est.clamp(32, 2048), 64);
        if self.keys.len() < cap {
            self.keys.resize(cap, EMPTY_KEY64);
            self.vals.resize(cap, 0);
        }
        if self.used.len() * 4 <= self.keys.len() {
            for &i in &self.used {
                self.keys[i as usize] = EMPTY_KEY64;
            }
        } else {
            self.keys.fill(EMPTY_KEY64);
        }
        self.used.clear();
    }
    pub fn heap_bytes(&self) -> usize {
        self.keys.capacity() * 8 + (self.vals.capacity() + self.used.capacity()) * 4
    }

    #[inline]
    pub fn bump_capped(&mut self, key: u64, cap: usize, seed: [u64; 2]) -> bool {
        let k = if key == EMPTY_KEY64 { key ^ 1 } else { key };
        if self.used.len() * 10 >= self.keys.len() * 7 {
            self.grow(seed);
        }
        let mask = self.keys.len() - 1;
        let mut idx = mix_u64(k, seed) & mask;
        loop {
            let s = self.keys[idx];
            if s == k {
                self.vals[idx] = self.vals[idx].saturating_add(1);
                return false;
            }
            if s == EMPTY_KEY64 {
                if self.used.len() >= cap {
                    return true;
                }
                self.keys[idx] = k;
                self.vals[idx] = 1;
                self.used.push(idx as u32);
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    pub fn copy_counts(&self, out: &mut Vec<u32>) {
        out.clear();
        out.extend(self.used.iter().map(|&i| self.vals[i as usize]));
    }

    #[cold]
    pub fn to_sorted_vec(&self) -> Vec<(u64, u16)> {
        let mut out: Vec<(u64, u16)> = self
            .used
            .iter()
            .map(|&i| {
                (
                    self.keys[i as usize],
                    self.vals[i as usize].min(u32::from(u16::MAX)) as u16,
                )
            })
            .collect();
        heapsort_by_u64(&mut out, |e| e.0);
        out
    }

    #[cold]
    fn grow(&mut self, seed: [u64; 2]) {
        let ncap = (self.keys.len() * 2).max(128);
        let (mut nk, mut nv, mask) = (vec![EMPTY_KEY64; ncap], vec![0u32; ncap], ncap - 1);
        let mut nu = Vec::with_capacity(self.used.capacity().max(self.used.len()));
        for &old in &self.used {
            let (k, v) = (self.keys[old as usize], self.vals[old as usize]);
            let mut idx = mix_u64(k, seed) & mask;
            while nk[idx] != EMPTY_KEY64 {
                idx = (idx + 1) & mask;
            }
            nk[idx] = k;
            nv[idx] = v;
            nu.push(idx as u32);
        }
        (self.keys, self.vals, self.used) = (nk, nv, nu);
    }
}

/// Compact O(n log n) in-place heapsort (avoids extra `core::slice::sort` monomorphizations).
#[cold]
pub(crate) fn heapsort_by_u64<T>(s: &mut [T], key: impl Fn(&T) -> u64) {
    let n = s.len();
    if n < 2 {
        return;
    }
    let sift = |a: &mut [T], mut root: usize, end: usize| loop {
        let mut ch = 2 * root + 1;
        if ch >= end {
            break;
        }
        if ch + 1 < end && key(&a[ch]) < key(&a[ch + 1]) {
            ch += 1;
        }
        if key(&a[root]) < key(&a[ch]) {
            a.swap(root, ch);
            root = ch;
        } else {
            break;
        }
    };
    for i in (0..n / 2).rev() {
        sift(s, i, n);
    }
    for end in (1..n).rev() {
        s.swap(0, end);
        sift(s, 0, end);
    }
}

/// Reusable per-thread scratch workspace (`0` steady-state allocations per diff, `<= 1.5 MiB` peak).
pub struct Workspace {
    pub(crate) seed: [u64; 2],
    pub(crate) intern: Interner,
    pub(crate) mix_cls: ClassMap,
    pub(crate) v05: V05State,
    pub(crate) s4: S4State,
    pub(crate) novel: NovelState,
    pub(crate) path_ranges: Vec<(u16, u16)>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Workspace {
    #[must_use]
    pub fn new() -> Self {
        Self {
            seed: process_hash_seed(),
            intern: Interner::default(),
            mix_cls: ClassMap::default(),
            v05: V05State::default(),
            s4: S4State::default(),
            novel: NovelState::default(),
            path_ranges: Vec::new(),
        }
    }

    #[cold]
    pub(crate) fn reset_for_diff(&mut self, diff_len: usize, fs: FeatureSet, full_outputs: bool) {
        let est = diff_len / 40;
        let prev_cls = self.mix_cls.len();
        self.intern.reset(est);
        self.mix_cls.reset(est);
        self.v05.reset(fs);
        self.s4.reset(fs);
        self.novel.reset(fs, full_outputs, prev_cls, diff_len / 10);
    }

    #[must_use]
    pub fn peak_bytes(&self) -> usize {
        self.intern.heap_bytes()
            + self.mix_cls.heap_bytes()
            + self.v05.heap_bytes()
            + self.s4.heap_bytes()
            + self.novel.heap_bytes()
            + self.path_ranges.capacity() * 4
    }
}
