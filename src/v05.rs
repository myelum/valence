//! Pure-integer (`Q10 i16`) v0.5 Wave64 FHRR holographic geometry, guard field, and bivectors.

use crate::diff::{classify_file, parse_git_b_path, truncate_utf8};
use crate::intern::{IDENT_CONT, Interner, PROP_KW, PROP_V05_GUARD, mix_u64};
use crate::math::{
    CHANNELS, COS_LUT, FNV_OFFSET_BASIS, LF_LUT, Q12, SCALE_UNIT, div_round_q10,
    div_round_signed_i128, div_round_signed_q10, fnv64_byte, fnv64_finish, fnv64_mix, fnv64_pair,
    log1p_q12_to_q10, shannon_entropy_q12, slog1p_u64_q10, splitmix64_next,
};
use crate::novel::TRUNC_LINE_BYTES;
use crate::tables::{
    FeatureSet, FileInfo, FileRole, LangId, char_literal_end, is_comment_line, is_import_line,
};

pub const MAX_V05_SCAN_LINES: u32 = 131_072;
const MAX_V05_DIFF_LINES: u32 = 4_000;
const MAX_V05_LINE_BYTES: usize = 4_096;
const PHASOR_SEED: u64 = 0x5150_494E_4F52_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave64 {
    pub re: [i32; CHANNELS],
    pub im: [i32; CHANNELS],
}
impl Default for Wave64 {
    fn default() -> Self {
        Self::ZERO
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wave64Sum {
    pub re: [i64; CHANNELS],
    pub im: [i64; CHANNELS],
}
impl Default for Wave64Sum {
    fn default() -> Self {
        Self::ZERO
    }
}

const fn build_cos_sin_lut() -> [(i16, i16); 256] {
    let (mut t, mut k) = ([(0i16, 0i16); 256], 0usize);
    while k < 256 {
        t[k] = (COS_LUT[k], COS_LUT[(k as u8).wrapping_sub(64) as usize]);
        k += 1;
    }
    t
}
static COS_SIN_LUT: [(i16, i16); 256] = build_cos_sin_lut();

impl Wave64 {
    pub const ZERO: Self = Self {
        re: [0; CHANNELS],
        im: [0; CHANNELS],
    };
    #[inline]
    pub fn add_slot(&mut self, slot: u16) {
        let mut st = PHASOR_SEED ^ u64::from(slot & 0x3FFF);
        for blk in 0..8 {
            let mut w = splitmix64_next(&mut st);
            for k in 0..8 {
                let (cr, ci) = COS_SIN_LUT[(w & 0xFF) as usize];
                self.re[blk * 8 + k] += i32::from(cr);
                self.im[blk * 8 + k] += i32::from(ci);
                w >>= 8;
            }
        }
    }
    pub fn norm2_i128(&self) -> i128 {
        self.re.iter().zip(&self.im).fold(0i128, |a, (&r, &m)| {
            a + i128::from(r) * i128::from(r) + i128::from(m) * i128::from(m)
        })
    }
    pub fn dot_i128(&self, o: &Self) -> i128 {
        self.re
            .iter()
            .zip(&self.im)
            .zip(o.re.iter().zip(&o.im))
            .fold(0i128, |a, ((&ar, &ai), (&br, &bi))| {
                a + i128::from(ar) * i128::from(br) + i128::from(ai) * i128::from(bi)
            })
    }
}

impl Wave64Sum {
    pub const ZERO: Self = Self {
        re: [0; CHANNELS],
        im: [0; CHANNELS],
    };
    pub fn add_wave(&mut self, o: &Wave64) {
        for i in 0..CHANNELS {
            self.re[i] += i64::from(o.re[i]);
            self.im[i] += i64::from(o.im[i]);
        }
    }
    pub fn dot_i128(&self, o: &Self) -> i128 {
        self.re
            .iter()
            .zip(&self.im)
            .zip(o.re.iter().zip(&o.im))
            .fold(0i128, |a, ((&ar, &ai), (&br, &bi))| {
                a + i128::from(ar) * i128::from(br) + i128::from(ai) * i128::from(bi)
            })
    }
}

struct Bitset16K {
    words: [u64; 256],
}
impl Default for Bitset16K {
    fn default() -> Self {
        Self { words: [0; 256] }
    }
}
impl Bitset16K {
    fn clear(&mut self) {
        self.words.fill(0);
    }
    #[inline]
    fn insert(&mut self, slot: u16) -> bool {
        let (w, bit) = (((slot as usize) >> 6) & 255, 1u64 << (slot & 63));
        let fresh = (self.words[w] & bit) == 0;
        self.words[w] |= bit;
        fresh
    }
}

#[derive(Default)]
struct WavePair {
    wp: Wave64,
    wn: Wave64,
    bp: Bitset16K,
    bn: Bitset16K,
}
impl WavePair {
    fn clear(&mut self) {
        (self.wp, self.wn) = (Wave64::ZERO, Wave64::ZERO);
        self.bp.clear();
        self.bn.clear();
    }
    #[inline]
    fn insert(&mut self, is_add: bool, slot: u16) {
        let (bs, w) = if is_add {
            (&mut self.bp, &mut self.wp)
        } else {
            (&mut self.bn, &mut self.wn)
        };
        if bs.insert(slot) {
            w.add_slot(slot);
        }
    }
}

#[derive(Default)]
struct GuardFieldAcc {
    tot_p: Wave64Sum,
    tot_n: Wave64Sum,
    ea_raw: i128,
    ed_raw: i128,
    c_wf_raw: i128,
}
impl GuardFieldAcc {
    fn push_file(&mut self, ch: &WavePair) {
        self.tot_p.add_wave(&ch.wp);
        self.tot_n.add_wave(&ch.wn);
        self.ea_raw += ch.wp.norm2_i128();
        self.ed_raw += ch.wn.norm2_i128();
        self.c_wf_raw += ch.wp.dot_i128(&ch.wn);
    }
    #[cold]
    fn finalize_q10(&self) -> [i16; 6] {
        let sc = i128::from(Q12);
        let ea = div_round_signed_i128(self.ea_raw.saturating_mul(sc), SCALE_UNIT);
        let ed = div_round_signed_i128(self.ed_raw.saturating_mul(sc), SCALE_UNIT);
        let cw = if ea >= 0 {
            div_round_signed_i128(self.c_wf_raw.saturating_mul(sc), SCALE_UNIT)
        } else {
            0
        };
        let ct = div_round_signed_i128(
            self.tot_p.dot_i128(&self.tot_n).saturating_mul(sc),
            SCALE_UNIT,
        );
        let (cwp, ctp) = (cw.max(0) as u64, ct.max(0) as u64);
        let (ua, ud) = ((ea - cw).max(0) as u64, (ed - cw).max(0) as u64);
        let cr_d = (ea.max(0) as u128)
            .saturating_add(ed.max(0) as u128)
            .saturating_add(Q12 as u128);
        let dr_d = u128::from(ua)
            .saturating_add(u128::from(ud))
            .saturating_add(Q12 as u128);
        [
            log1p_q12_to_q10(cwp),
            log1p_q12_to_q10(ctp),
            log1p_q12_to_q10(ua),
            log1p_q12_to_q10(ud),
            div_round_q10(u128::from(cwp), cr_d),
            div_round_signed_q10(i128::from(ua) - i128::from(ud), dr_d),
        ]
    }
}

struct BivectorAcc {
    raw: [i64; CHANNELS],
}
impl Default for BivectorAcc {
    fn default() -> Self {
        Self { raw: [0; CHANNELS] }
    }
}
impl BivectorAcc {
    fn push_file(&mut self, ch: &WavePair) {
        for c in 0..CHANNELS {
            let (pr, pi, nr, ni) = (
                i64::from(ch.wp.re[c]),
                i64::from(ch.wp.im[c]),
                i64::from(ch.wn.re[c]),
                i64::from(ch.wn.im[c]),
            );
            self.raw[c] = self.raw[c].saturating_add(pr * ni - pi * nr);
        }
    }
    #[cold]
    fn norm_log1p_q10(&self) -> i16 {
        let s: u128 = self.raw.iter().fold(0u128, |a, &v| {
            let x = u128::from(v.unsigned_abs());
            a.saturating_add(x.saturating_mul(x))
        });
        if s == 0 {
            return 0;
        }
        let sc = SCALE_UNIT as u128;
        let x = if s <= (u128::MAX >> 24) {
            ((s << 24).isqrt() + (sc >> 1)) / sc
        } else {
            ((s.isqrt() << 12) + (sc >> 1)) / sc
        };
        log1p_q12_to_q10(x.min(u128::from(u64::MAX)) as u64)
    }
}

#[inline]
fn hash_line_raw_and_norm(bytes: &[u8]) -> (u64, u8, Option<u16>) {
    let (mut hr, mut hn, mut fl, mut sp, mut nlen) =
        (FNV_OFFSET_BASIS, FNV_OFFSET_BASIS, 0u8, false, 0usize);
    for &b in bytes {
        hr = fnv64_byte(hr, b);
        fl |= LF_LUT[usize::from(b)];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            if !sp {
                hn = fnv64_byte(hn, b' ');
                sp = true;
                nlen += 1;
            }
        } else {
            hn = fnv64_byte(hn, b);
            sp = false;
            nlen += 1;
        }
    }
    let norm = (nlen >= 4).then(|| (fnv64_finish(hn) & 0x3FFF) as u16);
    (fnv64_finish(hr), fl, norm)
}

#[derive(Default)]
struct DirSet {
    arena: Vec<u8>,
    slots: Vec<(u32, u32)>,
    len: usize,
}
impl DirSet {
    fn reset(&mut self) {
        self.arena.clear();
        self.len = 0;
        if self.slots.len() < 64 {
            self.slots.resize(64, (u32::MAX, 0));
        }
        self.slots.fill((u32::MAX, 0));
    }
    fn heap_bytes(&self) -> usize {
        self.arena.capacity() + self.slots.capacity() * 8
    }
    #[cold]
    fn insert(&mut self, s: &str, seed: [u64; 2]) {
        if self.len * 10 >= self.slots.len() * 7 {
            let ncap = self.slots.len() * 2;
            let (mut ns, mask) = (vec![(u32::MAX, 0); ncap], ncap - 1);
            for &(o, l) in &self.slots {
                if o == u32::MAX {
                    continue;
                }
                let mut i = mix_u64(
                    fnv64_mix(&self.arena[o as usize..o as usize + l as usize]),
                    seed,
                ) & mask;
                while ns[i].0 != u32::MAX {
                    i = (i + 1) & mask;
                }
                ns[i] = (o, l);
            }
            self.slots = ns;
        }
        let (b, mask) = (s.as_bytes(), self.slots.len() - 1);
        let mut idx = mix_u64(fnv64_mix(b), seed) & mask;
        loop {
            let (o, l) = self.slots[idx];
            if o == u32::MAX {
                let no = self.arena.len() as u32;
                self.arena.extend_from_slice(b);
                self.slots[idx] = (no, b.len() as u32);
                self.len += 1;
                return;
            }
            if l as usize == b.len() && &self.arena[o as usize..o as usize + l as usize] == b {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

#[derive(Default)]
struct V05Counts {
    r_la: [u64; 5],
    r_ld: [u64; 5],
    r_f: [u64; 5],
    r_new: [u64; 5],
    h_role: [u64; 5],
    new_la: u64,
    mod_prod_la: u64,
    tot_hunks: u64,
    len_add: u64,
    len_del: u64,
    max_hunk_add: u64,
    cur_hunk_add: u64,
    kw: [u64; 20],
}

#[derive(Default)]
pub(crate) struct V05State {
    fs: FeatureSet,
    c: V05Counts,
    file_churns: Vec<u32>,
    prod_churns: Vec<u32>,
    dirs: DirSet,
    f_guard: GuardFieldAcc,
    biv_pid: BivectorAcc,
    biv_pl: BivectorAcc,
    pid_ch: WavePair,
    pl_ch: WavePair,
    g_ch: WavePair,
    pub(crate) cur_role: Option<FileRole>,
    pub(crate) cur_lang: LangId,
    cur_is_new: bool,
    cur_la: u64,
    cur_ld: u64,
    pub(crate) total_lines: u32,
    pub(crate) seen_lines: u32,
    pub(crate) truncated_flags: u8,
}

impl V05State {
    #[cold]
    pub fn reset(&mut self, fs: FeatureSet) {
        self.fs = fs;
        self.c = V05Counts::default();
        self.file_churns.clear();
        self.prod_churns.clear();
        self.dirs.reset();
        (self.f_guard, self.biv_pid, self.biv_pl) = Default::default();
        self.pid_ch.clear();
        self.pl_ch.clear();
        self.g_ch.clear();
        (
            self.cur_role,
            self.cur_lang,
            self.cur_is_new,
            self.cur_la,
            self.cur_ld,
            self.total_lines,
            self.seen_lines,
            self.truncated_flags,
        ) = (None, LangId::Other, false, 0, 0, 0, 0, 0);
    }

    pub fn heap_bytes(&self) -> usize {
        self.dirs.heap_bytes() + (self.file_churns.capacity() + self.prod_churns.capacity()) * 4
    }

    #[inline]
    fn bump_kw(&mut self, slot: usize, is_add: bool) {
        self.c.kw[slot + usize::from(!is_add)] += 1;
    }

    #[cold]
    fn flush_file(&mut self) {
        let Some(role) = self.cur_role.take() else {
            return;
        };
        let ch = self
            .cur_la
            .saturating_add(self.cur_ld)
            .min(u64::from(u32::MAX)) as u32;
        self.file_churns.push(ch);
        if role == FileRole::ProdJava {
            self.prod_churns.push(ch);
            if !self.cur_is_new {
                self.c.mod_prod_la = self.c.mod_prod_la.saturating_add(self.cur_la);
            }
            self.biv_pid.push_file(&self.pid_ch);
            self.biv_pl.push_file(&self.pl_ch);
            self.f_guard.push_file(&self.g_ch);
        }
        if self.cur_is_new {
            self.c.new_la = self.c.new_la.saturating_add(self.cur_la);
        }
        self.c.max_hunk_add = self.c.max_hunk_add.max(self.c.cur_hunk_add);
        self.c.cur_hunk_add = 0;
    }

    #[inline(always)]
    pub(crate) fn record_fused_ident(
        &mut self,
        is_add: bool,
        tok: &str,
        tid: u32,
        props: u16,
        intern: &mut Interner,
    ) {
        let kw = ((props >> 6) & 7) as usize;
        if kw > 0 {
            self.bump_kw((kw - 1) * 2, is_add);
        }
        if (props & PROP_V05_GUARD) != 0 {
            self.g_ch
                .insert(is_add, (fnv64_pair(b"G", tok.as_bytes()) & 0x3FFF) as u16);
        }
        if tok.len() >= 3 && (props & PROP_KW) == 0 {
            let h = intern.ensure_mix(tid, tok);
            self.pid_ch.insert(is_add, (h & 0x3FFF) as u16);
        }
    }

    #[inline(always)]
    pub(crate) fn record_fused_qmark(&mut self, is_add: bool, tag: &[u8], kw_slot: usize) {
        self.g_ch
            .insert(is_add, (fnv64_pair(b"G", tag) & 0x3FFF) as u16);
        self.bump_kw(kw_slot, is_add);
    }

    #[inline]
    fn bump_changed_meta(&mut self, role: FileRole, is_add: bool, body_len: u64) {
        let ri = role as usize;
        if is_add {
            self.c.r_la[ri] += 1;
            self.cur_la += 1;
            self.c.cur_hunk_add += 1;
            self.c.len_add = self.c.len_add.saturating_add(body_len);
        } else {
            self.c.r_ld[ri] += 1;
            self.cur_ld += 1;
            self.c.len_del = self.c.len_del.saturating_add(body_len);
        }
    }

    #[inline]
    pub(crate) fn consume_fused_line(
        &mut self,
        pfx: u8,
        body_len: u64,
        trimmed: &str,
    ) -> (bool, Option<(u64, u8)>) {
        self.total_lines += 1;
        if pfx == b' ' {
            return (false, None);
        }
        let Some(role) = self.cur_role else {
            return (false, None);
        };
        let is_add = pfx == b'+';
        self.bump_changed_meta(role, is_add, body_len);
        if self.seen_lines >= MAX_V05_DIFF_LINES {
            return (false, None);
        }
        self.seen_lines += 1;
        if trimmed.is_empty() || role != FileRole::ProdJava {
            return (false, None);
        }
        self.bump_kw(18, is_add);
        let (raw_h, fl, norm) = hash_line_raw_and_norm(trimmed.as_bytes());
        if let Some(slot) = norm {
            self.pl_ch.insert(is_add, slot);
        }
        (true, Some((raw_h, fl)))
    }

    pub(crate) fn consume_line_defer<'a>(
        &mut self,
        line: &'a str,
        shared_git: Option<(&str, FileInfo)>,
        seed: [u64; 2],
    ) -> Option<(&'a str, bool)> {
        self.total_lines += 1;
        if line.starts_with("diff --git ") {
            self.flush_file();
            let (path, info) = match shared_git {
                Some((p, i)) => (std::borrow::Cow::Borrowed(p), i),
                None => {
                    let bp = parse_git_b_path(line);
                    let (i, _) = classify_file(&bp, self.fs);
                    (bp, i)
                }
            };
            (
                self.cur_role,
                self.cur_lang,
                self.cur_is_new,
                self.cur_la,
                self.cur_ld,
            ) = (Some(info.role), info.lang, false, 0, 0);
            self.c.r_f[info.role as usize] += 1;
            self.dirs
                .insert(path.rfind('/').map_or("", |sl| &path[..sl]), seed);
            self.pid_ch.clear();
            self.pl_ch.clear();
            self.g_ch.clear();
            return None;
        }
        let role = self.cur_role?;
        if line.starts_with("new file mode ") {
            if !self.cur_is_new {
                self.cur_is_new = true;
                self.c.r_new[role as usize] += 1;
            }
            return None;
        }
        if line.starts_with("@@ ") {
            self.c.max_hunk_add = self.c.max_hunk_add.max(self.c.cur_hunk_add);
            self.c.cur_hunk_add = 0;
            self.c.tot_hunks += 1;
            self.c.h_role[role as usize] += 1;
            return None;
        }
        if line.is_empty() || line.starts_with("+++") || line.starts_with("---") {
            return None;
        }
        let pfx = line.as_bytes()[0];
        if pfx != b'+' && pfx != b'-' {
            return None;
        }
        let is_add = pfx == b'+';
        self.bump_changed_meta(role, is_add, (line.len() - 1) as u64);
        if self.seen_lines >= MAX_V05_DIFF_LINES {
            return None;
        }
        self.seen_lines += 1;
        let raw_body = &line[1..];
        let body = if raw_body.len() > MAX_V05_LINE_BYTES {
            self.truncated_flags |= TRUNC_LINE_BYTES;
            truncate_utf8(raw_body, MAX_V05_LINE_BYTES)
        } else {
            raw_body
        };
        let t = body.trim_matches([' ', '\t']);
        if t.is_empty() {
            return None;
        }
        let (is_cmt, is_imp) = (
            is_comment_line(t, self.cur_lang, self.fs),
            is_import_line(t, self.cur_lang, self.fs),
        );
        if matches!(role, FileRole::ProdJava | FileRole::TestJava) {
            if is_cmt {
                self.bump_kw(14, is_add);
                return None;
            }
            if is_imp {
                self.bump_kw(16, is_add);
                return None;
            }
        }
        if role != FileRole::ProdJava {
            return None;
        }
        self.bump_kw(18, is_add);
        if let (_, _, Some(slot)) = hash_line_raw_and_norm(t.as_bytes()) {
            self.pl_ch.insert(is_add, slot);
        }
        Some((body, is_add))
    }

    #[cold]
    pub(crate) fn scan_deferred(
        &mut self,
        body: &str,
        is_add: bool,
        intern: &mut Interner,
        seed: [u64; 2],
    ) {
        let (bytes, poly, mut i) = (
            body.as_bytes(),
            self.fs == FeatureSet::V11 && self.cur_lang != LangId::Java,
            0usize,
        );
        while i < bytes.len() {
            let c = bytes[i];
            if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
                continue;
            }
            if poly {
                if (c == b'/' && bytes.get(i + 1) == Some(&b'/'))
                    || (c == b'#' && self.cur_lang == LangId::Python)
                {
                    break;
                }
                if c == b'"'
                    || c == b'`'
                    || (c == b'\'' && matches!(self.cur_lang, LangId::Python | LangId::TsJs))
                {
                    let mut j = i + 1;
                    while j < bytes.len() && bytes[j] != c {
                        j += 1 + usize::from(bytes[j] == b'\\' && j + 1 < bytes.len());
                    }
                    i = (j + 1).min(bytes.len());
                    continue;
                }
                if c == b'\''
                    && let Some(nx) = char_literal_end(bytes, i)
                {
                    i = nx;
                    continue;
                }
                if c == b'?' {
                    let nb = bytes.get(i + 1).copied();
                    if self.cur_lang == LangId::TsJs && matches!(nb, Some(b'.' | b'?')) {
                        self.record_fused_qmark(
                            is_add,
                            if nb == Some(b'.') { b"?." } else { b"??" },
                            if nb == Some(b'?') { 2 } else { 0 },
                        );
                        i += 2;
                        continue;
                    }
                    if self.cur_lang == LangId::Rust {
                        self.record_fused_qmark(is_add, b"?", 4);
                        i += 1;
                        continue;
                    }
                }
            }
            if c.is_ascii_alphabetic() || c == b'_' {
                let mut j = i + 1;
                while j < bytes.len() && IDENT_CONT[usize::from(bytes[j])] != 0 {
                    j += 1;
                }
                let tok = &body[i..j];
                let (tid, _, info) = intern.lookup_with_props(tok, self.cur_lang, self.fs, seed);
                self.record_fused_ident(is_add, tok, tid, info.props, intern);
                i = j;
            } else {
                i += 1;
            }
        }
    }

    #[cold]
    pub(crate) fn finalize(&mut self) -> ([i16; 28], [i16; 32], u8) {
        self.flush_file();
        let c = &self.c;
        let (tot_la, tot_ld, tot_f): (u64, u64, u64) =
            (c.r_la.iter().sum(), c.r_ld.iter().sum(), c.r_f.iter().sum());
        let tot_ch = tot_la.saturating_add(tot_ld);
        let mx = u64::from(self.file_churns.iter().copied().max().unwrap_or(0));
        let ent = |v: &[u32]| ((i64::from(shannon_entropy_q12(v)) + 2) >> 2) as i16;
        let flag = |b: bool| if b { 1024 } else { 0 };
        let core28 = [
            slog1p_u64_q10(tot_la),
            slog1p_u64_q10(tot_ld),
            slog1p_u64_q10(tot_f),
            slog1p_u64_q10(self.dirs.len as u64),
            ent(&self.file_churns),
            ent(&self.prod_churns),
            div_round_q10(u128::from(c.tot_hunks), u128::from(tot_f) + 1),
            if tot_ch > 0 {
                div_round_q10(u128::from(mx), u128::from(tot_ch))
            } else {
                0
            },
            slog1p_u64_q10(c.r_la[0]),
            slog1p_u64_q10(c.r_la[1]),
            slog1p_u64_q10(c.r_la[2]),
            slog1p_u64_q10(c.r_ld[0]),
            slog1p_u64_q10(c.r_ld[1]),
            slog1p_u64_q10(c.r_f[0]),
            slog1p_u64_q10(c.r_f[1]),
            slog1p_u64_q10(c.r_new[0]),
            slog1p_u64_q10(c.new_la),
            slog1p_u64_q10(c.mod_prod_la),
            slog1p_u64_q10(c.tot_hunks),
            slog1p_u64_q10(c.h_role[0]),
            div_round_q10(u128::from(c.r_ld[0]), u128::from(c.r_la[0] + c.r_ld[0]) + 1),
            div_round_q10(u128::from(c.r_la[0]), u128::from(tot_la) + 1),
            div_round_q10(u128::from(c.r_la[1]), u128::from(tot_la) + 1),
            div_round_q10(u128::from(c.new_la), u128::from(tot_la) + 1),
            flag(c.r_f[1] > 0 && c.r_f[0] == 0),
            flag(c.r_f[4] > 0 && c.r_f[0..4] == [0; 4]),
            flag(c.r_f[0] == 0 && c.r_f[1] == 0),
            flag(c.r_f[0] > 0 && c.r_f[1] > 0),
        ];
        let mut extra32 = [0i16; 32];
        for (dst, &cnt) in extra32[0..20].iter_mut().zip(&c.kw) {
            *dst = slog1p_u64_q10(cnt);
        }
        extra32[20] = slog1p_u64_q10(c.max_hunk_add);
        extra32[21] = div_round_q10(u128::from(c.len_add), (u128::from(tot_la) + 1) * 100);
        extra32[22] = div_round_q10(u128::from(c.len_del), (u128::from(tot_ld) + 1) * 100);
        extra32[23] = div_round_q10(u128::from(c.kw[18]), u128::from(c.r_la[0]) + 1);
        extra32[24..30].copy_from_slice(&self.f_guard.finalize_q10());
        extra32[30] = self.biv_pid.norm_log1p_q10();
        extra32[31] = self.biv_pl.norm_log1p_q10();
        (core28, extra32, self.truncated_flags)
    }
}
