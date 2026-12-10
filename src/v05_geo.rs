//! Pure-integer (`Q10 i16`) `v0.5` diff geometry (`core_geo28` + `extra_geo32`) for VALENCE v1.0.
//!
//! Zero floating-point types/operations, zero `unsafe`, zero RNG. Matches `extract_v05.cpp`
//! (`dense_v04[0..28]` and `extra_geo[0..32]`) including the mutating linear `splitmix64`
//! codebook state and Clifford antisymmetric bivector norms.

use std::collections::BTreeSet;

use crate::full184::{
    BivectorAcc, GuardFieldAcc, WaveChannelPair, div_round_q10, is_v05_guard_tok,
};
use crate::math::{fnv64_mix, fnv64_pair, shannon_entropy_q12};
use crate::scan::FileRole;
use crate::scan::{JAVA_KEYWORDS, classify_role, parse_git_b_path};
use crate::stats::{TRUNC_LINE_BYTES, TRUNC_TOTAL_LINES, slog1p_u64_q10, truncate_utf8};

const MAX_V05_DIFF_LINES: u32 = 4_000;
const MAX_V05_SCAN_LINES: u32 = 131_072;
const MAX_V05_LINE_BYTES: usize = 4_096;

/// Output of the `v0.5` geometry + guard/bivector physics pass in `Q10 i16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct V05GeoOut {
    pub core_geo28: [i16; 28],
    pub extra_geo32: [i16; 32],
    pub truncated_flags: u8,
}

fn hash_norm_v05(trimmed: &str) -> Option<u16> {
    let mut norm = Vec::with_capacity(trimmed.len());
    let mut sp = false;
    for &b in trimmed.as_bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            if !sp {
                norm.push(b' ');
                sp = true;
            }
        } else {
            norm.push(b);
            sp = false;
        }
    }
    (norm.len() >= 4).then(|| (fnv64_mix(&norm) & 0x3FFF) as u16)
}

#[derive(Default)]
struct KwCounts {
    counts: [u64; 20],
}

impl KwCounts {
    fn bump(&mut self, slot: usize, is_add: bool) {
        self.counts[slot + usize::from(!is_add)] += 1;
    }

    fn bump_prod_kw(&mut self, tok: &str, is_add: bool) {
        let slot = match tok {
            "if" | "else" => 0,
            "null" => 2,
            "try" | "catch" | "finally" | "throw" | "throws" => 4,
            "synchronized" | "volatile" | "lock" | "unlock" => 6,
            "return" | "break" | "continue" => 8,
            "for" | "while" | "switch" | "case" => 10,
            "new" => 12,
            _ => return,
        };
        self.bump(slot, is_add);
    }
}

#[derive(Default)]
struct V05State {
    role_la: [u64; 5],
    role_ld: [u64; 5],
    role_f: [u64; 5],
    role_new: [u64; 5],
    hunks_role: [u64; 5],
    new_la: u64,
    mod_prod_la: u64,
    tot_hunks: u64,
    len_add_sum: u64,
    len_del_sum: u64,
    max_hunk_add: u64,
    cur_hunk_add: u64,
    file_churns: Vec<u32>,
    prod_churns: Vec<u32>,
    dirs: BTreeSet<String>,
    kw: KwCounts,
    f_guard: GuardFieldAcc,
    biv_pid: BivectorAcc,
    biv_pl: BivectorAcc,
    pid_ch: WaveChannelPair,
    pl_ch: WaveChannelPair,
    g_ch: WaveChannelPair,
    cur_role: Option<FileRole>,
    cur_is_new: bool,
    cur_la: u64,
    cur_ld: u64,
    seen_lines: u32,
    truncated_flags: u8,
}

impl V05State {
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
                self.mod_prod_la = self.mod_prod_la.saturating_add(self.cur_la);
            }
            self.biv_pid.push_file(&self.pid_ch);
            self.biv_pl.push_file(&self.pl_ch);
            self.f_guard.push_file(&self.g_ch);
        }
        if self.cur_is_new {
            self.new_la = self.new_la.saturating_add(self.cur_la);
        }
        self.max_hunk_add = self.max_hunk_add.max(self.cur_hunk_add);
        self.cur_hunk_add = 0;
    }

    fn open_file(&mut self, line: &str) {
        self.flush_file();
        let bpath = parse_git_b_path(line);
        let role = classify_role(&bpath).0;
        self.cur_role = Some(role);
        (self.cur_is_new, self.cur_la, self.cur_ld) = (false, 0, 0);
        self.role_f[role as usize] += 1;
        let dir = bpath.rfind('/').map_or("", |sl| &bpath[..sl]);
        self.dirs.insert(dir.to_owned());
        self.pid_ch.clear();
        self.pl_ch.clear();
        self.g_ch.clear();
    }

    fn scan_prod_body(&mut self, body: &str, is_add: bool) {
        let bytes = body.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i];
            if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
                continue;
            }
            if c.is_ascii_alphabetic() || c == b'_' {
                let mut j = i + 1;
                while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                    j += 1;
                }
                let tok = &body[i..j];
                if tok.len() >= 3 && JAVA_KEYWORDS.binary_search(&tok).is_err() {
                    self.pid_ch
                        .insert(is_add, (fnv64_mix(tok.as_bytes()) & 0x3FFF) as u16);
                }
                if is_v05_guard_tok(tok) {
                    self.g_ch
                        .insert(is_add, (fnv64_pair(b"G", tok.as_bytes()) & 0x3FFF) as u16);
                }
                self.kw.bump_prod_kw(tok, is_add);
                i = j;
            } else if c.is_ascii_digit() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            } else {
                let step = usize::from(
                    i + 1 < bytes.len()
                        && matches!(
                            (c, bytes[i + 1]),
                            (b'=', b'=')
                                | (b'!', b'=')
                                | (b'<', b'=')
                                | (b'>', b'=')
                                | (b'&', b'&')
                                | (b'|', b'|')
                        ),
                );
                i += 1 + step;
            }
        }
    }

    fn consume_line(&mut self, raw_line: &str) {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.starts_with("diff --git ") {
            self.open_file(line);
            return;
        }
        let Some(role) = self.cur_role else {
            return;
        };
        let ridx = role as usize;
        if line.starts_with("new file mode ") {
            if !self.cur_is_new {
                self.cur_is_new = true;
                self.role_new[ridx] += 1;
            }
            return;
        }
        if line.starts_with("@@ ") {
            self.max_hunk_add = self.max_hunk_add.max(self.cur_hunk_add);
            self.cur_hunk_add = 0;
            self.tot_hunks += 1;
            self.hunks_role[ridx] += 1;
            return;
        }
        let is_add = line.starts_with('+') && !line.starts_with("+++");
        let is_del = line.starts_with('-') && !line.starts_with("---");
        if !is_add && !is_del {
            return;
        }
        let body_len = (line.len() - 1) as u64;
        if is_add {
            self.cur_la += 1;
            self.role_la[ridx] += 1;
            self.cur_hunk_add += 1;
            self.len_add_sum = self.len_add_sum.saturating_add(body_len);
        } else {
            self.cur_ld += 1;
            self.role_ld[ridx] += 1;
            self.len_del_sum = self.len_del_sum.saturating_add(body_len);
        }
        if self.seen_lines >= MAX_V05_DIFF_LINES {
            return;
        }
        self.seen_lines += 1;
        let raw_body = &line[1..];
        let body = if raw_body.len() > MAX_V05_LINE_BYTES {
            self.truncated_flags |= TRUNC_LINE_BYTES;
            truncate_utf8(raw_body, MAX_V05_LINE_BYTES)
        } else {
            raw_body
        };
        let trimmed = body.trim_matches([' ', '\t']);
        if trimmed.is_empty() {
            return;
        }
        let is_cmt = trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with("*/")
            || trimmed.starts_with('*');
        let is_imp = trimmed.starts_with("import ") || trimmed.starts_with("package ");
        if matches!(role, FileRole::ProdJava | FileRole::TestJava) {
            if is_cmt {
                self.kw.bump(14, is_add);
                return;
            }
            if is_imp {
                self.kw.bump(16, is_add);
                return;
            }
        }
        if role != FileRole::ProdJava {
            return;
        }
        self.kw.bump(18, is_add);
        if let Some(slot) = hash_norm_v05(trimmed) {
            self.pl_ch.insert(is_add, slot);
        }
        self.scan_prod_body(body, is_add);
    }

    fn finalize(mut self) -> V05GeoOut {
        self.flush_file();
        let tot_la: u64 = self.role_la.iter().sum();
        let tot_ld: u64 = self.role_ld.iter().sum();
        let tot_f: u64 = self.role_f.iter().sum();
        let tot_ch = tot_la.saturating_add(tot_ld);
        let mx = u64::from(self.file_churns.iter().copied().max().unwrap_or(0));
        let ent = |v: &[u32]| ((i64::from(shannon_entropy_q12(v)) + 2) >> 2) as i16;
        let flag = |b: bool| if b { 1024 } else { 0 };
        let (r_la, r_ld, r_f) = (self.role_la, self.role_ld, self.role_f);

        let core_geo28 = [
            slog1p_u64_q10(tot_la),
            slog1p_u64_q10(tot_ld),
            slog1p_u64_q10(tot_f),
            slog1p_u64_q10(self.dirs.len() as u64),
            ent(&self.file_churns),
            ent(&self.prod_churns),
            div_round_q10(u128::from(self.tot_hunks), u128::from(tot_f) + 1),
            if tot_ch > 0 {
                div_round_q10(u128::from(mx), u128::from(tot_ch))
            } else {
                0
            },
            slog1p_u64_q10(r_la[0]),
            slog1p_u64_q10(r_la[1]),
            slog1p_u64_q10(r_la[2]),
            slog1p_u64_q10(r_ld[0]),
            slog1p_u64_q10(r_ld[1]),
            slog1p_u64_q10(r_f[0]),
            slog1p_u64_q10(r_f[1]),
            slog1p_u64_q10(self.role_new[0]),
            slog1p_u64_q10(self.new_la),
            slog1p_u64_q10(self.mod_prod_la),
            slog1p_u64_q10(self.tot_hunks),
            slog1p_u64_q10(self.hunks_role[0]),
            div_round_q10(u128::from(r_ld[0]), u128::from(r_la[0] + r_ld[0]) + 1),
            div_round_q10(u128::from(r_la[0]), u128::from(tot_la) + 1),
            div_round_q10(u128::from(r_la[1]), u128::from(tot_la) + 1),
            div_round_q10(u128::from(self.new_la), u128::from(tot_la) + 1),
            flag(r_f[1] > 0 && r_f[0] == 0),
            flag(r_f[4] > 0 && r_f[0..4] == [0; 4]),
            flag(r_f[0] == 0 && r_f[1] == 0),
            flag(r_f[0] > 0 && r_f[1] > 0),
        ];

        let mut extra_geo32 = [0i16; 32];
        for (dst, &cnt) in extra_geo32[0..20].iter_mut().zip(&self.kw.counts) {
            *dst = slog1p_u64_q10(cnt);
        }
        extra_geo32[20] = slog1p_u64_q10(self.max_hunk_add);
        extra_geo32[21] =
            div_round_q10(u128::from(self.len_add_sum), (u128::from(tot_la) + 1) * 100);
        extra_geo32[22] =
            div_round_q10(u128::from(self.len_del_sum), (u128::from(tot_ld) + 1) * 100);
        extra_geo32[23] = div_round_q10(u128::from(self.kw.counts[18]), u128::from(r_la[0]) + 1);
        extra_geo32[24..30].copy_from_slice(&self.f_guard.finalize_q10());
        extra_geo32[30] = self.biv_pid.norm_log1p_q10();
        extra_geo32[31] = self.biv_pl.norm_log1p_q10();

        V05GeoOut {
            core_geo28,
            extra_geo32,
            truncated_flags: self.truncated_flags,
        }
    }
}

/// Extracts `core_geo28` (`[0..28]`) and `extra_geo32` (`[56..88]`) in pure integer `Q10`.
pub(crate) fn extract_v05_geo(diff: &str) -> V05GeoOut {
    let mut st = V05State::default();
    let sb = diff.as_bytes();
    let (mut pos, mut total_lines) = (0usize, 0u32);
    while pos < sb.len() {
        if total_lines >= MAX_V05_SCAN_LINES {
            st.truncated_flags |= TRUNC_TOTAL_LINES;
            break;
        }
        total_lines += 1;
        let (end, next) = match sb[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (sb.len(), sb.len()),
        };
        st.consume_line(&diff[pos..end]);
        pos = next;
    }
    st.finalize()
}
