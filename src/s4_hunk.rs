//! Pure-integer (`Q10 i16`) Stage-4 hunk structural physics (`struct_s4[12..28]` + `struct_s4[40..76]`).
//!
//! Drives the unified Stage-4 diff scan (combining `s4_exact` + `s4_atoms` + hunk/file physics)
//! with zero floating-point math, zero `unsafe`, and zero RNG.

use crate::full184::{div_round_q12, log1p_q12_to_q10, slog1p_half_q10, slog1p_half_u64_q10};
use crate::lang::{FeatureSet, LangId, classify_file};
use crate::math::log1p_count_q12;
use crate::s4_atoms::{
    HunkLines, S4Atom, analyze_hunk_image, is_ident_cont, is_ident_start, is_ignorable_line,
    is_lock_acq_for_lang, is_lock_rel_for_lang, parse_hunk_start_c, tokenize_line_atoms, trim_s4,
};
use crate::s4_exact::S4ExactAccum;
use crate::scan::{FileRole, parse_git_b_path};
use crate::stats::{TRUNC_LINE_BYTES, slog1p_i64_q10, slog1p_u64_q10, truncate_utf8};

const MAX_S4_DIFF_LINES: u32 = 4_000;
const MAX_S4_LINE_BYTES: usize = 4_096;

/// Output of the unified pure-integer Stage-4 pass (`s15[:,1,:]`, `struct_s4[0..28]`, `struct_s4[40..76]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct S4Out {
    pub s15_exact28: [i16; 28],
    pub struct_lo28: [i16; 28],
    pub struct_hi36: [i16; 36],
    pub truncated_flags: u8,
}

#[derive(Default)]
struct HunkScratch {
    atoms: Vec<S4Atom>,
    guarded: Vec<u64>,
    del_lhs: Vec<u64>,
    add_lhs: Vec<u64>,
}

#[derive(Default)]
struct HunkPhysics {
    cf_dq: [i64; 6],
    cf_trop_sum: u64,
    cf_trop_max: u64,
    cf_dyck_lock: u64,
    cf_swallow_delta: i64,
    cf_fin_del: u64,
    cf_ung_deref_delta: i64,
    cf_todo_delta: i64,
    cf_orphan: u64,
    riesz_tot_q12: u128,
    riesz_max_q12: u128,
    gap_sum: u128,
    gap_max: u64,
    gap_cnt: u64,
    min_start_c: u32,
    levy_ij_sum_2x: i64,
    levy_jk_sum_2x: i64,
    levy_ki_sum_2x: i64,
    levy_ij_max_2x: u64,
    levy_neg_max_2x: u64,
    levy_neg_cnt: u64,
    cls_bi_delta: [i64; 25],
    tot_hunks: u64,
    file_hunk_cm: Vec<(u32, u64)>,
}

impl HunkPhysics {
    fn new() -> Self {
        Self {
            min_start_c: 1_000_000,
            ..Self::default()
        }
    }

    fn tally_charge(
        &mut self,
        lines: &[&str],
        sgn: i64,
        ctx: (LangId, FeatureSet),
        dq: &mut [i64; 6],
        lhs_set: &mut Vec<u64>,
        atoms: &mut Vec<S4Atom>,
    ) {
        let (lang, fs) = ctx;
        for &sv in lines {
            if sv.contains("TODO") || sv.contains("FIXME") {
                self.cf_todo_delta += sgn;
            }
            let fin_hit = sv.contains("finally")
                || sv.contains(".close(")
                || (fs == FeatureSet::V11
                    && lang != LangId::Java
                    && (sv.contains("defer ") || sv.contains("free(")));
            if sgn < 0 && fin_hit {
                self.cf_fin_del += 1;
            }
            let bytes = sv.as_bytes();
            if let Some(eq) = sv.find('=')
                && eq > 0
                && bytes.get(eq + 1) != Some(&b'=')
                && (fs == FeatureSet::V10 || bytes.get(eq + 1) != Some(&b'>'))
                && !matches!(bytes[eq - 1], b'!' | b'<' | b'>')
            {
                let lhs_end = if fs == FeatureSet::V11 && bytes[eq - 1] == b':' {
                    eq - 1
                } else {
                    eq
                };
                tokenize_line_atoms(&sv[..lhs_end], lang, fs, atoms);
                if let Some(last) = atoms.last()
                    && last.is_ident
                    && !last.is_kw
                    && !lhs_set.contains(&last.hash)
                {
                    lhs_set.push(last.hash);
                }
            }
            tokenize_line_atoms(sv, lang, fs, atoms);
            for a in atoms.iter() {
                match a.cls {
                    1 => dq[0] += sgn,
                    0 => dq[1] += sgn,
                    3 => dq[5] += sgn,
                    _ => {}
                }
            }
            let mut i = 0;
            while i < bytes.len() {
                if is_ident_start(bytes[i]) {
                    let mut j = i + 1;
                    while j < bytes.len() && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    let t = &sv[i..j];
                    if is_lock_acq_for_lang(t, lang, fs) {
                        dq[2] += sgn;
                    }
                    if is_lock_rel_for_lang(t, lang, fs) {
                        dq[3] += sgn;
                    }
                    let is_branch = matches!(t, "if" | "else" | "for" | "while" | "case" | "catch")
                        || (fs == FeatureSet::V11
                            && lang != LangId::Java
                            && matches!(t, "elif" | "match" | "select" | "loop" | "except"));
                    if is_branch {
                        dq[4] += sgn;
                    }
                    i = j;
                } else {
                    i += 1;
                }
            }
        }
    }

    fn flush_hunk(
        &mut self,
        hunk_meta: (u32, u32, u32),
        ctx: (LangId, FeatureSet),
        bufs: &HunkLines<'_>,
        scratch: &mut HunkScratch,
    ) {
        let (cur_start_c, h_la, h_ld) = hunk_meta;
        let (lang, fs) = ctx;
        if h_la == 0 && h_ld == 0 {
            return;
        }
        self.tot_hunks += 1;
        self.min_start_c = self.min_start_c.min(cur_start_c);
        let pre = analyze_hunk_image(
            &bufs.pre,
            lang,
            fs,
            &mut scratch.atoms,
            &mut scratch.guarded,
        );
        let post = analyze_hunk_image(
            &bufs.post,
            lang,
            fs,
            &mut scratch.atoms,
            &mut scratch.guarded,
        );
        self.cf_swallow_delta += post.catch_swallow - pre.catch_swallow;
        self.cf_ung_deref_delta += post.unguarded_deref - pre.unguarded_deref;
        let (dij, djk, dki) = (
            post.levy_ij_2x - pre.levy_ij_2x,
            post.levy_jk_2x - pre.levy_jk_2x,
            post.levy_ki_2x - pre.levy_ki_2x,
        );
        self.levy_ij_sum_2x += dij;
        self.levy_jk_sum_2x += djk;
        self.levy_ki_sum_2x += dki;
        self.levy_ij_max_2x = self.levy_ij_max_2x.max(dij.unsigned_abs());
        if dij < 0 {
            self.levy_neg_cnt += 1;
            self.levy_neg_max_2x = self.levy_neg_max_2x.max(dij.unsigned_abs());
        }
        for k in 0..25 {
            self.cls_bi_delta[k] += post.cls_bi[k] - pre.cls_bi[k];
        }
        let mut dq = [0i64; 6];
        scratch.del_lhs.clear();
        scratch.add_lhs.clear();
        self.tally_charge(
            &bufs.add,
            1,
            ctx,
            &mut dq,
            &mut scratch.add_lhs,
            &mut scratch.atoms,
        );
        self.tally_charge(
            &bufs.del,
            -1,
            ctx,
            &mut dq,
            &mut scratch.del_lhs,
            &mut scratch.atoms,
        );
        for (dst, &delta) in self.cf_dq.iter_mut().zip(&dq) {
            *dst += delta;
        }
        let gdef = (dq[0] - 2 * dq[1]).max(0) as u64;
        self.cf_trop_sum = self.cf_trop_sum.saturating_add(gdef);
        self.cf_trop_max = self.cf_trop_max.max(gdef);
        self.cf_dyck_lock = self
            .cf_dyck_lock
            .saturating_add((dq[2] - dq[3]).unsigned_abs());
        if !scratch.del_lhs.is_empty() {
            for &sv in &bufs.ctx {
                tokenize_line_atoms(sv, lang, fs, &mut scratch.atoms);
                let hit = scratch.atoms.iter().any(|a| {
                    a.is_ident
                        && scratch.del_lhs.contains(&a.hash)
                        && !scratch.add_lhs.contains(&a.hash)
                });
                if hit {
                    self.cf_orphan += 1;
                }
            }
        }
        let m1 = log1p_count_q12(u64::from(h_la) + u64::from(h_ld)) as u64;
        let m2 = ((log1p_count_q12(dq[4].unsigned_abs().saturating_add(gdef)) as u64) + 1) >> 1;
        self.file_hunk_cm.push((cur_start_c, m1.saturating_add(m2)));
    }

    fn flush_file(&mut self) {
        if self.file_hunk_cm.is_empty() {
            return;
        }
        self.file_hunk_cm.sort_unstable();
        let (mut f_phi_q24, mut f_msum_q12): (u128, u128) = (0, 0);
        let len = self.file_hunk_cm.len();
        for a in 0..len {
            let (ca, ma) = self.file_hunk_cm[a];
            f_msum_q12 = f_msum_q12.saturating_add(u128::from(ma));
            if a + 1 < len {
                let g = u64::from(self.file_hunk_cm[a + 1].0.saturating_sub(ca));
                self.gap_sum = self.gap_sum.saturating_add(u128::from(g));
                self.gap_max = self.gap_max.max(g);
                self.gap_cnt += 1;
            }
            for &(cb, mb) in self.file_hunk_cm.iter().take((a + 32).min(len)).skip(a + 1) {
                let r = u128::from(cb.abs_diff(ca)) + 16;
                f_phi_q24 =
                    f_phi_q24.saturating_add((u128::from(ma) * u128::from(mb) + (r >> 1)) / r);
            }
        }
        let denom = f_msum_q12.saturating_add(4096);
        let f_riesz = (f_phi_q24 + (denom >> 1)) / denom;
        self.riesz_tot_q12 = self.riesz_tot_q12.saturating_add(f_riesz);
        self.riesz_max_q12 = self.riesz_max_q12.max(f_riesz);
        self.file_hunk_cm.clear();
    }

    fn finalize_tail_q10(&self) -> ([i16; 16], [i16; 36]) {
        let mid16 = [
            slog1p_i64_q10(self.cf_dq[0]),
            slog1p_i64_q10(self.cf_dq[1]),
            slog1p_i64_q10(self.cf_dq[2]),
            slog1p_i64_q10(self.cf_dq[3]),
            slog1p_i64_q10(self.cf_dq[4]),
            slog1p_i64_q10(self.cf_dq[5]),
            slog1p_u64_q10(self.cf_trop_sum),
            slog1p_u64_q10(self.cf_trop_max),
            slog1p_u64_q10(self.cf_dyck_lock),
            slog1p_i64_q10(self.cf_swallow_delta),
            slog1p_u64_q10(self.cf_fin_del),
            slog1p_i64_q10(self.cf_ung_deref_delta),
            slog1p_i64_q10(self.cf_todo_delta),
            slog1p_u64_q10(self.cf_orphan),
            if self.cf_swallow_delta > 0 || self.cf_orphan > 0 {
                1024
            } else {
                0
            },
            slog1p_u64_q10(self.tot_hunks),
        ];
        let mut hi36 = [0i16; 36];
        hi36[0] = slog1p_half_q10(self.levy_ij_sum_2x);
        hi36[1] = slog1p_half_q10(self.levy_jk_sum_2x);
        hi36[2] = slog1p_half_q10(self.levy_ki_sum_2x);
        hi36[3] = slog1p_half_u64_q10(self.levy_ij_max_2x);
        hi36[4] = slog1p_half_u64_q10(self.levy_neg_max_2x);
        hi36[5] = slog1p_u64_q10(self.levy_neg_cnt);
        hi36[6] = log1p_q12_to_q10(self.riesz_tot_q12.min(u128::from(u64::MAX)) as u64);
        hi36[7] = log1p_q12_to_q10(self.riesz_max_q12.min(u128::from(u64::MAX)) as u64);
        hi36[8] = log1p_q12_to_q10(if self.gap_cnt > 0 {
            div_round_q12(self.gap_sum, u128::from(self.gap_cnt))
        } else {
            0
        });
        hi36[9] = slog1p_u64_q10(self.gap_max);
        hi36[10] = if self.min_start_c < 1_000_000 {
            slog1p_u64_q10(u64::from(self.min_start_c))
        } else {
            0
        };
        for (dst, &v) in hi36[11..36].iter_mut().zip(&self.cls_bi_delta) {
            *dst = slog1p_i64_q10(v);
        }
        (mid16, hi36)
    }
}

#[inline]
fn is_s4_skip_header(line: &str) -> bool {
    line.starts_with("new file mode ")
        || line.starts_with("+++ ")
        || line.starts_with("--- ")
        || line.starts_with("index ")
        || line.starts_with("old mode ")
        || line.starts_with("new mode ")
        || line.starts_with("Binary files ")
}

fn push_hunk_body<'a>(
    pfx: u8,
    body: &'a str,
    bufs: &mut HunkLines<'a>,
    h_la: &mut u32,
    h_ld: &mut u32,
) -> Option<bool> {
    if pfx == b' ' {
        if bufs.ctx.len() < 48 {
            bufs.ctx.push(body);
        }
        if bufs.pre.len() < 128 {
            bufs.pre.push(body);
        }
        if bufs.post.len() < 128 {
            bufs.post.push(body);
        }
        return None;
    }
    if pfx == b'+' {
        *h_la += 1;
        if bufs.add.len() < 64 {
            bufs.add.push(body);
        }
        if bufs.post.len() < 128 {
            bufs.post.push(body);
        }
        return Some(true);
    }
    if pfx == b'-' {
        *h_ld += 1;
        if bufs.del.len() < 64 {
            bufs.del.push(body);
        }
        if bufs.pre.len() < 128 {
            bufs.pre.push(body);
        }
        return Some(false);
    }
    None
}

fn close_active_hunk(
    phys: &mut HunkPhysics,
    in_hunk: &mut bool,
    counts: &mut (u32, u32, u32),
    ctx: (LangId, FeatureSet),
    bufs: &mut HunkLines<'_>,
    scratch: &mut HunkScratch,
) {
    if *in_hunk {
        phys.flush_hunk(*counts, ctx, bufs, scratch);
        bufs.clear();
        (*in_hunk, counts.1, counts.2) = (false, 0, 0);
    }
}

fn finalize_s4_out(exact: S4ExactAccum, phys: &HunkPhysics, trunc: u8) -> S4Out {
    let (s15_exact28, head12) = exact.finalize_q10();
    let (mid16, struct_hi36) = phys.finalize_tail_q10();
    let mut struct_lo28 = [0i16; 28];
    struct_lo28[0..12].copy_from_slice(&head12);
    struct_lo28[12..28].copy_from_slice(&mid16);
    S4Out {
        s15_exact28,
        struct_lo28,
        struct_hi36,
        truncated_flags: trunc,
    }
}

/// Runs the unified deterministic Stage-4 pass (`s15[:,1,:]` + `struct_s4[0..28,40..76]`).
pub(crate) fn extract_s4_with_featureset(diff: &str, fs: FeatureSet) -> S4Out {
    let (mut exact, mut phys, mut bufs) = (
        S4ExactAccum::default(),
        HunkPhysics::new(),
        HunkLines::default(),
    );
    let mut scratch = HunkScratch {
        atoms: Vec::with_capacity(48),
        ..HunkScratch::default()
    };
    let (mut in_file, mut in_hunk, mut cur_role, mut cur_lang) =
        (false, false, FileRole::OtherCode, LangId::Other);
    let (mut counts, mut seen_lines, mut trunc) = ((0u32, 0u32, 0u32), 0u32, 0u8);

    let (sb, mut pos) = (diff.as_bytes(), 0usize);
    while pos < sb.len() {
        let (end, next) = match sb[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => (pos + rel, pos + rel + 1),
            None => (sb.len(), sb.len()),
        };
        let line = &diff[pos..end];
        pos = next;
        if line.starts_with("diff --git ") {
            close_active_hunk(
                &mut phys,
                &mut in_hunk,
                &mut counts,
                (cur_lang, fs),
                &mut bufs,
                &mut scratch,
            );
            if in_file {
                phys.flush_file();
                exact.flush_file(&mut trunc);
            }
            in_file = true;
            let (info, _) = classify_file(&parse_git_b_path(line), fs);
            (cur_role, cur_lang) = (info.role, info.lang);
            continue;
        }
        if !in_file || is_s4_skip_header(line) {
            continue;
        }
        if line.starts_with("@@") {
            close_active_hunk(
                &mut phys,
                &mut in_hunk,
                &mut counts,
                (cur_lang, fs),
                &mut bufs,
                &mut scratch,
            );
            (in_hunk, counts.0) = (true, parse_hunk_start_c(line));
            continue;
        }
        if !in_hunk || line.is_empty() {
            continue;
        }
        seen_lines += 1;
        if seen_lines > MAX_S4_DIFF_LINES {
            break;
        }
        let raw_body = &line[1..];
        let body = if raw_body.len() > MAX_S4_LINE_BYTES {
            trunc |= TRUNC_LINE_BYTES;
            truncate_utf8(raw_body, MAX_S4_LINE_BYTES)
        } else {
            raw_body
        };
        if let Some(is_add) = push_hunk_body(
            line.as_bytes()[0],
            body,
            &mut bufs,
            &mut counts.1,
            &mut counts.2,
        ) {
            let trimmed = trim_s4(body);
            exact.record_changed_line(
                (cur_role, cur_lang, fs),
                is_add,
                body,
                trimmed,
                is_ignorable_line(trimmed, cur_lang, fs),
                &mut trunc,
            );
        }
    }
    close_active_hunk(
        &mut phys,
        &mut in_hunk,
        &mut counts,
        (cur_lang, fs),
        &mut bufs,
        &mut scratch,
    );
    if in_file {
        phys.flush_file();
        exact.flush_file(&mut trunc);
    }
    finalize_s4_out(exact, &phys, trunc)
}
