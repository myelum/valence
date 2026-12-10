//! Pillar A orphaned def-use & call-arity bond accumulator for VALENCE v1.0 (pure integer).

use std::collections::{BTreeMap, BTreeSet};

use crate::atoms::AtomPolarity;
use crate::math::fnv64_mix;
use crate::scan::JAVA_KEYWORDS;
use crate::stats::{
    MAX_DISTINCT_KEYS, TRUNC_DISTINCT_KEYS, VALENCE_BONDS_DIM, cap_bump, cap_insert, clamp_i16,
    count_if, ratio_q10, slog1p_i64_q10, slog1p_u64_q10,
};

/// Accumulated Pillar A identifier and call-arity sets ready for Q10 finalization.
#[derive(Default)]
pub(crate) struct BondAccum {
    pub s_add: BTreeSet<u64>,
    pub s_del: BTreeSet<u64>,
    pub s_ctx: BTreeSet<u64>,
    pub def_add: BTreeSet<u64>,
    pub def_del: BTreeSet<u64>,
    pub ident_add_freq: BTreeMap<u64, u32>,
    pub ident_file_add_cnt: BTreeMap<u64, u32>,
    pub ident_file_del_cnt: BTreeMap<u64, u32>,
    pub sig_mut_names: BTreeSet<u64>,
    pub xfile_call_mut_names: BTreeSet<u64>,
    pub file_sig_owner: BTreeMap<u64, i32>,
    pub per_file_add: Vec<BTreeSet<u64>>,
    pub per_file_del: Vec<BTreeSet<u64>>,
    pub per_file_ctx: Vec<BTreeSet<u64>>,
    pub arity_break_sum: u64,
    pub arity_break_cnt: u64,
    pub arity_max_jump: u32,
    pub ret_throw_delta: i64,
}

/// Context passed to [`BondAccum::record_prod_ident`].
pub(crate) struct ProdIdentCtx<'a> {
    pub tok: &'a str,
    pub bytes: &'a [u8],
    pub paren_commas: &'a [u32],
    pub after_sp: usize,
    pub tok_idx: usize,
    pub pol: AtomPolarity,
    pub line_is_sig: bool,
    pub cur_file_idx: i32,
}

/// Computes top-level comma counts for every `(` byte index in a single `O(len)` pass.
pub(crate) fn precompute_paren_commas(bytes: &[u8]) -> Vec<u32> {
    let mut out = vec![0u32; bytes.len()];
    let mut stack: Vec<(usize, u32)> = Vec::new();
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => stack.push((idx, 0)),
            b',' => {
                if let Some(top) = stack.last_mut() {
                    top.1 = top.1.saturating_add(1);
                }
            }
            b')' => {
                if let Some((open_idx, commas)) = stack.pop() {
                    out[open_idx] = commas;
                }
            }
            _ => {}
        }
    }
    for (open_idx, commas) in stack {
        out[open_idx] = commas;
    }
    out
}

impl BondAccum {
    pub(crate) fn record_prod_ident(
        &mut self,
        ctx: &ProdIdentCtx<'_>,
        f_sets: (&mut BTreeSet<u64>, &mut BTreeSet<u64>, &mut BTreeSet<u64>),
        hunk_calls: (&mut BTreeMap<u64, u32>, &mut BTreeMap<u64, u32>),
        trunc: &mut u8,
    ) {
        if ctx.tok.len() < 3 || JAVA_KEYWORDS.binary_search(&ctx.tok).is_ok() {
            return;
        }
        let next_lparen = ctx.bytes.get(ctx.after_sp) == Some(&b'(');
        let next_eq = ctx.bytes.get(ctx.after_sp) == Some(&b'=')
            && ctx.bytes.get(ctx.after_sp + 1) != Some(&b'=');
        let ih = fnv64_mix(ctx.tok.as_bytes());
        match ctx.pol {
            AtomPolarity::Added => {
                cap_insert(&mut self.s_add, ih, trunc);
                cap_insert(f_sets.0, ih, trunc);
                cap_bump(&mut self.ident_add_freq, ih, trunc);
                if next_eq && ctx.tok_idx <= 3 {
                    cap_insert(&mut self.def_add, ih, trunc);
                }
            }
            AtomPolarity::Deleted => {
                cap_insert(&mut self.s_del, ih, trunc);
                cap_insert(f_sets.1, ih, trunc);
                if next_eq && ctx.tok_idx <= 3 {
                    cap_insert(&mut self.def_del, ih, trunc);
                }
            }
            AtomPolarity::Context | AtomPolarity::Header => {
                cap_insert(&mut self.s_ctx, ih, trunc);
                cap_insert(f_sets.2, ih, trunc);
            }
        }
        if next_lparen && matches!(ctx.pol, AtomPolarity::Added | AtomPolarity::Deleted) {
            let arity = ctx
                .paren_commas
                .get(ctx.after_sp)
                .copied()
                .unwrap_or(0)
                .saturating_add(1);
            let map = if ctx.pol == AtomPolarity::Added {
                hunk_calls.0
            } else {
                hunk_calls.1
            };
            if let Some(e) = map.get_mut(&ih) {
                *e = (*e).max(arity);
            } else if map.len() < MAX_DISTINCT_KEYS {
                map.insert(ih, arity);
            } else {
                *trunc |= TRUNC_DISTINCT_KEYS;
            }
            if ctx.line_is_sig {
                cap_insert(&mut self.sig_mut_names, ih, trunc);
                if self.file_sig_owner.len() < MAX_DISTINCT_KEYS
                    || self.file_sig_owner.contains_key(&ih)
                {
                    self.file_sig_owner.insert(ih, ctx.cur_file_idx);
                } else {
                    *trunc |= TRUNC_DISTINCT_KEYS;
                }
            } else if self
                .file_sig_owner
                .get(&ih)
                .is_some_and(|&o| o != ctx.cur_file_idx)
            {
                cap_insert(&mut self.xfile_call_mut_names, ih, trunc);
            }
        }
    }

    pub(crate) fn flush_hunk(
        &mut self,
        hunk_call_add: &mut BTreeMap<u64, u32>,
        hunk_call_del: &mut BTreeMap<u64, u32>,
    ) {
        for (&ih, &del_arity) in hunk_call_del.iter() {
            if let Some(&add_arity) = hunk_call_add.get(&ih) {
                let d = add_arity.abs_diff(del_arity);
                if d > 0 {
                    self.arity_break_sum = self.arity_break_sum.saturating_add(u64::from(d));
                    self.arity_break_cnt = self.arity_break_cnt.saturating_add(1);
                    self.arity_max_jump = self.arity_max_jump.max(d);
                }
            }
        }
        hunk_call_add.clear();
        hunk_call_del.clear();
    }

    pub(crate) fn push_prod_file(
        &mut self,
        f_add: BTreeSet<u64>,
        f_del: BTreeSet<u64>,
        f_ctx: BTreeSet<u64>,
        trunc: &mut u8,
    ) {
        for &h in &f_add {
            cap_bump(&mut self.ident_file_add_cnt, h, trunc);
        }
        for &h in &f_del {
            cap_bump(&mut self.ident_file_del_cnt, h, trunc);
        }
        self.per_file_add.push(f_add);
        self.per_file_del.push(f_del);
        self.per_file_ctx.push(f_ctx);
    }

    fn count_orphan_xfile(&self) -> u64 {
        let mut total = 0u64;
        let nf = self.per_file_add.len();
        for a in 0..nf {
            for h in &self.per_file_del[a] {
                if self.per_file_add[a].contains(h) {
                    continue;
                }
                let hit = (0..nf).any(|b| {
                    b != a && (self.per_file_add[b].contains(h) || self.per_file_ctx[b].contains(h))
                });
                if hit {
                    total += 1;
                }
            }
        }
        total
    }

    pub(crate) fn finalize_q10(&self) -> [i16; VALENCE_BONDS_DIM] {
        let orphan_del_ctx = count_if(self.s_del.iter(), |h| {
            !self.s_add.contains(h) && self.s_ctx.contains(h)
        });
        let orphan_lhs_del = count_if(self.def_del.iter(), |h| {
            !self.def_add.contains(h) && self.s_ctx.contains(h)
        });
        let unused_add_def = count_if(self.def_add.iter(), |h| {
            !self.s_del.contains(h)
                && self.ident_add_freq.get(h).copied().unwrap_or(0) <= 1
                && !self.s_ctx.contains(h)
        });
        let orphan_xfile = self.count_orphan_xfile();
        let xfile_add2 = count_if(self.ident_file_add_cnt.values(), |&&c| c >= 2);
        let xfile_del2 = count_if(self.ident_file_del_cnt.values(), |&&c| c >= 2);
        let add_only = count_if(self.s_add.iter(), |h| !self.s_del.contains(h));
        let del_only = count_if(self.s_del.iter(), |h| !self.s_add.contains(h));
        let sym_diff = add_only + del_only;
        let uni_cnt = (self.s_add.len() as u64) + del_only;
        let sig_unmatched = count_if(self.sig_mut_names.iter(), |h| {
            !self.xfile_call_mut_names.contains(h)
        });
        let s_del_den = (self.s_del.len() as u64) + 1;
        [
            slog1p_u64_q10(orphan_del_ctx),
            ratio_q10(orphan_del_ctx, s_del_den),
            slog1p_u64_q10(orphan_xfile),
            ratio_q10(orphan_xfile, s_del_den),
            slog1p_u64_q10(orphan_lhs_del),
            slog1p_u64_q10(unused_add_def),
            ratio_q10(unused_add_def, (self.def_add.len() as u64) + 1),
            slog1p_u64_q10(self.arity_break_sum),
            slog1p_u64_q10(self.arity_break_cnt),
            clamp_i16(i64::from(self.arity_max_jump) << 10),
            slog1p_u64_q10(sig_unmatched),
            slog1p_u64_q10(xfile_add2),
            slog1p_u64_q10(xfile_del2),
            slog1p_u64_q10(sym_diff),
            ratio_q10(sym_diff, uni_cnt + 1),
            slog1p_i64_q10(self.ret_throw_delta),
        ]
    }
}
