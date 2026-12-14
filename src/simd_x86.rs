#![allow(unsafe_code)]

//! Runtime-dispatched x86-64 SIMD kernels (`AVX2` + `POPCNT`) with bit-exact scalar fallbacks.
//!
//! Strictly 3 `unsafe` blocks across the crate, each guarded by `is_x86_feature_detected!`.
//! Set `VALENCE_FORCE_SCALAR=1` to force scalar at runtime, or `--no-default-features`
//! to strip all AVX2/POPCNT codegen at compile time.

use crate::model::ActMode;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct Isa {
    avx2: bool,
    popcnt: bool,
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
static ISA: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[inline]
fn detect_isa() -> Isa {
    *ISA.get_or_init(|| {
        if std::env::var_os("VALENCE_FORCE_SCALAR")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            return Isa {
                avx2: false,
                popcnt: false,
            };
        }
        Isa {
            avx2: is_x86_feature_detected!("avx2"),
            popcnt: is_x86_feature_detected!("popcnt"),
        }
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_mlp_layer(
    cur: &[i16],
    w_i8: &[i8],
    b_i32: &[i32],
    act: ActMode,
    mul: i32,
    sh: u8,
    out: &mut [i16],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if detect_isa().avx2 {
        // SAFETY: guarded by runtime `is_x86_feature_detected!("avx2")`.
        unsafe { eval_mlp_layer_avx2(cur, w_i8, b_i32, act, mul, sh, out) };
        return;
    }
    eval_mlp_layer_impl(cur, w_i8, b_i32, act, mul, sh, out);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_mlp_layer_impl(
    cur: &[i16],
    w_i8: &[i8],
    b_i32: &[i32],
    act: ActMode,
    mul: i32,
    sh: u8,
    out: &mut [i16],
) {
    let (in_d, shift) = (cur.len(), sh.min(62));
    let half = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
    let (cur_c, cur_r) = cur.as_chunks::<16>();
    for (j, slot) in out.iter_mut().enumerate() {
        let Some(row) = w_i8.get(j * in_d..j * in_d + in_d) else {
            break;
        };
        let (row_c, row_r) = row.as_chunks::<16>();
        let mut s = [0i32; 8];
        for (ac, wc) in cur_c.iter().zip(row_c.iter()) {
            for k in 0..8 {
                let p0 = i32::from(ac[k * 2]) * i32::from(wc[k * 2]);
                let p1 = i32::from(ac[k * 2 + 1]) * i32::from(wc[k * 2 + 1]);
                s[k] = s[k].wrapping_add(p0.wrapping_add(p1));
            }
        }
        let mut acc = b_i32.get(j).copied().unwrap_or(0);
        for v in s {
            acc = acc.wrapping_add(v);
        }
        for (&a, &w) in cur_r.iter().zip(row_r.iter()) {
            acc = acc.wrapping_add(i32::from(a) * i32::from(w));
        }
        let sc = i64::from(acc.max(0))
            .saturating_mul(i64::from(mul))
            .saturating_add(half)
            >> shift;
        let mut q = sc.clamp(0, 255) as i16;
        if act == ActMode::Relu2 {
            q = ((i32::from(q) * i32::from(q)) >> 8).clamp(0, 255) as i16;
        }
        *slot = q;
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn eval_mlp_layer_avx2(
    cur: &[i16],
    w_i8: &[i8],
    b_i32: &[i32],
    act: ActMode,
    mul: i32,
    sh: u8,
    out: &mut [i16],
) {
    eval_mlp_layer_impl(cur, w_i8, b_i32, act, mul, sh, out);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_odt_depth6_slice(
    x: &[i16],
    bfc: &[u16],
    bth: &[i16],
    fc: &[u16],
    th: &[i16],
    lv: &[i8],
    s: usize,
    e: usize,
) -> i32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if detect_isa().avx2 {
        // SAFETY: guarded by runtime `is_x86_feature_detected!("avx2")`.
        return unsafe { eval_odt_depth6_avx2(x, bfc, bth, fc, th, lv, s, e) };
    }
    eval_odt_depth6_impl(x, bfc, bth, fc, th, lv, s, e)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_odt_depth6_impl(
    x: &[i16],
    bfc: &[u16],
    bth: &[i16],
    fc: &[u16],
    th: &[i16],
    lv: &[i8],
    s: usize,
    e: usize,
) -> i32 {
    let (mut raw, mut t) = (0i32, s);
    if t.is_multiple_of(8) && !bfc.is_empty() {
        while t + 8 <= e {
            let (bf, bt) = (
                &bfc[(t >> 3) * 48..(t >> 3) * 48 + 48],
                &bth[(t >> 3) * 48..(t >> 3) * 48 + 48],
            );
            let mut idx = [0u16; 8];
            for d in 0..6 {
                let (f, h) = (&bf[d * 8..d * 8 + 8], &bt[d * 8..d * 8 + 8]);
                let v = [
                    x[usize::from(f[0])],
                    x[usize::from(f[1])],
                    x[usize::from(f[2])],
                    x[usize::from(f[3])],
                    x[usize::from(f[4])],
                    x[usize::from(f[5])],
                    x[usize::from(f[6])],
                    x[usize::from(f[7])],
                ];
                for k in 0..8 {
                    idx[k] = (idx[k] << 1) | u16::from(v[k] > h[k]);
                }
            }
            let l = &lv[t * 64..(t + 8) * 64];
            let blk = i32::from(l[usize::from(idx[0])])
                + i32::from(l[64 + usize::from(idx[1])])
                + i32::from(l[128 + usize::from(idx[2])])
                + i32::from(l[192 + usize::from(idx[3])])
                + i32::from(l[256 + usize::from(idx[4])])
                + i32::from(l[320 + usize::from(idx[5])])
                + i32::from(l[384 + usize::from(idx[6])])
                + i32::from(l[448 + usize::from(idx[7])]);
            raw = raw.saturating_add(blk);
            t += 8;
        }
    }
    while t < e {
        let (base, mut li) = (t * 6, 0usize);
        for d in 0..6 {
            li = (li << 1) | usize::from(x[usize::from(fc[base + d])] > th[base + d]);
        }
        raw = raw.saturating_add(i32::from(lv[t * 64 + li]));
        t += 1;
    }
    raw
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn eval_odt_depth6_avx2(
    x: &[i16],
    bfc: &[u16],
    bth: &[i16],
    fc: &[u16],
    th: &[i16],
    lv: &[i8],
    s: usize,
    e: usize,
) -> i32 {
    eval_odt_depth6_impl(x, bfc, bth, fc, th, lv, s, e)
}

#[inline]
pub(crate) fn bitset_popcnt_op(a: &[u64], b: &[u64], c: Option<&[u64]>) -> u64 {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if detect_isa().popcnt {
        // SAFETY: guarded by runtime `is_x86_feature_detected!("popcnt")`.
        return unsafe { bitset_popcnt_hw(a, b, c) };
    }
    bitset_popcnt_impl(a, b, c)
}

#[inline(always)]
fn bitset_popcnt_impl(a: &[u64], b: &[u64], c: Option<&[u64]>) -> u64 {
    let mut sum = 0u64;
    match c {
        Some(cv) => {
            for i in 0..a.len().min(cv.len()) {
                sum += u64::from((a[i] & !b.get(i).copied().unwrap_or(0) & cv[i]).count_ones());
            }
        }
        None => {
            for (i, &aw) in a.iter().enumerate() {
                sum += u64::from((aw & !b.get(i).copied().unwrap_or(0)).count_ones());
            }
        }
    }
    sum
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "popcnt")]
fn bitset_popcnt_hw(a: &[u64], b: &[u64], c: Option<&[u64]>) -> u64 {
    bitset_popcnt_impl(a, b, c)
}
