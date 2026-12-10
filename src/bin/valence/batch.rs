//! Batch diff-stream and pre-extracted i16 matrix scoring subcommands for `valence`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use valence::math::fnv64_mix;
use valence::{
    VALENCE_FULL_DIM, ValenceScore, extract_full184_diff, score_features_q10, score_prestd,
};

use crate::io::{
    MAX_BATCH_ROWS, atomic_write_bytes, load_diff_stream, load_i16_matrix, load_model,
    pack_score_record,
};

struct DiffStreamArgs {
    allow_trunc: bool,
    out_path: Option<PathBuf>,
    out_x_path: Option<PathBuf>,
    bench_iters: usize,
}

fn parse_diff_stream_args(args: &[String]) -> Result<DiffStreamArgs, String> {
    let mut cfg = DiffStreamArgs {
        allow_trunc: false,
        out_path: None,
        out_x_path: None,
        bench_iters: 1,
    };
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--allow-truncated" => {
                cfg.allow_trunc = true;
                i += 1;
            }
            "--out" => {
                cfg.out_path = Some(PathBuf::from(args.get(i + 1).ok_or("missing --out value")?));
                i += 2;
            }
            "--out-x" => {
                cfg.out_x_path = Some(PathBuf::from(
                    args.get(i + 1).ok_or("missing --out-x value")?,
                ));
                i += 2;
            }
            "--bench-iters" => {
                let v = args.get(i + 1).ok_or("missing --bench-iters value")?;
                cfg.bench_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{v}`"))?
                    .max(1);
                i += 2;
            }
            f => return Err(format!("unknown flag `{f}`")),
        }
    }
    Ok(cfg)
}

pub fn run_score_diffs(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("score-diffs requires <model.valence1> <diffs.stream>".to_string());
    }
    let (model, _) = load_model(Path::new(&args[0]))?;
    if usize::from(model.n_features()) != VALENCE_FULL_DIM {
        return Err(format!(
            "score-diffs requires a {VALENCE_FULL_DIM}-feature model"
        ));
    }
    let diffs = load_diff_stream(Path::new(&args[1]))?;
    let cfg = parse_diff_stream_args(args)?;
    let n = diffs.len();
    let mut feats = vec![[0i16; VALENCE_FULL_DIM]; n];
    let mut scores = vec![ValenceScore::default(); n];
    let mut n_trunc = 0usize;
    let t_ext0 = Instant::now();
    for it in 0..cfg.bench_iters {
        n_trunc = 0;
        for (r, diff) in diffs.iter().enumerate() {
            let ext = extract_full184_diff(diff);
            if ext.is_truncated() {
                n_trunc += 1;
                if !cfg.allow_trunc && it == 0 {
                    return Err(format!(
                        "record {r} truncated (0x{:02x}); pass --allow-truncated",
                        ext.truncated_flags
                    ));
                }
            }
            feats[r] = ext.features_q10;
        }
    }
    let ext_us = t_ext0.elapsed().as_micros().max(1);
    let t_inf0 = Instant::now();
    for _ in 0..cfg.bench_iters {
        for r in 0..n {
            scores[r] = score_features_q10(&model, &feats[r], &[])
                .map_err(|e| format!("record {r} score failed: {e}"))?;
        }
    }
    let inf_us = t_inf0.elapsed().as_micros().max(1);
    let tot_us = ext_us + inf_us;
    let total_c = (n as u128) * (cfg.bench_iters as u128);
    let mut out_bytes = Vec::with_capacity(n * 24);
    let mut n_buggy = 0usize;
    for &sc in &scores {
        pack_score_record(sc, &mut out_bytes);
        n_buggy += usize::from(sc.buggy_decision);
    }
    let checksum = fnv64_mix(&out_bytes);
    if let Some(p) = &cfg.out_path {
        atomic_write_bytes(p, &out_bytes)?;
    }
    if let Some(px) = &cfg.out_x_path {
        let mut xb = Vec::with_capacity(n * VALENCE_FULL_DIM * 2);
        for row in &feats {
            for &v in row {
                xb.extend_from_slice(&v.to_le_bytes());
            }
        }
        atomic_write_bytes(px, &xb)?;
    }
    println!(
        "e2e rows={n} iters={} extract_us={ext_us} infer_us={inf_us} total_us={tot_us} ext_ns={} inf_ns={} total_ns={} commits_per_sec={} truncated={n_trunc} buggy={n_buggy} fnv64=0x{checksum:016x}",
        cfg.bench_iters,
        (ext_us * 1_000) / total_c,
        (inf_us * 1_000) / total_c,
        (tot_us * 1_000) / total_c,
        (total_c * 1_000_000) / tot_us,
    );
    Ok(())
}

struct BatchArgs {
    model_path: PathBuf,
    x_q10_path: PathBuf,
    n_rows: usize,
    x_std_path: Option<PathBuf>,
    out_path: Option<PathBuf>,
    bench_iters: usize,
}

fn parse_batch_args(args: &[String]) -> Result<BatchArgs, String> {
    if args.len() < 3 {
        return Err("score-batch-i16 requires <model.valence1> <x_q10.i16> <n_rows>".to_string());
    }
    let (model_path, x_q10_path) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let n_rows = args[2]
        .parse::<usize>()
        .map_err(|_| format!("invalid n_rows `{}`", args[2]))?;
    if n_rows == 0 || n_rows > MAX_BATCH_ROWS {
        return Err(format!(
            "n_rows {n_rows} exceeds allowed row range (1..={MAX_BATCH_ROWS})"
        ));
    }
    let (mut x_std_path, mut out_path, mut bench_iters, mut i) = (None, None, 1usize, 3usize);
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}`"))?;
        match flag {
            "--x-std" => x_std_path = Some(PathBuf::from(val)),
            "--out" => out_path = Some(PathBuf::from(val)),
            "--bench-iters" => {
                bench_iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{val}`"))?;
                if bench_iters == 0 {
                    return Err("--bench-iters must be >= 1".to_string());
                }
            }
            _ => return Err(format!("unknown flag `{flag}`")),
        }
        i += 2;
    }
    Ok(BatchArgs {
        model_path,
        x_q10_path,
        n_rows,
        x_std_path,
        out_path,
        bench_iters,
    })
}

pub fn run_score_batch(args: &[String]) -> Result<(), String> {
    let cfg = parse_batch_args(args)?;
    let (model, _) = load_model(&cfg.model_path)?;
    if model.vocab().is_some() {
        return Err(
            "score-batch-i16 does not accept vocabulary models (feature matrix carries no vocab tokens)"
                .to_string(),
        );
    }
    let d = usize::from(model.n_features());
    let total_elems = cfg
        .n_rows
        .checked_mul(d)
        .ok_or_else(|| "n_rows * n_features overflow".to_string())?;
    let x_q10 = load_i16_matrix(&cfg.x_q10_path, total_elems)?;
    let x_std = match &cfg.x_std_path {
        Some(p) => Some(load_i16_matrix(p, total_elems)?),
        None => None,
    };
    let mut scores = vec![ValenceScore::default(); cfg.n_rows];

    let t0 = Instant::now();
    for _ in 0..cfg.bench_iters {
        for (r, slot) in scores.iter_mut().enumerate().take(cfg.n_rows) {
            let off = r * d;
            let row_q10 = &x_q10[off..off + d];
            *slot = match &x_std {
                Some(xs) => score_prestd(&model, row_q10, &xs[off..off + d], &[]),
                None => score_features_q10(&model, row_q10, &[]),
            }
            .map_err(|e| format!("row {r} scoring failed: {e}"))?;
        }
    }
    let elapsed_us = t0.elapsed().as_micros().max(1);
    let total_scored = (cfg.n_rows as u128) * (cfg.bench_iters as u128);
    let commits_per_sec = (total_scored * 1_000_000) / elapsed_us;
    let ns_per_commit = (elapsed_us * 1_000) / total_scored.max(1);

    let out_cap = cfg
        .n_rows
        .checked_mul(24)
        .ok_or_else(|| "output byte count overflow".to_string())?;
    let mut out_bytes = Vec::with_capacity(out_cap);
    let mut n_buggy: usize = 0;
    for &sc in &scores {
        pack_score_record(sc, &mut out_bytes);
        n_buggy += usize::from(sc.buggy_decision);
    }
    let checksum = fnv64_mix(&out_bytes);
    if let Some(out_p) = &cfg.out_path {
        atomic_write_bytes(out_p, &out_bytes)?;
    }
    println!(
        "batch rows={} iters={} elapsed_us={} ns_per_commit={} commits_per_sec={} buggy={} fnv64=0x{:016x}",
        cfg.n_rows, cfg.bench_iters, elapsed_us, ns_per_commit, commits_per_sec, n_buggy, checksum
    );
    for (idx, sc) in scores.iter().take(5).enumerate() {
        println!(
            "row[{idx}] mlp_raw={} mlp_q16={} odt_raw={} odt_q16={} total_q16={} prob_u16={} buggy={}",
            sc.mlp_raw_i32,
            sc.mlp_q16,
            sc.odt_raw_i32,
            sc.odt_q16,
            sc.total_q16,
            sc.prob_u16,
            sc.buggy_decision
        );
    }
    Ok(())
}
