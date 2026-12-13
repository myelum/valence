//! Batch diff-stream and pre-extracted i16 matrix scoring subcommands for `valence`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use valence::math::{FNV_OFFSET_BASIS, fnv64_finish, fnv64_mix, fnv64_step};
use valence::{
    CalibMode, FeatureSet, VALENCE_FULL_DIM, ValenceScore, extract_full184_diff_with_featureset,
    score_features_q10_with_calib, score_prestd_with_calib,
};

use crate::io::{
    MAX_BATCH_ROWS, MAX_DIFF_BYTES, atomic_write_bytes, load_diff_stream, load_i16_matrix,
    load_model, pack_score_record,
};

struct DiffStreamArgs {
    calib_mode: CalibMode,
    allow_trunc: bool,
    out_path: Option<PathBuf>,
    out_x_path: Option<PathBuf>,
    bench_iters: usize,
}

fn parse_calib_mode(raw: &str) -> Result<CalibMode, String> {
    CalibMode::parse_cli(raw)
        .ok_or_else(|| format!("invalid --calib `{raw}` (expected `step` or `interp`)"))
}

fn parse_diff_stream_args(args: &[String]) -> Result<DiffStreamArgs, String> {
    let mut cfg = DiffStreamArgs {
        calib_mode: CalibMode::Step,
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
            "--calib" => {
                cfg.calib_mode = parse_calib_mode(args.get(i + 1).ok_or("missing --calib value")?)?;
                i += 2;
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
    let fs = model.feature_set();
    let t_ext0 = Instant::now();
    for it in 0..cfg.bench_iters {
        n_trunc = 0;
        for (r, diff) in diffs.iter().enumerate() {
            let ext = extract_full184_diff_with_featureset(diff, fs);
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
            scores[r] = score_features_q10_with_calib(&model, &feats[r], &[], cfg.calib_mode)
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
    calib_mode: CalibMode,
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
    let (mut calib_mode, mut x_std_path, mut out_path, mut bench_iters, mut i) =
        (CalibMode::Step, None, None, 1usize, 3usize);
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for `{flag}`"))?;
        match flag {
            "--calib" => calib_mode = parse_calib_mode(val)?,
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
        calib_mode,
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
                Some(xs) => {
                    score_prestd_with_calib(&model, row_q10, &xs[off..off + d], &[], cfg.calib_mode)
                }
                None => score_features_q10_with_calib(&model, row_q10, &[], cfg.calib_mode),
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

struct FeaturesArgs {
    input_path: Option<PathBuf>,
    featureset: FeatureSet,
    q10: bool,
    out_path: Option<PathBuf>,
    out_trunc_path: Option<PathBuf>,
}

fn parse_features_args(args: &[String]) -> Result<FeaturesArgs, String> {
    let mut cfg = FeaturesArgs {
        input_path: None,
        featureset: FeatureSet::V10,
        q10: false,
        out_path: None,
        out_trunc_path: None,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--q10" => {
                cfg.q10 = true;
                i += 1;
            }
            "--featureset" => {
                let raw = args.get(i + 1).ok_or("missing --featureset value")?;
                cfg.featureset = FeatureSet::parse_cli(raw).ok_or_else(|| {
                    format!("invalid --featureset `{raw}` (expected `v10` or `v11`)")
                })?;
                i += 2;
            }
            "--out" => {
                let raw = args.get(i + 1).ok_or("missing --out value")?;
                if raw != "-" {
                    cfg.out_path = Some(PathBuf::from(raw));
                }
                i += 2;
            }
            "--out-trunc" => {
                let raw = args.get(i + 1).ok_or("missing --out-trunc value")?;
                cfg.out_trunc_path = Some(PathBuf::from(raw));
                i += 2;
            }
            "-" => {
                if cfg.input_path.is_some() {
                    return Err("duplicate input stream argument".to_string());
                }
                i += 1;
            }
            a if !a.starts_with('-') => {
                if cfg.input_path.is_some() {
                    return Err(format!("unexpected features argument `{a}`"));
                }
                cfg.input_path = Some(PathBuf::from(a));
                i += 1;
            }
            f => return Err(format!("unknown features flag `{f}`")),
        }
    }
    Ok(cfg)
}

fn stream_next_diff(reader: &mut impl Read, buf: &mut Vec<u8>) -> Result<Option<()>, String> {
    let mut hdr = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        let n = reader
            .read(&mut hdr[got..])
            .map_err(|e| format!("stream read failed: {e}"))?;
        if n == 0 {
            if got == 0 {
                return Ok(None);
            }
            return Err("truncated 4-byte diff frame header".to_string());
        }
        got += n;
    }
    let len = u32::from_le_bytes(hdr) as usize;
    if (len as u64) > MAX_DIFF_BYTES {
        return Err(format!(
            "diff frame length {len} exceeds limit ({MAX_DIFF_BYTES} bytes)"
        ));
    }
    buf.clear();
    buf.resize(len, 0);
    reader
        .read_exact(buf)
        .map_err(|e| format!("truncated diff frame payload ({len} bytes): {e}"))?;
    Ok(Some(()))
}

/// Streaming `O(1)`-RAM feature extractor dumping `[i16; 184]` `Q10` vectors for training/eval.
pub fn run_features(args: &[String]) -> Result<(), String> {
    let cfg = parse_features_args(args)?;
    let _ = cfg.q10;
    let stdin = io::stdin();
    let mut reader: Box<dyn Read> = match &cfg.input_path {
        Some(p) => Box::new(BufReader::with_capacity(
            256 * 1024,
            File::open(p).map_err(|e| format!("failed to open `{}`: {e}", p.display()))?,
        )),
        None => Box::new(BufReader::with_capacity(256 * 1024, stdin.lock())),
    };

    let t0 = Instant::now();
    let mut raw_buf = Vec::with_capacity(16 * 1024);
    let mut row_bytes = [0u8; VALENCE_FULL_DIM * 2];
    let mut trunc_vec = Vec::new();
    let mut out_mem = Vec::new();
    let stdout = io::stdout();
    let mut stdout_writer = cfg
        .out_path
        .is_none()
        .then(|| BufWriter::with_capacity(256 * 1024, stdout.lock()));

    let mut n_rows = 0usize;
    let mut n_trunc = 0usize;
    let mut fnv_state = FNV_OFFSET_BASIS;

    while stream_next_diff(&mut reader, &mut raw_buf)?.is_some() {
        if n_rows >= MAX_BATCH_ROWS {
            return Err(format!("stream exceeds MAX_BATCH_ROWS ({MAX_BATCH_ROWS})"));
        }
        let text = match std::str::from_utf8(&raw_buf) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(&raw_buf),
        };
        let ext = extract_full184_diff_with_featureset(text.as_ref(), cfg.featureset);
        if ext.is_truncated() {
            n_trunc += 1;
        }
        if cfg.out_trunc_path.is_some() {
            trunc_vec.push(ext.truncated_flags);
        }
        for (i, &v) in ext.features_q10.iter().enumerate() {
            let [lo, hi] = v.to_le_bytes();
            row_bytes[i * 2] = lo;
            row_bytes[i * 2 + 1] = hi;
        }
        fnv_state = fnv64_step(fnv_state, &row_bytes);
        if let Some(w) = stdout_writer.as_mut() {
            w.write_all(&row_bytes)
                .map_err(|e| format!("stdout write failed: {e}"))?;
        } else {
            out_mem.extend_from_slice(&row_bytes);
        }
        n_rows += 1;
    }

    if let Some(mut w) = stdout_writer {
        w.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    } else if let Some(out_p) = &cfg.out_path {
        atomic_write_bytes(out_p, &out_mem)?;
    }
    if let Some(tp) = &cfg.out_trunc_path {
        atomic_write_bytes(tp, &trunc_vec)?;
    }

    let elapsed_us = t0.elapsed().as_micros().max(1);
    let cps = ((n_rows as u128) * 1_000_000) / elapsed_us;
    let checksum = fnv64_finish(fnv_state);
    let summary = format!(
        "features rows={n_rows} featureset={} dim={VALENCE_FULL_DIM} q10=true truncated={n_trunc} elapsed_us={elapsed_us} commits_per_sec={cps} fnv64=0x{checksum:016x}",
        cfg.featureset.as_str()
    );
    if cfg.out_path.is_some() {
        println!("{summary}");
    } else {
        eprintln!("{summary}");
    }
    Ok(())
}
