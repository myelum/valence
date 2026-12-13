#![forbid(unsafe_code)]

//! Pure-integer CLI for VALENCE v1.0 (`score`, `inspect`, `extract-diff`, `score-diff`,
//! `score-diffs`, `score-batch-i16`).
//!
//! Zero floating-point types or operations; bit-exact with `cuda/valence_sm89.cu`.

mod batch;
mod io;

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use valence::{
    CalibMode, DEFAULT_WARN_THRESHOLD_BPS, FeatureSet, RiskBand, VALENCE_FULL_DIM,
    VALENCE_NOVEL_DIM, ValenceProfile, ValenceScore, extract_full184_diff_with_featureset,
    extract_valence_diff_with_featureset, parse_threshold_bps, score_features_q10_with_calib,
    score_unified_diff_with_options,
};

use self::batch::{run_features, run_score_batch, run_score_diffs};
use self::io::{
    format_bps_decimal, format_extraction_json, format_full184_json, format_risk_report_json,
    load_model, print_model_summary, read_diff_bytes, read_diff_input,
};

const USAGE: &str = "\
usage:
  valence score [diff-file|-] [--model small|nano] [--calib step|interp] [--warn-threshold 0.65] [--json] [--fail-on-high]
  valence inspect <model.valence1>
  valence features [diffs.stream|-] [--featureset v10|v11] [--q10] [--out <x_q10.i16|->] [--out-trunc <trunc.u8>]
  valence extract-diff [diff-file|-] [--full184] [--featureset v10|v11]
  valence score-diff <model.valence1> [diff-file|-] [--calib step|interp] [--allow-truncated] [--bench-iters N]
  valence score-diffs <model.valence1> <diffs.stream> [--calib step|interp] [--allow-truncated] [--out <scores.bin>] [--out-x <x_q10.i16>] [--bench-iters N]
  valence score-batch-i16 <model.valence1> <x_q10.i16> <n_rows> [--calib step|interp] [--x-std <x_std_q8.i16>] [--out <scores.bin>] [--bench-iters N]
  valence --version | --help";

struct ScoreArgs<'a> {
    diff_arg: Option<&'a str>,
    profile: ValenceProfile,
    calib_mode: CalibMode,
    threshold_bps: u16,
    json: bool,
    fail_on_high: bool,
}

fn parse_calib_flag(raw: &str) -> Result<CalibMode, String> {
    CalibMode::parse_cli(raw)
        .ok_or_else(|| format!("invalid --calib `{raw}` (expected `step` or `interp`)"))
}

fn parse_score_args(args: &[String]) -> Result<ScoreArgs<'_>, String> {
    let mut cfg = ScoreArgs {
        diff_arg: None,
        profile: ValenceProfile::Small,
        calib_mode: CalibMode::Step,
        threshold_bps: DEFAULT_WARN_THRESHOLD_BPS,
        json: false,
        fail_on_high: false,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                cfg.json = true;
                i += 1;
            }
            "--fail-on-high" => {
                cfg.fail_on_high = true;
                i += 1;
            }
            "--model" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for `--model`".to_string())?;
                cfg.profile = ValenceProfile::parse_cli(raw).ok_or_else(|| {
                    format!(
                        "invalid --model `{raw}` (expected `small`, `nano`, `small-v11`, or `nano-v11`)"
                    )
                })?;
                i += 2;
            }
            "--calib" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for `--calib`".to_string())?;
                cfg.calib_mode = parse_calib_flag(raw)?;
                i += 2;
            }
            "--warn-threshold" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for `--warn-threshold`".to_string())?;
                cfg.threshold_bps = parse_threshold_bps(raw)?;
                i += 2;
            }
            a if a == "-" || !a.starts_with('-') => {
                if cfg.diff_arg.is_some() {
                    return Err(format!("unexpected score argument `{a}`"));
                }
                cfg.diff_arg = Some(a);
                i += 1;
            }
            a => return Err(format!("unknown score flag `{a}`")),
        }
    }
    Ok(cfg)
}

fn run_score(args: &[String]) -> Result<ExitCode, String> {
    let cfg = parse_score_args(args)?;
    let bytes = read_diff_bytes(cfg.diff_arg)?;
    let t0 = Instant::now();
    let report =
        score_unified_diff_with_options(&bytes, cfg.profile, cfg.threshold_bps, cfg.calib_mode)
            .map_err(|e| format!("scoring failed: {e}"))?;
    let elapsed_us = t0.elapsed().as_micros();
    if cfg.json {
        println!(
            "{}",
            format_risk_report_json(&report, cfg.threshold_bps, elapsed_us)
        );
    } else {
        println!(
            "valence band={} prob={} model={} calib={} files={} hunks={} logit_q16={} tail_sat={} trunc=0x{:02x} elapsed_us={}",
            report.band.as_str(),
            format_bps_decimal(report.prob_bps),
            report.profile.wire_name(),
            report.calib_mode.as_str(),
            report.files_seen,
            report.hunks_seen,
            report.logit_q16,
            report.tail_saturated,
            report.truncation_flags,
            elapsed_us,
        );
    }
    if cfg.fail_on_high && report.band == RiskBand::High {
        Ok(ExitCode::FAILURE)
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("inspect requires <model.valence1>".to_string());
    }
    let (m, n_bytes) = load_model(Path::new(&args[0]))?;
    print_model_summary(&m, n_bytes);
    Ok(())
}

fn run_extract_diff(args: &[String]) -> Result<(), String> {
    let (mut diff_arg, mut full184, mut fs, mut i) = (None, false, FeatureSet::V10, 0usize);
    while i < args.len() {
        match args[i].as_str() {
            "--full184" => {
                full184 = true;
                i += 1;
            }
            "--featureset" => {
                let raw = args.get(i + 1).ok_or("missing --featureset value")?;
                fs = FeatureSet::parse_cli(raw).ok_or_else(|| {
                    format!("invalid --featureset `{raw}` (expected `v10` or `v11`)")
                })?;
                i += 2;
            }
            a if a == "-" || !a.starts_with('-') => {
                if diff_arg.is_none() {
                    diff_arg = Some(a);
                    i += 1;
                } else {
                    return Err(format!("unexpected extract-diff argument `{a}`"));
                }
            }
            a => return Err(format!("unexpected extract-diff argument `{a}`")),
        }
    }
    let diff = read_diff_input(diff_arg)?;
    if full184 {
        let ext = extract_full184_diff_with_featureset(&diff, fs);
        println!("{}", format_full184_json(&ext));
    } else {
        let ext = extract_valence_diff_with_featureset(&diff, fs);
        println!("{}", format_extraction_json(&ext));
    }
    Ok(())
}

fn parse_score_diff_flags(
    args: &[String],
) -> Result<(Option<&str>, bool, usize, CalibMode), String> {
    let (mut diff_arg, mut allow_truncated, mut bench_iters, mut calib_mode, mut i) =
        (None, false, 1usize, CalibMode::Step, 1usize);
    while i < args.len() {
        match args[i].as_str() {
            "--allow-truncated" => {
                allow_truncated = true;
                i += 1;
            }
            "--calib" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for `--calib`".to_string())?;
                calib_mode = parse_calib_flag(raw)?;
                i += 2;
            }
            "--bench-iters" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for `--bench-iters`".to_string())?;
                bench_iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{val}`"))?;
                if bench_iters == 0 {
                    return Err("--bench-iters must be >= 1".to_string());
                }
                i += 2;
            }
            a if a == "-" || !a.starts_with('-') => {
                if diff_arg.is_none() {
                    diff_arg = Some(a);
                    i += 1;
                } else {
                    return Err(format!("unexpected score-diff argument `{a}`"));
                }
            }
            a => return Err(format!("unexpected score-diff argument `{a}`")),
        }
    }
    Ok((diff_arg, allow_truncated, bench_iters, calib_mode))
}

fn run_score_diff(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "score-diff requires <model.valence1> [diff-file|-] [--calib step|interp] [--allow-truncated] [--bench-iters N]"
                .to_string(),
        );
    }
    let (model, _) = load_model(Path::new(&args[0]))?;
    let (diff_arg, allow_truncated, bench_iters, calib_mode) = parse_score_diff_flags(args)?;
    let nf = usize::from(model.n_features());
    if nf != VALENCE_NOVEL_DIM && nf != VALENCE_FULL_DIM {
        return Err(format!(
            "model expects {nf} features; score-diff supports {VALENCE_NOVEL_DIM} or {VALENCE_FULL_DIM}"
        ));
    }
    let diff = read_diff_input(diff_arg)?;
    let (mut extract_us, mut score_us) = (0u128, 0u128);
    let mut last_sc = ValenceScore::default();
    let mut last_meta = (
        0u32, 0u32, 0usize, 0u32, 0u32, 0u32, 0usize, 0usize, false, 0u8,
    );
    let fs = model.feature_set();
    for _ in 0..bench_iters {
        let t0 = Instant::now();
        let (feats_buf, novel, trunc_flags, is_trunc) = if nf == VALENCE_FULL_DIM {
            let ext = extract_full184_diff_with_featureset(&diff, fs);
            let (tf, tr) = (ext.truncated_flags, ext.is_truncated());
            (ext.features_q10.to_vec(), ext.novel, tf, tr)
        } else {
            let ext = extract_valence_diff_with_featureset(&diff, fs);
            let (tf, tr) = (ext.truncated_flags, ext.is_truncated());
            (ext.novel_q10.to_vec(), ext, tf, tr)
        };
        extract_us += t0.elapsed().as_micros();
        if is_trunc && !allow_truncated {
            return Err(format!(
                "diff exceeded extraction limits (truncated_flags=0x{trunc_flags:02x}); refusing partial score (pass --allow-truncated to override)"
            ));
        }
        let t1 = Instant::now();
        last_sc =
            score_features_q10_with_calib(&model, &feats_buf, &novel.code_subwords, calib_mode)
                .map_err(|e| format!("scoring failed: {e}"))?;
        score_us += t1.elapsed().as_micros();
        last_meta = (
            novel.files_seen,
            novel.hunks_seen,
            novel.atom_seq.len(),
            novel.tot_atom_add,
            novel.tot_atom_del,
            novel.tot_atom_ctx,
            novel.code_subwords.len(),
            novel.path_subwords.len(),
            is_trunc,
            trunc_flags,
        );
    }
    let (files, hunks, seq_len, a_add, a_del, a_ctx, csw, psw, is_trunc, trunc_flags) = last_meta;
    println!(
        "extract files={files} hunks={hunks} atom_seq={seq_len} atoms_add={a_add} atoms_del={a_del} atoms_ctx={a_ctx} code_sw={csw} path_sw={psw} truncated={is_trunc} trunc_flags=0x{trunc_flags:02x}"
    );
    println!(
        "score total_q16={} mlp_q16={} odt_q16={} vocab_q16={} prob_u16={} buggy={} tail_sat={} calib={}",
        last_sc.total_q16,
        last_sc.mlp_q16,
        last_sc.odt_q16,
        last_sc.vocab_q16,
        last_sc.prob_u16,
        last_sc.buggy_decision,
        last_sc.tail_saturated,
        calib_mode.as_str(),
    );
    if bench_iters > 1 {
        let tot = (extract_us + score_us).max(1);
        println!(
            "bench iters={bench_iters} extract_us={extract_us} score_us={score_us} total_us={tot} ns_per_commit={}",
            (tot * 1_000) / (bench_iters as u128)
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!("valence {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--help" | "-h") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("score") => match run_score(&args[1..]) {
            Ok(code) => code,
            Err(msg) => {
                eprintln!("error: {msg}");
                ExitCode::from(2)
            }
        },
        Some("inspect") => finish(run_inspect(&args[1..])),
        Some("features") => finish(run_features(&args[1..])),
        Some("extract-diff") => finish(run_extract_diff(&args[1..])),
        Some("score-diff") => finish(run_score_diff(&args[1..])),
        Some("score-diffs") => finish(run_score_diffs(&args[1..])),
        Some("score-batch-i16") => finish(run_score_batch(&args[1..])),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn finish(res: Result<(), String>) -> ExitCode {
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(2)
        }
    }
}
