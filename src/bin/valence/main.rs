#![forbid(unsafe_code)]

//! Pure-integer CLI for VALENCE.

mod batch;
mod io;

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use valence::{
    CalibMode, DEFAULT_WARN_THRESHOLD_BPS, FeatureSet, RiskBand, VALENCE_FULL_DIM,
    VALENCE_NOVEL_DIM, ValenceProfile, ValenceScore, Workspace,
    extract_full184_diff_with_featureset, extract_valence_diff_with_featureset,
    parse_threshold_bps, score_features_q10_with_calib, score_with, triage_with,
};

use self::batch::{
    next_val, parse_calib_flag, parse_triage_mode, run_batch, run_features, run_score_batch,
    run_score_diffs,
};
use self::io::{
    format_bps_decimal, format_extraction_json, format_full184_json, format_risk_report_json,
    format_triage_report_json, load_model, print_model_summary, read_diff_bytes, read_diff_input,
};

const USAGE: &str = "\
usage:
  valence score [diff-file|-] [--model small|nano|small-v11|nano-v11] [--calib step|interp] [--warn-threshold 0.65] [--json] [--fail-on-high]
  valence triage [diff-file|-] [--model small|nano|small-v11|nano-v11] [--calib step|interp] [--warn-threshold 0.65] [--mode band|fail-on-high|buggy50] [--json]
  valence batch <diffs.stream|-> [--model small|nano|small-v11|nano-v11] [--calib step|interp] [--threads N] [--triage] [--warn-threshold 0.65] [--mode band|fail-on-high|buggy50] [--out scores.bin]
  valence inspect <model.valence1>
  valence features [diffs.stream|-] [--featureset v10|v11] [--q10] [--out <x_q10.i16|->] [--out-trunc <trunc.u8>]
  valence extract-diff [diff-file|-] [--full184] [--featureset v10|v11]
  valence score-diff <model.valence1> [diff-file|-] [--calib step|interp] [--allow-truncated] [--bench-iters N]
  valence score-diffs <model.valence1> <diffs.stream> [--calib step|interp] [--allow-truncated] [--out <scores.bin>] [--out-x <x_q10.i16>] [--bench-iters N]
  valence score-batch-i16 <model.valence1> <x_q10.i16> <n_rows> [--calib step|interp] [--x-std <x_std_q8.i16>] [--out <scores.bin>] [--bench-iters N]
  valence --version | --help";

struct CommonArgs<'a> {
    diff: Option<&'a str>,
    profile: ValenceProfile,
    calib: CalibMode,
    thr_bps: u16,
    mode: &'a str,
    json: bool,
    fail_on_high: bool,
}

#[cold]
fn parse_common<'a>(args: &'a [String], is_triage: bool) -> Result<CommonArgs<'a>, String> {
    let mut c = CommonArgs {
        diff: None,
        profile: ValenceProfile::Small,
        calib: CalibMode::Step,
        thr_bps: DEFAULT_WARN_THRESHOLD_BPS,
        mode: "band",
        json: false,
        fail_on_high: false,
    };
    let sub = if is_triage { "triage" } else { "score" };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                c.json = true;
                i += 1;
            }
            "--fail-on-high" => {
                c.fail_on_high = true;
                i += 1;
            }
            "--model" => {
                let r = next_val(args, &mut i)?;
                c.profile = ValenceProfile::parse_cli(r).ok_or_else(|| format!("invalid --model `{r}` (expected `small`, `nano`, `small-v11`, or `nano-v11`)"))?;
            }
            "--calib" => c.calib = parse_calib_flag(next_val(args, &mut i)?)?,
            "--warn-threshold" => c.thr_bps = parse_threshold_bps(next_val(args, &mut i)?)?,
            "--mode" if is_triage => c.mode = next_val(args, &mut i)?,
            a if a == "-" || !a.starts_with('-') => {
                if c.diff.is_some() {
                    return Err(format!("unexpected {sub} argument `{a}`"));
                }
                c.diff = Some(a);
                i += 1;
            }
            a => return Err(format!("unknown {sub} flag `{a}`")),
        }
    }
    Ok(c)
}

fn run_score(args: &[String]) -> Result<ExitCode, String> {
    let c = parse_common(args, false)?;
    let bytes = read_diff_bytes(c.diff)?;
    let (mut ws, t0) = (Workspace::new(), Instant::now());
    let r = score_with(&mut ws, &bytes, c.profile, c.thr_bps, c.calib)
        .map_err(|e| format!("scoring failed: {e}"))?;
    let us = t0.elapsed().as_micros();
    if c.json {
        println!("{}", format_risk_report_json(&r, c.thr_bps, us));
    } else {
        println!(
            "valence band={} prob={} model={} calib={} files={} hunks={} logit_q16={} tail_sat={} trunc=0x{:02x} elapsed_us={us}",
            r.band.as_str(),
            format_bps_decimal(r.prob_bps),
            r.profile.wire_name(),
            r.calib_mode.as_str(),
            r.files_seen,
            r.hunks_seen,
            r.logit_q16,
            r.tail_saturated,
            r.truncation_flags,
        );
    }
    Ok(if c.fail_on_high && r.band == RiskBand::High {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn run_triage(args: &[String]) -> Result<ExitCode, String> {
    let c = parse_common(args, true)?;
    let mode = parse_triage_mode(c.mode, c.thr_bps)?;
    let bytes = read_diff_bytes(c.diff)?;
    let (mut ws, t0) = (Workspace::new(), Instant::now());
    let r = triage_with(&mut ws, &bytes, c.profile, c.calib, mode)
        .map_err(|e| format!("triage failed: {e}"))?;
    let us = t0.elapsed().as_micros();
    if c.json {
        println!("{}", format_triage_report_json(&r, us));
    } else {
        println!(
            "valence triage band={} trees={}/{} model={} calib={} mode={} files={} hunks={} trunc=0x{:02x} elapsed_us={us}",
            r.score.band.as_str(),
            r.score.trees_evaluated,
            r.score.trees_total,
            r.profile.wire_name(),
            r.calib_mode.as_str(),
            r.mode.mode_name(),
            r.files_seen,
            r.hunks_seen,
            r.truncation_flags,
        );
    }
    Ok(
        if (c.fail_on_high || c.mode == "fail-on-high") && r.score.is_high {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        },
    )
}

#[cold]
fn run_extract_diff(args: &[String]) -> Result<(), String> {
    let (mut diff_arg, mut full184, mut fs, mut i) = (None, false, FeatureSet::V10, 0usize);
    while i < args.len() {
        match args[i].as_str() {
            "--full184" => {
                full184 = true;
                i += 1;
            }
            "--featureset" => {
                let r = next_val(args, &mut i)?;
                fs = FeatureSet::parse_cli(r)
                    .ok_or_else(|| format!("invalid --featureset `{r}`"))?;
            }
            a if (a == "-" || !a.starts_with('-')) && diff_arg.is_none() => {
                diff_arg = Some(a);
                i += 1;
            }
            a => return Err(format!("unexpected extract-diff argument `{a}`")),
        }
    }
    let diff = read_diff_input(diff_arg)?;
    if full184 {
        println!(
            "{}",
            format_full184_json(&extract_full184_diff_with_featureset(&diff, fs))
        );
    } else {
        println!(
            "{}",
            format_extraction_json(&extract_valence_diff_with_featureset(&diff, fs))
        );
    }
    Ok(())
}

#[cold]
fn run_score_diff(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("score-diff requires <model.valence1>".into());
    }
    let (model, _) = load_model(Path::new(&args[0]))?;
    let (mut diff_arg, mut allow_trunc, mut iters, mut calib, mut i) =
        (None, false, 1usize, CalibMode::Step, 1usize);
    while i < args.len() {
        match args[i].as_str() {
            "--allow-truncated" => {
                allow_trunc = true;
                i += 1;
            }
            "--calib" => calib = parse_calib_flag(next_val(args, &mut i)?)?,
            "--bench-iters" => {
                let v = next_val(args, &mut i)?;
                iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{v}`"))?;
                if iters == 0 {
                    return Err("--bench-iters must be >= 1".into());
                }
            }
            a if (a == "-" || !a.starts_with('-')) && diff_arg.is_none() => {
                diff_arg = Some(a);
                i += 1;
            }
            a => return Err(format!("unexpected score-diff argument `{a}`")),
        }
    }
    let nf = usize::from(model.n_features());
    if nf != VALENCE_NOVEL_DIM && nf != VALENCE_FULL_DIM {
        return Err(format!("unsupported feature dim {nf}"));
    }
    let diff = read_diff_input(diff_arg)?;
    let (mut ext_us, mut sc_us, mut last_sc, fs) =
        (0u128, 0u128, ValenceScore::default(), model.feature_set());
    let mut meta = (
        0u32, 0u32, 0usize, 0u32, 0u32, 0u32, 0usize, 0usize, false, 0u8,
    );
    for _ in 0..iters {
        let t0 = Instant::now();
        let (fb, nov, tf, is_tr) = if nf == VALENCE_FULL_DIM {
            let e = extract_full184_diff_with_featureset(&diff, fs);
            let (tf, tr) = (e.truncated_flags, e.is_truncated());
            (e.features_q10.to_vec(), e.novel, tf, tr)
        } else {
            let e = extract_valence_diff_with_featureset(&diff, fs);
            let (tf, tr) = (e.truncated_flags, e.is_truncated());
            (e.novel_q10.to_vec(), e, tf, tr)
        };
        ext_us += t0.elapsed().as_micros();
        if is_tr && !allow_trunc {
            return Err(format!(
                "diff truncated (0x{tf:02x}); pass --allow-truncated"
            ));
        }
        let t1 = Instant::now();
        last_sc = score_features_q10_with_calib(&model, &fb, &nov.code_subwords, calib)
            .map_err(|e| format!("{e}"))?;
        sc_us += t1.elapsed().as_micros();
        meta = (
            nov.files_seen,
            nov.hunks_seen,
            nov.atom_seq.len(),
            nov.tot_atom_add,
            nov.tot_atom_del,
            nov.tot_atom_ctx,
            nov.code_subwords.len(),
            nov.path_subwords.len(),
            is_tr,
            tf,
        );
    }
    let (files, hunks, seq, aa, ad, ac, csw, psw, is_tr, tf) = meta;
    println!(
        "extract files={files} hunks={hunks} atom_seq={seq} atoms_add={aa} atoms_del={ad} atoms_ctx={ac} code_sw={csw} path_sw={psw} truncated={is_tr} trunc_flags=0x{tf:02x}"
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
        calib.as_str()
    );
    if iters > 1 {
        let tot = (ext_us + sc_us).max(1);
        println!(
            "bench iters={iters} extract_us={ext_us} score_us={sc_us} total_us={tot} ns_per_commit={}",
            (tot * 1_000) / (iters as u128)
        );
    }
    Ok(())
}

fn finish(res: Result<(), String>) -> ExitCode {
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(m) => {
            eprintln!("error: {m}");
            ExitCode::from(2)
        }
    }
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
        Some("score") => run_score(&args[1..]).unwrap_or_else(|m| {
            eprintln!("error: {m}");
            ExitCode::from(2)
        }),
        Some("triage") => run_triage(&args[1..]).unwrap_or_else(|m| {
            eprintln!("error: {m}");
            ExitCode::from(2)
        }),
        Some("batch") => finish(run_batch(&args[1..])),
        Some("inspect") => finish(if args.len() == 2 {
            load_model(Path::new(&args[1])).map(|(m, n)| print_model_summary(&m, n))
        } else {
            Err("inspect requires <model.valence1>".into())
        }),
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
