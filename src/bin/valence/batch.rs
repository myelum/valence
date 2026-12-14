//! Multi-threaded `batch`, streaming `features`, `score-diffs`, and `score-batch-i16`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use valence::math::{FNV_OFFSET_BASIS, fnv64_finish, fnv64_mix, fnv64_step};
use valence::{
    CalibMode, DEFAULT_WARN_THRESHOLD_BPS, FeatureSet, TriageMode, VALENCE_FULL_DIM,
    ValenceProfile, ValenceScore, Workspace, default_thread_count, extract_full184_q10_with,
    parse_threshold_bps, score_batch_raw, score_features_q10_with_calib, score_prestd_with_calib,
    triage_batch,
};

use crate::io::{
    MAX_BATCH_ROWS, MAX_DIFF_BYTES, MAX_MATRIX_BYTES, atomic_write_bytes, load_diff_stream,
    load_i16_matrix, load_model, pack_score_record, pack_triage_record, parse_framed_slices,
    read_bounded, read_file_bounded,
};

pub fn next_val<'a>(args: &'a [String], i: &mut usize) -> Result<&'a str, String> {
    let fl = args[*i].as_str();
    let v = args
        .get(*i + 1)
        .ok_or_else(|| format!("missing value for `{fl}`"))?;
    *i += 2;
    Ok(v.as_str())
}

pub fn parse_calib_flag(raw: &str) -> Result<CalibMode, String> {
    CalibMode::parse_cli(raw)
        .ok_or_else(|| format!("invalid --calib `{raw}` (expected `step` or `interp`)"))
}

pub fn parse_triage_mode(raw: &str, thr_bps: u16) -> Result<TriageMode, String> {
    match raw {
        "band" => Ok(TriageMode::Band(thr_bps)),
        "fail-on-high" => Ok(TriageMode::FailOnHigh(thr_bps)),
        "buggy50" => Ok(TriageMode::Buggy50),
        _ => Err(format!("invalid --mode `{raw}`")),
    }
}

pub fn run_batch(args: &[String]) -> Result<(), String> {
    let (mut stream_arg, mut profile, mut calib, mut threads, mut do_triage) = (
        None::<&str>,
        ValenceProfile::Small,
        CalibMode::Step,
        default_thread_count(),
        false,
    );
    let (mut thr_bps, mut mode_str, mut out_p, mut i) = (
        DEFAULT_WARN_THRESHOLD_BPS,
        "fail-on-high",
        None::<PathBuf>,
        0usize,
    );
    while i < args.len() {
        match args[i].as_str() {
            "--triage" => {
                do_triage = true;
                i += 1;
            }
            "--model" => {
                let v = next_val(args, &mut i)?;
                profile =
                    ValenceProfile::parse_cli(v).ok_or_else(|| format!("invalid --model `{v}`"))?;
            }
            "--calib" => calib = parse_calib_flag(next_val(args, &mut i)?)?,
            "--threads" => {
                let v = next_val(args, &mut i)?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads `{v}`"))?;
                if threads == 0 || threads > 256 {
                    return Err(format!("--threads `{v}` out of range 1..=256"));
                }
            }
            "--warn-threshold" => thr_bps = parse_threshold_bps(next_val(args, &mut i)?)?,
            "--mode" => mode_str = next_val(args, &mut i)?,
            "--out" => out_p = Some(PathBuf::from(next_val(args, &mut i)?)),
            a if (a == "-" || !a.starts_with('-')) && stream_arg.is_none() => {
                stream_arg = Some(a);
                i += 1;
            }
            f => return Err(format!("unknown batch flag `{f}`")),
        }
    }
    let raw = match stream_arg {
        None | Some("-") => read_bounded(io::stdin(), MAX_MATRIX_BYTES, "stdin diff stream")?,
        Some(p) => read_file_bounded(Path::new(p), MAX_MATRIX_BYTES, "diff stream")?,
    };
    let slices = parse_framed_slices(&raw)?;
    let (n, total_bytes, t0) = (
        slices.len(),
        slices.iter().map(|s| s.len()).sum::<usize>(),
        Instant::now(),
    );
    if do_triage {
        let mode = parse_triage_mode(mode_str, thr_bps)?;
        let reps =
            triage_batch(&slices, profile, calib, mode, threads).map_err(|e| format!("{e}"))?;
        let us = t0.elapsed().as_micros().max(1);
        let (mut out, mut nh, mut te, mut tt) = (Vec::with_capacity(n * 16), 0usize, 0u64, 0u64);
        for &r in &reps {
            pack_triage_record(r, &mut out);
            nh += usize::from(r.score.is_high);
            te += u64::from(r.score.trees_evaluated);
            tt += u64::from(r.score.trees_total);
        }
        let chk = fnv64_mix(&out);
        if let Some(p) = &out_p {
            atomic_write_bytes(p, &out)?;
        }
        println!(
            "batch triage rows={n} threads={threads} model={} calib={} mode={} bytes={total_bytes} elapsed_us={us} commits_per_sec={} high={nh} trees_eval={te} trees_total={tt} fnv64=0x{chk:016x}",
            profile.wire_name(),
            calib.as_str(),
            mode.mode_name(),
            ((n as u128) * 1_000_000) / us,
        );
    } else {
        let scores =
            score_batch_raw(&slices, profile, calib, threads).map_err(|e| format!("{e}"))?;
        let us = t0.elapsed().as_micros().max(1);
        let (mut out, mut nb) = (Vec::with_capacity(n * 24), 0usize);
        for &sc in &scores {
            pack_score_record(sc, &mut out);
            nb += usize::from(sc.buggy_decision);
        }
        let chk = fnv64_mix(&out);
        if let Some(p) = &out_p {
            atomic_write_bytes(p, &out)?;
        }
        println!(
            "batch rows={n} threads={threads} model={} calib={} bytes={total_bytes} elapsed_us={us} commits_per_sec={} buggy={nb} fnv64=0x{chk:016x}",
            profile.wire_name(),
            calib.as_str(),
            ((n as u128) * 1_000_000) / us,
        );
    }
    Ok(())
}

#[cold]
pub fn run_score_diffs(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("score-diffs requires <model.valence1> <diffs.stream>".into());
    }
    let (model, _) = load_model(Path::new(&args[0]))?;
    if usize::from(model.n_features()) != VALENCE_FULL_DIM {
        return Err(format!("requires {VALENCE_FULL_DIM}-feature model"));
    }
    let diffs = load_diff_stream(Path::new(&args[1]))?;
    let (mut calib, mut allow_t, mut out_p, mut out_x, mut iters, mut i) =
        (CalibMode::Step, false, None, None, 1usize, 2usize);
    while i < args.len() {
        match args[i].as_str() {
            "--allow-truncated" => {
                allow_t = true;
                i += 1;
            }
            "--calib" => calib = parse_calib_flag(next_val(args, &mut i)?)?,
            "--out" => out_p = Some(PathBuf::from(next_val(args, &mut i)?)),
            "--out-x" => out_x = Some(PathBuf::from(next_val(args, &mut i)?)),
            "--bench-iters" => {
                let v = next_val(args, &mut i)?;
                iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{v}`"))?;
                if iters == 0 {
                    return Err("--bench-iters must be >= 1".into());
                }
            }
            f => return Err(format!("unknown flag `{f}`")),
        }
    }
    let (n, fs) = (diffs.len(), model.feature_set());
    let (mut feats, mut scores, mut ws, mut n_trunc) = (
        vec![[0i16; VALENCE_FULL_DIM]; n],
        vec![ValenceScore::default(); n],
        Workspace::new(),
        0usize,
    );
    let t0 = Instant::now();
    for it in 0..iters {
        n_trunc = 0;
        for (r, d) in diffs.iter().enumerate() {
            let (f, tf, _, _) = extract_full184_q10_with(&mut ws, d, fs);
            if tf != 0 {
                n_trunc += 1;
                if !allow_t && it == 0 {
                    return Err(format!("record {r} truncated (0x{tf:02x})"));
                }
            }
            feats[r] = f;
        }
    }
    let (ext_us, t1) = (t0.elapsed().as_micros().max(1), Instant::now());
    for _ in 0..iters {
        for r in 0..n {
            scores[r] = score_features_q10_with_calib(&model, &feats[r], &[], calib)
                .map_err(|e| format!("{e}"))?;
        }
    }
    let (inf_us, tot_c) = (
        t1.elapsed().as_micros().max(1),
        (n as u128) * (iters as u128),
    );
    let tot_us = ext_us + inf_us;
    let (mut out, mut nb) = (Vec::with_capacity(n * 24), 0usize);
    for &sc in &scores {
        pack_score_record(sc, &mut out);
        nb += usize::from(sc.buggy_decision);
    }
    let chk = fnv64_mix(&out);
    if let Some(p) = &out_p {
        atomic_write_bytes(p, &out)?;
    }
    if let Some(px) = &out_x {
        let mut xb = Vec::with_capacity(n * VALENCE_FULL_DIM * 2);
        for row in &feats {
            for &v in row {
                xb.extend_from_slice(&v.to_le_bytes());
            }
        }
        atomic_write_bytes(px, &xb)?;
    }
    println!(
        "e2e rows={n} iters={iters} extract_us={ext_us} infer_us={inf_us} total_us={tot_us} ext_ns={} inf_ns={} total_ns={} commits_per_sec={} truncated={n_trunc} buggy={nb} fnv64=0x{chk:016x}",
        (ext_us * 1_000) / tot_c,
        (inf_us * 1_000) / tot_c,
        (tot_us * 1_000) / tot_c,
        (tot_c * 1_000_000) / tot_us,
    );
    Ok(())
}

#[cold]
pub fn run_score_batch(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("score-batch-i16 requires <model> <x_q10> <n_rows>".into());
    }
    let n_rows = args[2]
        .parse::<usize>()
        .map_err(|_| format!("invalid n_rows `{}`", args[2]))?;
    if n_rows == 0 || n_rows > MAX_BATCH_ROWS {
        return Err("n_rows out of range".into());
    }
    let (mut calib, mut x_std_p, mut out_p, mut iters, mut i) =
        (CalibMode::Step, None, None, 1usize, 3usize);
    while i < args.len() {
        let fl = args[i].as_str();
        let v = next_val(args, &mut i)?;
        match fl {
            "--calib" => calib = parse_calib_flag(v)?,
            "--x-std" => x_std_p = Some(PathBuf::from(v)),
            "--out" => out_p = Some(PathBuf::from(v)),
            "--bench-iters" => {
                iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --bench-iters `{v}`"))?;
                if iters == 0 {
                    return Err("--bench-iters must be >= 1".into());
                }
            }
            _ => return Err(format!("unknown flag `{fl}`")),
        }
    }
    let (model, _) = load_model(Path::new(&args[0]))?;
    if model.vocab().is_some() {
        return Err("score-batch-i16 does not accept vocabulary models".into());
    }
    let d = usize::from(model.n_features());
    let elems = n_rows.checked_mul(d).ok_or("overflow")?;
    let x_q10 = load_i16_matrix(Path::new(&args[1]), elems)?;
    let x_std = x_std_p
        .as_deref()
        .map(|p| load_i16_matrix(p, elems))
        .transpose()?;
    let (mut scores, t0) = (vec![ValenceScore::default(); n_rows], Instant::now());
    for _ in 0..iters {
        for (r, slot) in scores.iter_mut().enumerate().take(n_rows) {
            let off = r * d;
            *slot = match &x_std {
                Some(xs) => score_prestd_with_calib(
                    &model,
                    &x_q10[off..off + d],
                    &xs[off..off + d],
                    &[],
                    calib,
                ),
                None => score_features_q10_with_calib(&model, &x_q10[off..off + d], &[], calib),
            }
            .map_err(|e| format!("row {r}: {e}"))?;
        }
    }
    let (us, tot) = (
        t0.elapsed().as_micros().max(1),
        (n_rows as u128) * (iters as u128),
    );
    let (mut out, mut nb) = (Vec::with_capacity(n_rows * 24), 0usize);
    for &sc in &scores {
        pack_score_record(sc, &mut out);
        nb += usize::from(sc.buggy_decision);
    }
    let chk = fnv64_mix(&out);
    if let Some(p) = &out_p {
        atomic_write_bytes(p, &out)?;
    }
    println!(
        "batch rows={n_rows} iters={iters} elapsed_us={us} ns_per_commit={} commits_per_sec={} buggy={nb} fnv64=0x{chk:016x}",
        (us * 1_000) / tot.max(1),
        (tot * 1_000_000) / us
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

fn stream_next_diff(r: &mut impl Read, buf: &mut Vec<u8>) -> Result<Option<()>, String> {
    let (mut hdr, mut got) = ([0u8; 4], 0usize);
    while got < 4 {
        let n = r
            .read(&mut hdr[got..])
            .map_err(|e| format!("stream read: {e}"))?;
        if n == 0 {
            return if got == 0 {
                Ok(None)
            } else {
                Err("truncated frame header".into())
            };
        }
        got += n;
    }
    let len = u32::from_le_bytes(hdr) as usize;
    if (len as u64) > MAX_DIFF_BYTES {
        return Err(format!("frame length {len} exceeds limit"));
    }
    buf.resize(len, 0);
    r.read_exact(buf)
        .map_err(|e| format!("truncated payload: {e}"))?;
    Ok(Some(()))
}

struct FeaturesArgs {
    in_p: Option<PathBuf>,
    fs: FeatureSet,
    out_p: Option<PathBuf>,
    out_t: Option<PathBuf>,
}

#[cold]
fn parse_features_args(args: &[String]) -> Result<FeaturesArgs, String> {
    let (mut in_p, mut saw_in, mut fs, mut out_p, mut out_t, mut i) = (
        None::<PathBuf>,
        false,
        FeatureSet::V10,
        None::<PathBuf>,
        None::<PathBuf>,
        0usize,
    );
    while i < args.len() {
        match args[i].as_str() {
            "--q10" => i += 1,
            "--featureset" => {
                let r = next_val(args, &mut i)?;
                fs = FeatureSet::parse_cli(r)
                    .ok_or_else(|| format!("invalid --featureset `{r}`"))?;
            }
            "--out" => {
                let r = next_val(args, &mut i)?;
                if r != "-" {
                    out_p = Some(PathBuf::from(r));
                }
            }
            "--out-trunc" => out_t = Some(PathBuf::from(next_val(args, &mut i)?)),
            "-" if !saw_in => {
                saw_in = true;
                i += 1;
            }
            a if !a.starts_with('-') && !saw_in => {
                in_p = Some(PathBuf::from(a));
                saw_in = true;
                i += 1;
            }
            f => return Err(format!("unknown features argument `{f}`")),
        }
    }
    Ok(FeaturesArgs {
        in_p,
        fs,
        out_p,
        out_t,
    })
}

#[cold]
pub fn run_features(args: &[String]) -> Result<(), String> {
    let FeaturesArgs {
        in_p,
        fs,
        out_p,
        out_t,
    } = parse_features_args(args)?;
    let stdin = io::stdin();
    let mut reader: Box<dyn Read> = match &in_p {
        Some(p) => Box::new(BufReader::with_capacity(
            256 * 1024,
            File::open(p).map_err(|e| format!("open `{}`: {e}", p.display()))?,
        )),
        None => Box::new(BufReader::with_capacity(256 * 1024, stdin.lock())),
    };
    let (t0, mut raw, mut row_b, mut tvec, mut mem) = (
        Instant::now(),
        Vec::with_capacity(16 * 1024),
        [0u8; VALENCE_FULL_DIM * 2],
        Vec::new(),
        Vec::new(),
    );
    let stdout = io::stdout();
    let mut out_w = out_p
        .is_none()
        .then(|| BufWriter::with_capacity(256 * 1024, stdout.lock()));
    let (mut ws, mut n_rows, mut n_trunc, mut fnv) =
        (Workspace::new(), 0usize, 0usize, FNV_OFFSET_BASIS);
    while stream_next_diff(&mut reader, &mut raw)?.is_some() {
        if n_rows >= MAX_BATCH_ROWS {
            return Err("stream exceeds MAX_BATCH_ROWS".into());
        }
        let text = match std::str::from_utf8(&raw) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(&raw),
        };
        let (feats, tf, _, _) = extract_full184_q10_with(&mut ws, text.as_ref(), fs);
        if tf != 0 {
            n_trunc += 1;
        }
        if out_t.is_some() {
            tvec.push(tf);
        }
        for (k, &v) in feats.iter().enumerate() {
            let [lo, hi] = v.to_le_bytes();
            row_b[k * 2] = lo;
            row_b[k * 2 + 1] = hi;
        }
        fnv = fnv64_step(fnv, &row_b);
        if let Some(w) = out_w.as_mut() {
            w.write_all(&row_b).map_err(|e| format!("stdout: {e}"))?;
        } else {
            mem.extend_from_slice(&row_b);
        }
        n_rows += 1;
    }
    if let Some(mut w) = out_w {
        w.flush().map_err(|e| format!("flush: {e}"))?;
    } else if let Some(p) = &out_p {
        atomic_write_bytes(p, &mem)?;
    }
    if let Some(tp) = &out_t {
        atomic_write_bytes(tp, &tvec)?;
    }
    let us = t0.elapsed().as_micros().max(1);
    let sum = format!(
        "features rows={n_rows} featureset={} dim={VALENCE_FULL_DIM} q10=true truncated={n_trunc} elapsed_us={us} commits_per_sec={} fnv64=0x{:016x}",
        fs.as_str(),
        ((n_rows as u128) * 1_000_000) / us,
        fnv64_finish(fnv)
    );
    if out_p.is_some() {
        println!("{sum}");
    } else {
        eprintln!("{sum}");
    }
    Ok(())
}
