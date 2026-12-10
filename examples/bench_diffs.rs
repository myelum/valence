#![forbid(unsafe_code)]

//! Warm in-process latency benchmark for `valence`.
//!
//! Reads a sequence of length-prefixed (`u32` LE byte length + payload) unified diffs from stdin,
//! warms up the lazy `OnceLock` models, runs 3 timed passes over the stream, and prints JSON
//! nanosecond summary statistics (`p50`, `p95`, `p99`, `mean`) for extraction and inference.

use std::io::{self, Read};
use std::process::ExitCode;
use std::time::Instant;

use valence::{
    MAX_GUARD_STDIN_BYTES, ValenceProfile, embedded_model, extract_full184_diff,
    score_features_q10, score_unified_diff,
};

const MAX_BENCH_STREAM_BYTES: u64 = 512 * 1024 * 1024;

struct LatencyStats {
    p50_ns: u64,
    p95_ns: u64,
    p99_ns: u64,
    mean_ns: u64,
    max_ns: u64,
}

fn read_framed_diffs() -> Result<Vec<Vec<u8>>, String> {
    let mut raw = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_BENCH_STREAM_BYTES)
        .read_to_end(&mut raw)
        .map_err(|e| format!("stdin read failed: {e}"))?;
    let mut diffs = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(len_slice) = raw.get(pos..pos + 4) else {
            return Err("truncated frame length".to_owned());
        };
        let len_arr: [u8; 4] = len_slice
            .try_into()
            .map_err(|_| "invalid frame length".to_owned())?;
        let len = u32::from_le_bytes(len_arr) as usize;
        pos += 4;
        let Some(payload) = raw.get(pos..pos + len) else {
            return Err("truncated frame payload".to_owned());
        };
        diffs.push(payload.to_vec());
        pos += len;
    }
    Ok(diffs)
}

fn summarize_ns(mut samples: Vec<u64>) -> LatencyStats {
    if samples.is_empty() {
        return LatencyStats {
            p50_ns: 0,
            p95_ns: 0,
            p99_ns: 0,
            mean_ns: 0,
            max_ns: 0,
        };
    }
    samples.sort_unstable();
    let n = samples.len();
    let p50_ns = samples[(n - 1) * 50 / 100];
    let p95_ns = samples[(n - 1) * 95 / 100];
    let p99_ns = samples[(n - 1) * 99 / 100];
    let max_ns = samples[n - 1];
    let sum: u128 = samples.iter().map(|&v| u128::from(v)).sum();
    let mean_ns = u64::try_from(sum / (n as u128)).unwrap_or(u64::MAX);
    LatencyStats {
        p50_ns,
        p95_ns,
        p99_ns,
        mean_ns,
        max_ns,
    }
}

fn bounded_str(diff: &[u8]) -> String {
    let slice = if diff.len() > MAX_GUARD_STDIN_BYTES {
        let mut end = MAX_GUARD_STDIN_BYTES;
        let floor = end.saturating_sub(3);
        while end > floor && (diff[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        &diff[..end]
    } else {
        diff
    };
    String::from_utf8_lossy(slice).into_owned()
}

fn fmt_stats(name: &str, s: &LatencyStats) -> String {
    format!(
        "\"{name}\":{{\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"mean_ns\":{},\"max_ns\":{}}}",
        s.p50_ns, s.p95_ns, s.p99_ns, s.mean_ns, s.max_ns
    )
}

fn run_bench() -> Result<(), String> {
    let diffs = read_framed_diffs()?;
    let small = embedded_model(ValenceProfile::Small).map_err(|e| format!("{e}"))?;
    let nano = embedded_model(ValenceProfile::Nano).map_err(|e| format!("{e}"))?;

    // Warm caches with one full untimed pass.
    let mut checksum: u64 = 0;
    for d in &diffs {
        let r = score_unified_diff(d, ValenceProfile::Small).map_err(|e| format!("{e}"))?;
        checksum = checksum.wrapping_add(u64::from(r.prob_q16));
    }

    const PASSES: usize = 3;
    let cap = diffs.len().saturating_mul(PASSES);
    let mut small_total = Vec::with_capacity(cap);
    let mut nano_total = Vec::with_capacity(cap);
    let mut extract_ns = Vec::with_capacity(cap);
    let mut small_infer = Vec::with_capacity(cap);
    let mut nano_infer = Vec::with_capacity(cap);

    for _ in 0..PASSES {
        for d in &diffs {
            let t0 = Instant::now();
            let r_s = score_unified_diff(d, ValenceProfile::Small).map_err(|e| format!("{e}"))?;
            small_total.push(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
            checksum = checksum.wrapping_add(u64::from(r_s.prob_q16));

            let t1 = Instant::now();
            let r_n = score_unified_diff(d, ValenceProfile::Nano).map_err(|e| format!("{e}"))?;
            nano_total.push(u64::try_from(t1.elapsed().as_nanos()).unwrap_or(u64::MAX));
            checksum = checksum.wrapping_add(u64::from(r_n.prob_q16));

            let text = bounded_str(d);
            let t2 = Instant::now();
            let ext = extract_full184_diff(&text);
            extract_ns.push(u64::try_from(t2.elapsed().as_nanos()).unwrap_or(u64::MAX));

            let t3 = Instant::now();
            let s_s = score_features_q10(small, &ext.features_q10, &ext.novel.code_subwords)
                .map_err(|e| format!("{e}"))?;
            small_infer.push(u64::try_from(t3.elapsed().as_nanos()).unwrap_or(u64::MAX));
            checksum = checksum.wrapping_add(u64::from(s_s.prob_u16));

            let t4 = Instant::now();
            let s_n = score_features_q10(nano, &ext.features_q10, &ext.novel.code_subwords)
                .map_err(|e| format!("{e}"))?;
            nano_infer.push(u64::try_from(t4.elapsed().as_nanos()).unwrap_or(u64::MAX));
            checksum = checksum.wrapping_add(u64::from(s_n.prob_u16));
        }
    }

    let parts = [
        fmt_stats("small_total", &summarize_ns(small_total)),
        fmt_stats("nano_total", &summarize_ns(nano_total)),
        fmt_stats("extract_only", &summarize_ns(extract_ns)),
        fmt_stats("small_infer_only", &summarize_ns(small_infer)),
        fmt_stats("nano_infer_only", &summarize_ns(nano_infer)),
    ];
    println!(
        "{{\"count\":{},\"passes\":{},\"checksum\":{},{}}}",
        diffs.len(),
        PASSES,
        checksum,
        parts.join(",")
    );
    Ok(())
}

fn main() -> ExitCode {
    match run_bench() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("bench_diffs error: {msg}");
            ExitCode::FAILURE
        }
    }
}
