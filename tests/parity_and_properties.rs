#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines
)]

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use valence::math::fnv64_mix;
use valence::scan::{FileRole, parse_git_b_path};
use valence::{
    CalibMode, DEFAULT_WARN_THRESHOLD_BPS, FeatureSet, MAX_DISTINCT_KEYS, MAX_GUARD_STDIN_BYTES,
    MAX_LINE_BYTES, MAX_PROD_FILES_TRACKED, MAX_TOTAL_SCAN_LINES, RiskBand, TRUNC_DIFF_BYTES,
    TRUNC_DISTINCT_KEYS, TRUNC_LINE_BYTES, TRUNC_PROD_FILES, TRUNC_TOTAL_LINES, TriageBand,
    TriageMode, VALENCE_FULL_DIM, VALENCE1_MAGIC, VALENCE1_VERSION, ValenceProfile, Workspace,
    classify_band, classify_file, decode_model, embedded_model, embedded_weight_bytes,
    encode_model, extract_full184_diff_with_featureset, extract_full184_q10_with, prob_q16_to_bps,
    score_features_q10_with_calib, score_unified_diff_with_options, score_with,
    triage_features_q10,
};

fn env_existing_path(var: &str) -> Option<String> {
    std::env::var(var)
        .ok()
        .filter(|p| !p.is_empty() && Path::new(p).exists())
}

fn oracle_bin() -> Option<String> {
    env_existing_path("VALENCE_ORACLE_BIN")
}

fn corpus_bin() -> Option<String> {
    env_existing_path("VALENCE_CORPUS_BIN")
}

fn golden_v10_bin() -> Option<String> {
    env_existing_path("VALENCE_GOLDEN_V10_BIN")
}

fn golden_v11_bin() -> Option<String> {
    env_existing_path("VALENCE_GOLDEN_V11_BIN")
}

fn valence_bin() -> &'static str {
    env!("CARGO_BIN_EXE_valence")
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn load_corpus(path: &str) -> Vec<Vec<u8>> {
    let raw = fs::read(path).expect("read corpus.bin");
    let mut diffs = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        diffs.push(raw[pos..pos + len].to_vec());
        pos += len;
    }
    assert_eq!(diffs.len(), 245);
    diffs
}

fn run_bin(bin: &str, args: &[&str], stdin_bytes: &[u8]) -> (Option<i32>, Vec<u8>, Vec<u8>) {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn binary");
    if !stdin_bytes.is_empty() {
        let _ = child.stdin.as_mut().unwrap().write_all(stdin_bytes);
    }
    let out = child.wait_with_output().expect("wait output");
    (out.status.code(), out.stdout, out.stderr)
}

fn oracle_extract_full184(oracle: &str, diff: &str, fs_str: &str) -> ([i16; VALENCE_FULL_DIM], u8) {
    let (code, stdout, stderr) = run_bin(
        oracle,
        &["extract-diff", "--full184", "--featureset", fs_str],
        diff.as_bytes(),
    );
    assert_eq!(
        code,
        Some(0),
        "oracle extract-diff failed: {}",
        String::from_utf8_lossy(&stderr)
    );
    let s = String::from_utf8(stdout).expect("oracle utf8");
    let tf_key = "\"truncated_flags\":";
    let tf_pos = s.find(tf_key).expect("truncated_flags") + tf_key.len();
    let tf_end = s[tf_pos..].find(',').unwrap() + tf_pos;
    let tf = s[tf_pos..tf_end].parse::<u8>().unwrap();

    let f_key = "\"features_q10\":[";
    let f_pos = s.find(f_key).expect("features_q10") + f_key.len();
    let f_end = s[f_pos..].find(']').unwrap() + f_pos;
    let vals: Vec<i16> = s[f_pos..f_end]
        .split(',')
        .map(|tok| tok.parse::<i16>().unwrap())
        .collect();
    assert_eq!(vals.len(), VALENCE_FULL_DIM);
    let mut arr = [0i16; VALENCE_FULL_DIM];
    arr.copy_from_slice(&vals);
    (arr, tf)
}

fn assert_oracle_full184_eq(diff: &str, fs: FeatureSet, label: &str) {
    let Some(oracle) = oracle_bin() else {
        return;
    };
    let ext = extract_full184_diff_with_featureset(diff, fs);
    let (ora_feats, ora_tf) = oracle_extract_full184(&oracle, diff, fs.as_str());
    assert_eq!(
        ext.truncated_flags, ora_tf,
        "{label} ({:?}) truncated_flags mismatch: got 0x{:02x} vs oracle 0x{:02x}",
        fs, ext.truncated_flags, ora_tf
    );
    for (i, &ora_val) in ora_feats.iter().enumerate().take(VALENCE_FULL_DIM) {
        assert_eq!(
            ext.features_q10[i], ora_val,
            "{label} ({:?}) slot {i} mismatch: got {} vs oracle {ora_val}",
            fs, ext.features_q10[i]
        );
    }
}

fn mask_elapsed_us(s: &str) -> String {
    let mut out = s.to_owned();
    for pat in ["\"elapsed_us\":", "elapsed_us="] {
        if let Some(pos) = out.find(pat) {
            let start = pos + pat.len();
            let end = out[start..]
                .find(|c: char| !c.is_ascii_digit())
                .map_or(out.len(), |r| start + r);
            out.replace_range(start..end, "0");
        }
    }
    out
}

#[test]
fn golden_v10_and_v11_exact_parity() {
    let (Some(corpus_path), Some(g10), Some(g11)) =
        (corpus_bin(), golden_v10_bin(), golden_v11_bin())
    else {
        return;
    };
    let diffs = load_corpus(&corpus_path);
    for (golden_path, fs, small_prof, nano_prof) in [
        (
            g10.as_str(),
            FeatureSet::V10,
            ValenceProfile::Small,
            ValenceProfile::Nano,
        ),
        (
            g11.as_str(),
            FeatureSet::V11,
            ValenceProfile::SmallV11,
            ValenceProfile::NanoV11,
        ),
    ] {
        let g = fs::read(golden_path).expect("read golden");
        let count = u32::from_le_bytes(g[0..4].try_into().unwrap()) as usize;
        assert_eq!(count, diffs.len());
        assert_eq!(g.len(), 4 + count * 460);

        let mut feat_mismatches = 0usize;
        for (idx, diff) in diffs.iter().enumerate() {
            let base = 4 + idx * 460;
            let text = String::from_utf8_lossy(diff);
            let ext = extract_full184_diff_with_featureset(&text, fs);
            for (slot, &got) in ext.features_q10.iter().enumerate() {
                let off = base + slot * 2;
                let want = i16::from_le_bytes([g[off], g[off + 1]]);
                if got != want {
                    feat_mismatches += 1;
                    assert_eq!(got, want, "golden {fs:?} record {idx} slot {slot} mismatch");
                }
            }
            let want_trunc = u32::from_le_bytes(g[base + 368..base + 372].try_into().unwrap());
            let want_files = u32::from_le_bytes(g[base + 372..base + 376].try_into().unwrap());
            let want_hunks = u32::from_le_bytes(g[base + 376..base + 380].try_into().unwrap());

            let reps = [
                score_unified_diff_with_options(
                    diff,
                    small_prof,
                    DEFAULT_WARN_THRESHOLD_BPS,
                    CalibMode::Step,
                )
                .unwrap(),
                score_unified_diff_with_options(
                    diff,
                    small_prof,
                    DEFAULT_WARN_THRESHOLD_BPS,
                    CalibMode::Interp,
                )
                .unwrap(),
                score_unified_diff_with_options(
                    diff,
                    nano_prof,
                    DEFAULT_WARN_THRESHOLD_BPS,
                    CalibMode::Step,
                )
                .unwrap(),
                score_unified_diff_with_options(
                    diff,
                    nano_prof,
                    DEFAULT_WARN_THRESHOLD_BPS,
                    CalibMode::Interp,
                )
                .unwrap(),
            ];
            assert_eq!(
                reps[0].truncation_flags, want_trunc,
                "{fs:?} rec {idx} trunc"
            );
            assert_eq!(reps[0].files_seen, want_files, "{fs:?} rec {idx} files");
            assert_eq!(reps[0].hunks_seen, want_hunks, "{fs:?} rec {idx} hunks");

            for (ri, rep) in reps.iter().enumerate() {
                let ro = base + 380 + ri * 20;
                let want_logit = i32::from_le_bytes(g[ro..ro + 4].try_into().unwrap());
                let want_mlp = i32::from_le_bytes(g[ro + 4..ro + 8].try_into().unwrap());
                let want_odt = i32::from_le_bytes(g[ro + 8..ro + 12].try_into().unwrap());
                let want_pq16 = u16::from_le_bytes(g[ro + 12..ro + 14].try_into().unwrap());
                let want_pbps = u16::from_le_bytes(g[ro + 14..ro + 16].try_into().unwrap());
                let want_tsat = g[ro + 16] != 0;
                let want_band = match g[ro + 17] {
                    0 => RiskBand::Low,
                    1 => RiskBand::Uncertain,
                    2 => RiskBand::High,
                    other => panic!("unexpected band {other}"),
                };
                let want_esc = g[ro + 18] != 0;
                assert_eq!(rep.logit_q16, want_logit, "{fs:?} rec {idx} rep {ri} logit");
                assert_eq!(rep.mlp_q16, want_mlp, "{fs:?} rec {idx} rep {ri} mlp");
                assert_eq!(rep.odt_q16, want_odt, "{fs:?} rec {idx} rep {ri} odt");
                assert_eq!(
                    rep.prob_q16, want_pq16,
                    "{fs:?} rec {idx} rep {ri} prob_q16"
                );
                assert_eq!(
                    rep.prob_bps, want_pbps,
                    "{fs:?} rec {idx} rep {ri} prob_bps"
                );
                assert_eq!(
                    rep.tail_saturated, want_tsat,
                    "{fs:?} rec {idx} rep {ri} tail_sat"
                );
                assert_eq!(rep.band, want_band, "{fs:?} rec {idx} rep {ri} band");
                assert_eq!(
                    rep.recommend_escalate, want_esc,
                    "{fs:?} rec {idx} rep {ri} escalate"
                );
            }
        }
        assert_eq!(feat_mismatches, 0);
    }
}

fn gen_fuzz_diff(rng: &mut Rng) -> String {
    const FRAGS: &[&str] = &[
        "diff --git a/src/A.java b/src/A.java\n",
        "diff --git a/src/lib.rs b/src/lib.rs\n",
        "diff --git a/app/main.py b/app/main.py\n",
        "diff --git \"a/dir b/x\\303\\251.go\" \"b/dir b/x\\303\\251.go\"\n",
        "new file mode 100644\n",
        "--- a/src/A.java\n",
        "+++ b/src/A.java\n",
        "@@ -1,3 +1,4 @@\n",
        "@@ -0,0 +1 @@\n",
        "@@ bad header @@\n",
        "+if (x != null) { foo(a, \"b,c\", 'd'); }\n",
        "-pub fn run<'a>(x: &'a str) -> Result<(), E> { bar()?; }\n",
        "+def f(x=None):\n",
        "-except Exception:\n",
        "+    pass\n",
        " \tctx_line = arr[0];\n",
        "été\n",
        "\u{FFFD}bad_utf8_start\n",
        "日本語_line\n",
        "+++ fake header inside hunk\n",
        "--- fake header inside hunk\n",
        "+catch (Exception e) {}\n",
        "+((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((a))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))))\n",
        "+foo(\"unterminated\n",
        "-x := deferFunc(a, b)\r\n",
        "+x = y?.z ?? null;\r\n",
        "\n",
    ];
    let n_lines = 1 + rng.gen_range(16);
    let mut s = String::with_capacity(n_lines * 32);
    for _ in 0..n_lines {
        s.push_str(FRAGS[rng.gen_range(FRAGS.len())]);
    }
    s
}

#[test]
fn t1_panic_freedom_grammar_fuzz() {
    let iters: usize = std::env::var("VALENCE_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5_000);
    let mut rng = Rng::new(0x5EED_F00D_1234_5678);
    for _ in 0..iters {
        let diff = gen_fuzz_diff(&mut rng);
        let _ = extract_full184_diff_with_featureset(&diff, FeatureSet::V10);
        let _ = extract_full184_diff_with_featureset(&diff, FeatureSet::V11);
    }
}

#[test]
fn t2_p0_crash_repro_and_metamorphic_parity() {
    let p0_46 = "diff --git a/a.java b/a.java\n@@ -1 +1 @@\n-a\n+b\nété\n";
    let p0_meta = "diff --git a/a.java b/a.java\n@@ -1 +1 @@\n-a\n+b\nxxté\n";
    assert_eq!(p0_46.len(), p0_meta.len());
    for fs in [FeatureSet::V10, FeatureSet::V11] {
        let got = extract_full184_diff_with_featureset(p0_46, fs);
        if let Some(oracle) = oracle_bin() {
            let (ora_f, ora_tf) = oracle_extract_full184(&oracle, p0_meta, fs.as_str());
            assert_eq!(got.features_q10, ora_f);
            assert_eq!(got.truncated_flags, ora_tf);
        }
    }

    // Raw invalid UTF-8 byte on hunk line start -> lossy U+FFFD (3 UTF-8 bytes)
    let raw_bad = b"diff --git a/a.java b/a.java\n@@ -1 +1 @@\n-a\n+b\n\xffabc\n";
    let rep = score_unified_diff_with_options(
        raw_bad,
        ValenceProfile::Small,
        DEFAULT_WARN_THRESHOLD_BPS,
        CalibMode::Step,
    )
    .expect("no panic on invalid utf8 hunk line");
    assert_eq!(rep.files_seen, 1);

    // Non-ASCII hunk line start exceeding 4096 bytes after first byte must set TRUNC_LINE_BYTES.
    let mut long_p0 = String::from("diff --git a/a.java b/a.java\n@@ -1 +1 @@\n-a\n+b\né");
    long_p0.push_str(&"z".repeat(4096));
    long_p0.push('\n');
    let mut long_meta = String::from("diff --git a/a.java b/a.java\n@@ -1 +1 @@\n-a\n+b\nxx");
    long_meta.push_str(&"z".repeat(4096));
    long_meta.push('\n');
    assert_eq!(long_p0.len(), long_meta.len());
    let got_long = extract_full184_diff_with_featureset(&long_p0, FeatureSet::V10);
    assert_ne!(got_long.truncated_flags & TRUNC_LINE_BYTES, 0);
    if let Some(oracle) = oracle_bin() {
        let (ora_f, ora_tf) = oracle_extract_full184(&oracle, &long_meta, "v10");
        assert_eq!(got_long.features_q10, ora_f);
        assert_eq!(got_long.truncated_flags, ora_tf);
    }
}

#[test]
fn t3_crlf_parity_and_non_s4_invariance() {
    let lf = "\
diff --git a/src/Worker.java b/src/Worker.java
@@ -1,4 +1,5 @@
 public class Worker {
-    int oldVal = compute(a, b);
+    if (oldVal != null) {
+        int newVal = compute(a, b, c);
+    }
 }
";
    let crlf = lf.replace('\n', "\r\n");
    for fs in [FeatureSet::V10, FeatureSet::V11] {
        assert_oracle_full184_eq(&crlf, fs, "t3_crlf");
        let a = extract_full184_diff_with_featureset(lf, fs);
        let b = extract_full184_diff_with_featureset(&crlf, fs);
        assert_eq!(&a.features_q10[0..28], &b.features_q10[0..28]);
        assert_eq!(&a.features_q10[56..88], &b.features_q10[56..88]);
        assert_eq!(&a.features_q10[152..184], &b.features_q10[152..184]);
    }
}

#[test]
fn t4_line_length_boundaries_parity() {
    for len in [4096usize, 4097, 4098, 4200] {
        let body = format!("int x = {};", "a".repeat(len.saturating_sub(10)));
        let diff =
            format!("diff --git a/src/A.java b/src/A.java\n@@ -1 +1 @@\n-int y = 0;\n+{body}\n");
        assert_oracle_full184_eq(&diff, FeatureSet::V10, &format!("t4_len_{len}"));
        assert_oracle_full184_eq(&diff, FeatureSet::V11, &format!("t4_len_{len}"));
    }
}

#[test]
fn t5_total_lines_caps_parity() {
    for n in [
        MAX_TOTAL_SCAN_LINES as usize,
        MAX_TOTAL_SCAN_LINES as usize + 1,
        131_073,
    ] {
        let mut diff = String::with_capacity(n * 6 + 64);
        diff.push_str("diff --git a/src/A.java b/src/A.java\n@@ -1,1 +1,1 @@\n+int a = 1;\n");
        for _ in 0..n {
            diff.push_str(" ctx\n");
        }
        assert_oracle_full184_eq(&diff, FeatureSet::V10, &format!("t5_lines_{n}"));
        let ext = extract_full184_diff_with_featureset(&diff, FeatureSet::V10);
        assert_ne!(ext.truncated_flags & TRUNC_TOTAL_LINES, 0);
    }
}

#[test]
fn t6_s4_4000_line_silent_stop_parity() {
    let mut base = String::from("diff --git a/src/A.java b/src/A.java\n@@ -1,3000 +1,4500 @@\n");
    for _ in 0..3000 {
        base.push_str(" keep();\n");
    }
    for i in 0..1000 {
        base.push_str(&format!("+int v{i} = {i};\n"));
    }
    let mut v1 = base.clone();
    let mut v2 = base;
    for i in 0..500 {
        v1.push_str(&format!("+alpha_{i}();\n"));
        v2.push_str(&format!("+if (beta_{i} != null) throw new Exception();\n"));
    }
    let e1 = extract_full184_diff_with_featureset(&v1, FeatureSet::V10);
    let e2 = extract_full184_diff_with_featureset(&v2, FeatureSet::V10);
    assert_eq!(&e1.features_q10[28..56], &e2.features_q10[28..56]);
    assert_eq!(&e1.features_q10[88..152], &e2.features_q10[88..152]);
    assert_oracle_full184_eq(&v1, FeatureSet::V10, "t6_v1");
}

#[test]
fn t7_long_quoted_paths_and_over_4096_header_parity() {
    let dir = "dir_with_space_b/".repeat(1200);
    let path = format!("{dir}Worker.java");
    assert!(path.len() > 16_384);
    let quoted_diff = format!(
        "diff --git \"a/{path}\" \"b/{path}\"\n@@ -1 +1 @@\n-int x = foo(a);\n+int x = foo(a, b);\n"
    );
    assert_oracle_full184_eq(&quoted_diff, FeatureSet::V10, "t7_16k_quoted");

    let long_unquoted = format!("src/{}/Worker.java", "sub".repeat(1500));
    assert!(long_unquoted.len() > MAX_LINE_BYTES);
    let hdr_diff = format!(
        "diff --git a/{long_unquoted} b/{long_unquoted}\n@@ -1 +1 @@\n-int x = foo(a);\n+int x = foo(a, b);\n"
    );
    assert_oracle_full184_eq(&hdr_diff, FeatureSet::V10, "t7_over_4096_hdr");
}

#[test]
fn t8_two_mib_utf8_cut_boundaries_parity() {
    for (ch, ch_bytes) in [('é', 2usize), ('中', 3), ('🦀', 4)] {
        for offset in 0..ch_bytes {
            let mut buf = Vec::with_capacity(MAX_GUARD_STDIN_BYTES + 64);
            buf.extend_from_slice(b"diff --git a/src/A.java b/src/A.java\n@@ -1 +1 @@\n+");
            let target = MAX_GUARD_STDIN_BYTES - offset;
            while buf.len() + 1 < target {
                buf.push(b'a');
            }
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            buf.extend_from_slice(s.as_bytes());
            buf.extend_from_slice(b"tail_after_2mib\n");
            assert!(buf.len() > MAX_GUARD_STDIN_BYTES);

            let rep = score_unified_diff_with_options(
                &buf,
                ValenceProfile::Small,
                DEFAULT_WARN_THRESHOLD_BPS,
                CalibMode::Step,
            )
            .expect("score 2mib");
            assert_ne!(rep.truncation_flags & u32::from(TRUNC_DIFF_BYTES), 0);

            if let Some(oracle) = oracle_bin() {
                let (c_new, out_new, _) = run_bin(valence_bin(), &["score", "--json"], &buf);
                let (c_ora, out_ora, _) = run_bin(&oracle, &["score", "--json"], &buf);
                assert_eq!(c_new, c_ora);
                assert_eq!(
                    mask_elapsed_us(&String::from_utf8_lossy(&out_new)),
                    mask_elapsed_us(&String::from_utf8_lossy(&out_ora))
                );
            }
        }
    }
}

#[test]
fn t9_invalid_utf8_contract_parity() {
    let bad = b"diff --git a/src/A.java b/src/A.java\n@@ -1 +1 @@\n+int x = 1;\n+\xffbad\n";
    let (c_score, _, _) = run_bin(valence_bin(), &["score"], bad);
    assert_eq!(c_score, Some(0));

    let (c_ext, _, err_ext) = run_bin(valence_bin(), &["extract-diff"], bad);
    assert_eq!(c_ext, Some(2));
    if let Some(oracle) = oracle_bin() {
        let (oc_ext, _, oerr_ext) = run_bin(&oracle, &["extract-diff"], bad);
        assert_eq!(c_ext, oc_ext);
        assert_eq!(err_ext, oerr_ext);
    }
}

#[test]
fn t10_cap_order_synthetic_overflows_parity() {
    // 1. >48 prod files and >32 graph files
    let mut many_files = String::new();
    for i in 0..(MAX_PROD_FILES_TRACKED + 5) {
        many_files.push_str(&format!(
            "diff --git a/src/F{i}.java b/src/F{i}.java\n@@ -1 +1 @@\n-old_{i}(x);\n+new_{i}(x, y);\n"
        ));
    }
    let ef = extract_full184_diff_with_featureset(&many_files, FeatureSet::V10);
    assert_ne!(ef.truncated_flags & TRUNC_PROD_FILES, 0);
    assert_oracle_full184_eq(&many_files, FeatureSet::V10, "t10_many_files");
    assert_oracle_full184_eq(&many_files, FeatureSet::V11, "t10_many_files_v11");

    // 2. Overflow MAX_DISTINCT_KEYS across bond sets, s4 dedup_sorted, push_prod_file slow path,
    //    g4 sets, code_sw, path_sw, and hunk-call maps.
    let mut huge_keys = String::with_capacity(1_500_000);
    let mut id_counter = 0usize;
    for f in 0..3 {
        huge_keys.push_str(&format!(
            "diff --git a/src/Big{f}.java b/src/Big{f}.java\n@@ -1,400 +1,400 @@\n"
        ));
        for _ in 0..380 {
            huge_keys.push('+');
            for k in 0..18 {
                if k > 0 {
                    huge_keys.push(' ');
                }
                huge_keys.push_str(&format!("id_{id_counter}(a)"));
                id_counter += 1;
            }
            huge_keys.push('\n');
        }
    }
    assert!(id_counter > MAX_DISTINCT_KEYS);
    let ek = extract_full184_diff_with_featureset(&huge_keys, FeatureSet::V10);
    assert_ne!(ek.truncated_flags & TRUNC_DISTINCT_KEYS, 0);
    assert_oracle_full184_eq(&huge_keys, FeatureSet::V10, "t10_distinct_keys_v10");
    assert_oracle_full184_eq(&huge_keys, FeatureSet::V11, "t10_distinct_keys_v11");
}

#[test]
fn t12_polyglot_classifier_matrix() {
    let exts = [
        "java", "rs", "py", "pyi", "go", "ts", "tsx", "js", "jsx", "mjs", "cjs", "c", "cc", "cpp",
        "cxx", "h", "hpp", "hxx", "md", "yaml",
    ];
    let patterns = [
        "src/foo",
        "test/foo",
        "tests/foo",
        "__tests__/foo",
        "benches/foo",
        "src/TestFoo",
        "src/FooTest",
        "src/FooTests",
        "src/FooIT",
        "src/FooTestCase",
        "src/test_foo",
        "src/foo_test",
        "src/foo.spec",
        "src/conftest",
    ];
    for ext in exts {
        for pat in patterns {
            let path = format!("{pat}.{ext}");
            let (i10, e10) = classify_file(&path, FeatureSet::V10);
            let (i11, e11) = classify_file(&path, FeatureSet::V11);
            assert_eq!(e10, ext);
            assert_eq!(e11, ext);
            if ext == "java" {
                assert_eq!(i10, i11, "java invariance for {path}");
            } else if ext == "md" {
                assert_eq!(i10.role, FileRole::Doc);
                assert_eq!(i11.role, FileRole::Doc);
            } else if ext == "yaml" {
                assert_eq!(i10.role, FileRole::Config);
                assert_eq!(i11.role, FileRole::Config);
            } else {
                assert_eq!(i10.role, FileRole::OtherCode);
                assert!(i11.is_source);
            }
        }
    }
}

#[test]
fn t13_per_language_samples_all_models_parity() {
    let samples = [
        (
            "java",
            "diff --git a/src/Svc.java b/src/Svc.java\n@@ -1,4 +1,5 @@\n public class Svc {\n-  void f(int a) { x.close(); }\n+  void f(int a, int b) { if (a != null) lock.lock(); }\n }\n",
        ),
        (
            "go",
            "diff --git a/pkg/srv.go b/pkg/srv.go\n@@ -1,4 +1,5 @@\n func run(x int) {\n-  v := get(x)\n+  defer cleanup()\n+  v := get(x, 1)\n }\n",
        ),
        (
            "ccpp",
            "diff --git a/src/net.c b/src/net.c\n@@ -1,4 +1,5 @@\n+#include <stdlib.h>\n int init(void *p) {\n-  free(p);\n+  if (p == NULL) return -1;\n }\n",
        ),
        (
            "rust",
            "diff --git a/src/eng.rs b/src/eng.rs\n@@ -1,4 +1,5 @@\n pub fn go<'a>(s: &'a str) -> Result<(), E> {\n-  step(s)\n+  let v = step(s, 1)?;\n+  match v { Ok(x) => Ok(x), Err(e) => Err(e) }\n }\n",
        ),
        (
            "python",
            "diff --git a/app/mod.py b/app/mod.py\n@@ -1,4 +1,5 @@\n def run(x):\n-  # old comment\n+  try:\n+    work(x, 2)\n+  except Exception:\n+    pass\n",
        ),
        (
            "tsjs",
            "diff --git a/src/ui.ts b/src/ui.ts\n@@ -1,4 +1,5 @@\n export function render(a: any) {\n-  return `hello ${a}`;\n+  return a?.name ?? `fallback`;\n }\n",
        ),
    ];
    for (name, diff) in samples {
        assert_oracle_full184_eq(diff, FeatureSet::V10, name);
        assert_oracle_full184_eq(diff, FeatureSet::V11, name);
        if let Some(oracle) = oracle_bin() {
            for model in ["small", "nano", "small-v11", "nano-v11"] {
                for calib in ["step", "interp"] {
                    let args = ["score", "--json", "--model", model, "--calib", calib];
                    let (cn, on, _) = run_bin(valence_bin(), &args, diff.as_bytes());
                    let (co, oo, _) = run_bin(&oracle, &args, diff.as_bytes());
                    assert_eq!(cn, co, "{name} {model} {calib} exit");
                    assert_eq!(
                        mask_elapsed_us(&String::from_utf8_lossy(&on)),
                        mask_elapsed_us(&String::from_utf8_lossy(&oo)),
                        "{name} {model} {calib} json"
                    );
                }
            }
        }
    }
}

#[test]
fn t14_model_codec_mutation_fuzz_and_roundtrip() {
    for prof in [
        ValenceProfile::Small,
        ValenceProfile::Nano,
        ValenceProfile::SmallV11,
        ValenceProfile::NanoV11,
    ] {
        let raw = embedded_weight_bytes(prof);
        let decoded = decode_model(raw).expect("decode embedded");
        assert_eq!(encode_model(&decoded), raw);
    }

    let mut rng = Rng::new(0xC0DE_C0DE_5555_AAAA);
    let base = embedded_weight_bytes(ValenceProfile::Nano);
    for _ in 0..2_000 {
        let mut buf = base.to_vec();
        let n_mut = 1 + rng.gen_range(6);
        for _ in 0..n_mut {
            let idx = rng.gen_range(buf.len());
            buf[idx] ^= (rng.next_u64() & 0xFF) as u8;
        }
        if rng.gen_range(4) == 0 {
            let cut = rng.gen_range(buf.len());
            buf.truncate(cut);
        }
        let _ = decode_model(&buf);
    }
    let mut hdr = vec![0u8; 64];
    hdr[0..8].copy_from_slice(&VALENCE1_MAGIC);
    hdr[8..12].copy_from_slice(&VALENCE1_VERSION.to_le_bytes());
    assert!(decode_model(&hdr).is_err());
}

#[test]
fn t18_cli_argv_matrix_parity() {
    let Some(oracle) = oracle_bin() else {
        return;
    };
    let tiny = b"diff --git a/src/lib.rs b/src/lib.rs\n@@ -1 +1 @@\n-let a = 1;\n+let a = 2;\n";
    let cases: &[&[&str]] = &[
        &["--version"],
        &["score"],
        &["score", "-"],
        &["score", "--json", "--model", "small", "--calib", "interp"],
        &[
            "score",
            "--model",
            "nano-v11",
            "--warn-threshold",
            "0.0",
            "--fail-on-high",
        ],
        &["score", "--unknown-flag"],
        &["score", "--model"],
        &["score", "--calib", "invalid"],
        &["score", "a.diff", "b.diff"],
        &["extract-diff"],
        &["extract-diff", "--full184", "--featureset", "v11"],
        &["inspect", "weights/valence_small_zv_fulldev9.valence1"],
        &["inspect"],
    ];
    for args in cases {
        let (cn, on, en) = run_bin(valence_bin(), args, tiny);
        let (co, oo, eo) = run_bin(&oracle, args, tiny);
        assert_eq!(cn, co, "argv {args:?} exit code");
        assert_eq!(
            mask_elapsed_us(&String::from_utf8_lossy(&on)),
            mask_elapsed_us(&String::from_utf8_lossy(&oo)),
            "argv {args:?} stdout"
        );
        assert_eq!(en, eo, "argv {args:?} stderr");
    }
}

#[test]
fn t19_history_regressions_lifetimes_and_git_paths() {
    // H1: Rust lifetimes inside call/fn signatures
    let h1 = "\
diff --git a/src/lt.rs b/src/lt.rs
@@ -1,3 +1,3 @@
-pub fn f<'a, 'b>(x: &'a str, y: &'b [u8]) -> &'a str { call(x, y) }
+pub fn f<'a, 'b>(x: &'a str, y: &'b [u8], z: usize) -> &'a str { call(x, y, z) }
";
    assert_oracle_full184_eq(h1, FeatureSet::V11, "t19_h1_lifetimes");

    // H2: git path parsing with spaces, quotes, Unicode, and embedded " b/"
    for path in [
        "src/plain.rs",
        "dir with spaces/file.java",
        "weird b/path/file.rs",
        "unicode/café.go",
    ] {
        let hdr_plain = format!("diff --git a/{path} b/{path}");
        assert_eq!(parse_git_b_path(&hdr_plain), path);
        let hdr_quoted = format!("diff --git \"a/{path}\" \"b/{path}\"");
        assert_eq!(parse_git_b_path(&hdr_quoted), path);
    }

    // Verify FNV hash utility sanity used for R6 flood testing
    assert_ne!(fnv64_mix(b"abc"), fnv64_mix(b"abd"));
}

#[test]
fn t14_exhaustive_triage_zero_false_decisions_and_honest_not_high() {
    let Some(corpus_path) = corpus_bin() else {
        return;
    };
    let corpus = load_corpus(&corpus_path);
    let profiles = [
        ValenceProfile::Small,
        ValenceProfile::Nano,
        ValenceProfile::SmallV11,
        ValenceProfile::NanoV11,
    ];
    let calibs = [CalibMode::Step, CalibMode::Interp];
    let thresholds = [3_500u16, 6_500, 8_500];

    let mut ws = Workspace::new();
    let mut feats_v10 = Vec::with_capacity(corpus.len());
    let mut feats_v11 = Vec::with_capacity(corpus.len());
    for diff in &corpus {
        let s = String::from_utf8_lossy(diff);
        feats_v10.push(extract_full184_q10_with(&mut ws, s.as_ref(), FeatureSet::V10).0);
        feats_v11.push(extract_full184_q10_with(&mut ws, s.as_ref(), FeatureSet::V11).0);
    }

    let mut not_high_idx = None;
    let mut saw_early_exit = false;
    for profile in profiles {
        let model = embedded_model(profile).expect("embedded model");
        let feats = if profile.feature_set() == FeatureSet::V10 {
            &feats_v10
        } else {
            &feats_v11
        };
        for calib in calibs {
            for (idx, x) in feats.iter().enumerate() {
                let exact = score_features_q10_with_calib(model, x, &[], calib).expect("score");
                let exact_bps = prob_q16_to_bps(exact.prob_u16);
                for &thr in &thresholds {
                    let tb = triage_features_q10(model, x, &[], calib, TriageMode::Band(thr))
                        .expect("triage band");
                    let exp_band = match classify_band(exact_bps, thr) {
                        RiskBand::Low => TriageBand::Low,
                        RiskBand::Uncertain => TriageBand::Uncertain,
                        RiskBand::High => TriageBand::High,
                    };
                    assert_eq!(
                        tb.band, exp_band,
                        "Band mismatch profile={profile:?} calib={calib:?} thr={thr} rec={idx}"
                    );
                    assert_eq!(tb.is_high, exp_band == TriageBand::High);
                    if let Some(b) = tb.buggy_decision {
                        assert_eq!(
                            b, exact.buggy_decision,
                            "Band buggy_decision lie profile={profile:?} calib={calib:?} thr={thr} rec={idx}"
                        );
                    }

                    let tf = triage_features_q10(model, x, &[], calib, TriageMode::FailOnHigh(thr))
                        .expect("triage fail-on-high");
                    assert_eq!(
                        tf.is_high,
                        exact_bps >= thr.min(10_000),
                        "FailOnHigh mismatch profile={profile:?} calib={calib:?} thr={thr} rec={idx}"
                    );
                    if let Some(b) = tf.buggy_decision {
                        assert_eq!(
                            b, exact.buggy_decision,
                            "FailOnHigh buggy_decision lie profile={profile:?} calib={calib:?} thr={thr} rec={idx}"
                        );
                    }
                    if tf.band == TriageBand::Low {
                        assert!(
                            exact_bps < valence::low_band_threshold_bps(thr),
                            "FailOnHigh emitted Low on non-Low commit: bps={exact_bps} thr={thr}"
                        );
                    }
                    if tf.band == TriageBand::NotHigh {
                        assert!(exact_bps < thr.min(10_000));
                        if profile == ValenceProfile::Small
                            && calib == CalibMode::Step
                            && thr == 6_500
                        {
                            not_high_idx.get_or_insert(idx);
                        }
                    }
                    if tf.trees_evaluated < tf.trees_total {
                        saw_early_exit = true;
                    }
                }
                let t50 = triage_features_q10(model, x, &[], calib, TriageMode::Buggy50)
                    .expect("triage buggy50");
                assert_eq!(
                    t50.buggy_decision,
                    Some(exact.buggy_decision),
                    "Buggy50 mismatch profile={profile:?} calib={calib:?} rec={idx}"
                );
            }
        }
    }
    assert!(
        saw_early_exit,
        "expected branch-and-bound early exits on corpus"
    );
    let nh_idx = not_high_idx.expect("expected honest `not_high` band on uncertain commit");

    let (code, out, err) = run_bin(
        valence_bin(),
        &[
            "triage",
            "--mode",
            "fail-on-high",
            "--warn-threshold",
            "0.65",
            "--json",
        ],
        &corpus[nh_idx],
    );
    assert_eq!(code, Some(0), "stderr: {}", String::from_utf8_lossy(&err));
    let js = String::from_utf8_lossy(&out);
    assert!(js.contains("\"schema\":\"valence.triage.v1\""), "got: {js}");
    assert!(
        js.contains("\"band\":\"not_high\""),
        "expected honest not_high, got: {js}"
    );
}

#[test]
fn t15_batch_single_vs_14_threads_byte_identical() {
    let Some(corpus_path) = corpus_bin() else {
        return;
    };
    let pid = std::process::id();
    let tmp1 = std::env::temp_dir().join(format!("valence_t15_{pid}_1t.bin"));
    let tmp14 = std::env::temp_dir().join(format!("valence_t15_{pid}_14t.bin"));
    for extra in [&[][..], &["--triage", "--mode", "fail-on-high"][..]] {
        let t1s = tmp1.to_string_lossy().into_owned();
        let t14s = tmp14.to_string_lossy().into_owned();
        let mut a1 = vec![
            "batch",
            corpus_path.as_str(),
            "--threads",
            "1",
            "--out",
            &t1s,
        ];
        a1.extend_from_slice(extra);
        let mut a14 = vec![
            "batch",
            corpus_path.as_str(),
            "--threads",
            "14",
            "--out",
            &t14s,
        ];
        a14.extend_from_slice(extra);

        let (c1, o1, e1) = run_bin(valence_bin(), &a1, b"");
        let (c14, o14, e14) = run_bin(valence_bin(), &a14, b"");
        assert_eq!(c1, Some(0), "1T failed: {}", String::from_utf8_lossy(&e1));
        assert_eq!(
            c14,
            Some(0),
            "14T failed: {}",
            String::from_utf8_lossy(&e14)
        );

        let b1 = fs::read(&tmp1).expect("read 1T out");
        let b14 = fs::read(&tmp14).expect("read 14T out");
        assert_eq!(
            b1, b14,
            "1T vs 14T binary output mismatch for extra={extra:?}"
        );

        let s1 = String::from_utf8_lossy(&o1);
        let s14 = String::from_utf8_lossy(&o14);
        let f1 = s1.split("fnv64=").nth(1).unwrap_or("").trim();
        let f14 = s14.split("fnv64=").nth(1).unwrap_or("").trim();
        assert_eq!(f1, f14, "1T vs 14T fnv64 mismatch: {s1} vs {s14}");
    }
    let _ = fs::remove_file(&tmp1);
    let _ = fs::remove_file(&tmp14);
}

#[test]
fn r6_hash_flood_dos_resistance_and_determinism() {
    let mut flood_ids = Vec::with_capacity(2_000);
    let mut n = 0u64;
    while flood_ids.len() < 2_000 {
        let cand = format!("id_{n:08x}");
        if (fnv64_mix(cand.as_bytes()) & 0x7FF) == 0 {
            flood_ids.push(cand);
        }
        n += 1;
    }
    let benign_ids: Vec<String> = (0..2_000).map(|i| format!("id_{i:08x}")).collect();

    let build_diff = |ids: &[String]| -> String {
        let mut s = String::with_capacity(ids.len() * 24 + 128);
        s.push_str("diff --git a/src/Flood.java b/src/Flood.java\n");
        s.push_str(&format!("@@ -1,{} +1,{} @@\n", ids.len(), ids.len()));
        for id in ids {
            s.push_str(&format!("-int {id} = 1;\n"));
        }
        for id in ids {
            s.push_str(&format!("+int {id} = 2;\n"));
        }
        s
    };
    let flood_diff = build_diff(&flood_ids);
    let benign_diff = build_diff(&benign_ids);

    let mut ws = Workspace::new();
    let _ = score_with(
        &mut ws,
        benign_diff.as_bytes(),
        ValenceProfile::Small,
        6_500,
        CalibMode::Step,
    )
    .expect("warmup");

    let t_b = std::time::Instant::now();
    for _ in 0..20 {
        let _ = score_with(
            &mut ws,
            benign_diff.as_bytes(),
            ValenceProfile::Small,
            6_500,
            CalibMode::Step,
        )
        .expect("benign");
    }
    let dt_b = t_b.elapsed().as_nanos().max(1);

    let t_f = std::time::Instant::now();
    for _ in 0..20 {
        let _ = score_with(
            &mut ws,
            flood_diff.as_bytes(),
            ValenceProfile::Small,
            6_500,
            CalibMode::Step,
        )
        .expect("flood");
    }
    let dt_f = t_f.elapsed().as_nanos().max(1);

    let ratio = (dt_f as f64) / (dt_b as f64);
    assert!(
        ratio <= 1.5,
        "R6 hash-flood DoS regression: flood/benign ratio = {ratio:.2}x (flood={dt_f}ns, benign={dt_b}ns)"
    );

    let mut ws2 = Workspace::new();
    let f1 = extract_full184_q10_with(&mut ws, &flood_diff, FeatureSet::V10);
    let f2 = extract_full184_q10_with(&mut ws2, &flood_diff, FeatureSet::V10);
    assert_eq!(f1, f2);
}

#[test]
#[allow(clippy::too_many_lines)]
fn t20_audit_regressions_thresholds_wide_mlp_cli_wire_names_and_trunc() {
    use valence::{
        ActMode, CalibLut256, FusionQ16, MlpI8, MlpLayerI8, ValenceError, ValenceModel,
        extract_full184_diff, extract_valence_diff, score_features_q10,
    };
    // 1. Symmetric low/uncertain/high threshold parity + >10000 clamping + ranking_key
    for &h_raw in &[
        0u16, 500, 1_500, 3_500, 5_000, 6_500, 7_500, 8_500, 10_000, 12_000,
    ] {
        let h = h_raw.min(10_000);
        let lo = if h > 5_000 {
            10_000 - h
        } else {
            h.saturating_sub(1_500)
        };
        assert_eq!(valence::low_band_threshold_bps(h_raw), lo);
        for bps in (0..=10_000u16).step_by(250) {
            let exp = if bps >= h {
                RiskBand::High
            } else if bps < lo {
                RiskBand::Low
            } else {
                RiskBand::Uncertain
            };
            assert_eq!(classify_band(bps, h_raw), exp, "bps={bps} h_raw={h_raw}");
        }
    }
    // Concrete README repro: h=7500 -> low=2500, prob=3000 must be Uncertain (not Low)
    assert_eq!(classify_band(3_000, 7_500), RiskBand::Uncertain);
    assert_eq!(classify_band(2_499, 7_500), RiskBand::Low);

    let rep = valence::score_unified_diff_with_threshold(
        b"diff --git a/a.rs b/a.rs\n@@ -1,1 +1,1 @@\n-let a = 1;\n+let a = 2;\n",
        ValenceProfile::Small,
        7_500,
    )
    .expect("score_unified_diff_with_threshold");
    assert_eq!(rep.ranking_key(), (rep.logit_q16, rep.prob_q16));

    // 2. Valid >512-feature MLP model (in_dim = 600 <= MAX_FEATURES = 1024) must not panic
    let n_feat = 600u16;
    let l1 = MlpLayerI8::try_new(
        n_feat,
        8,
        ActMode::Relu,
        8,
        256,
        vec![1i8; usize::from(n_feat) * 8],
        vec![0i32; 8],
    )
    .expect("l1");
    let mlp = MlpI8::try_new(
        n_feat,
        vec![0i16; usize::from(n_feat)],
        vec![65_536i32; usize::from(n_feat)],
        vec![l1],
        vec![1i8; 8],
        0,
        65_536,
        8,
    )
    .expect("mlp600");
    let wide_model = ValenceModel::try_new(
        n_feat,
        FusionQ16::default(),
        Some(mlp),
        None,
        None,
        CalibLut256::linear_default(),
    )
    .expect("wide_model");
    let blob = encode_model(&wide_model);
    let dec = decode_model(&blob).expect("decode wide_model");
    let x600 = vec![1024i16; usize::from(n_feat)];
    let sc = score_features_q10(&dec, &x600, &[]).expect("score wide_model");
    let tr = triage_features_q10(&dec, &x600, &[], CalibMode::Step, TriageMode::Band(6_500))
        .expect("triage wide_model");
    assert_eq!(tr.buggy_decision, Some(sc.buggy_decision));

    // 3. InvalidActMode preserves actual invalid byte
    let mut bad_act = blob.clone();
    // Header(8+4+4+2+2=20) + Fusion(28) + Calib(8+512=520) = 568;
    // MLP hdr(2+1+1+4+4=12) + mu(600*2) + inv(600*4) = 3612; layer0 in_dim(2)+out_dim(2) -> act at 568+3612+4 = 4184
    bad_act[568 + 12 + usize::from(n_feat) * 6 + 4] = 0x42;
    assert_eq!(
        decode_model(&bad_act),
        Err(ValenceError::InvalidActMode(0x42))
    );

    // 4. --model accepts canonical wire names and rejects misspelled/uppercase ones
    for (raw, exp) in [
        ("small", Some(ValenceProfile::Small)),
        ("small_52kb", Some(ValenceProfile::Small)),
        ("nano", Some(ValenceProfile::Nano)),
        ("nano_8kb", Some(ValenceProfile::Nano)),
        ("small-v11", Some(ValenceProfile::SmallV11)),
        ("small_v11", Some(ValenceProfile::SmallV11)),
        ("small_v11_52kb", Some(ValenceProfile::SmallV11)),
        ("nano-v11", Some(ValenceProfile::NanoV11)),
        ("nano_v11", Some(ValenceProfile::NanoV11)),
        ("nano_v11_8kb", Some(ValenceProfile::NanoV11)),
        ("nano_7kb", None),
        ("SMALL", None),
    ] {
        assert_eq!(ValenceProfile::parse_cli(raw), exp, "parse_cli({raw})");
    }

    // 5. split_camel_lower handles >64 KiB identifiers without u16 overflow/panic
    let mut big_id = "x".repeat(65_530);
    big_id.push('_');
    big_id.push_str("TailWord");
    let mut parts = Vec::new();
    valence::split_camel_lower(&big_id, &mut parts);
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0].len(), 65_530);
    assert_eq!(parts[1], "tail");
    assert_eq!(parts[2], "word");

    // 6. >255 distinct camel segments on a single identifier inside a diff (TokCold u16 camel_len)
    let long_camel: String = (0..300usize)
        .map(|i| {
            format!(
                "X{}{}",
                (b'a' + ((i / 26) % 26) as u8) as char,
                (b'a' + (i % 26) as u8) as char
            )
        })
        .collect();
    let camel_diff = format!(
        "diff --git a/src/C.java b/src/C.java\n@@ -1,1 +1,1 @@\n-int x = 0;\n+int {long_camel} = 1;\n"
    );
    let ext = extract_valence_diff(&camel_diff);
    assert_eq!(ext.code_subwords.len(), 300);

    // 7. Path subword overflow sets TRUNC_DISTINCT_KEYS (0x10) identically in score_with & extract_full184
    let mut path_flood = String::with_capacity(600_000);
    for i in 0..16_500u32 {
        use std::fmt::Write as _;
        let _ = writeln!(
            path_flood,
            "diff --git a/d{i:05}/f{i:05}.java b/d{i:05}/f{i:05}.java"
        );
    }
    let full = extract_full184_diff(&path_flood);
    assert_ne!(full.truncated_flags & valence::TRUNC_DISTINCT_KEYS, 0);
    let mut ws_pf = Workspace::new();
    let sc_pf = score_with(
        &mut ws_pf,
        path_flood.as_bytes(),
        ValenceProfile::Small,
        6_500,
        CalibMode::Step,
    )
    .expect("score path flood");
    assert_ne!(
        sc_pf.truncation_flags & u32::from(valence::TRUNC_DISTINCT_KEYS),
        0,
        "score_with missed path-subword TRUNC_DISTINCT_KEYS"
    );

    // 8. CLI flag hardening: verify exact error messages with valid stdin payload
    let mut one_rec = Vec::new();
    let sample = b"diff --git a/a.rs b/a.rs\n@@ -1 +1 @@\n-x\n+y\n";
    one_rec.extend_from_slice(&(sample.len() as u32).to_le_bytes());
    one_rec.extend_from_slice(sample);
    let (c, _, e) = run_bin(valence_bin(), &["extract-diff", "a.diff", "-"], sample);
    assert_eq!(c, Some(2));
    assert!(
        String::from_utf8_lossy(&e).contains("unexpected extract-diff argument"),
        "stderr: {}",
        String::from_utf8_lossy(&e)
    );
    let (c, _, e) = run_bin(valence_bin(), &["features", "-", "-"], &one_rec);
    assert_eq!(c, Some(2));
    assert!(
        String::from_utf8_lossy(&e).contains("unknown features argument"),
        "stderr: {}",
        String::from_utf8_lossy(&e)
    );
    for bad_t in ["0", "999"] {
        let (c, _, e) = run_bin(valence_bin(), &["batch", "-", "--threads", bad_t], &one_rec);
        assert_eq!(c, Some(2));
        assert!(
            String::from_utf8_lossy(&e).contains("out of range 1..=256"),
            "stderr: {}",
            String::from_utf8_lossy(&e)
        );
    }
}
