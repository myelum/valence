#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::io::Write;
use std::process::{Command, Stdio};

fn valence_bin() -> &'static str {
    env!("CARGO_BIN_EXE_valence")
}

#[test]
fn cli_version_help_and_inspect() {
    let ver = Command::new(valence_bin())
        .arg("--version")
        .output()
        .expect("run --version");
    assert!(ver.status.success());
    let stdout = String::from_utf8(ver.stdout).expect("utf8");
    assert!(stdout.starts_with("valence 1.0.0"), "got: {stdout}");

    let help = Command::new(valence_bin())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("valence score"));

    let inspect = Command::new(valence_bin())
        .args(["inspect", "weights/valence_small_zv_fulldev9.valence1"])
        .output()
        .expect("run inspect");
    assert!(
        inspect.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let out = String::from_utf8(inspect.stdout).expect("utf8");
    assert!(out.contains("format=VALENCE1 bytes=52810"));
    assert!(out.contains("odt trees=512 depth=6"));
}

#[test]
fn cli_score_stdin_json_nano_and_fail_on_high() {
    let tiny_diff =
        b"diff --git a/src/lib.rs b/src/lib.rs\n@@ -1,1 +1,1 @@\n-let x = 1;\n+let x = 2;\n";

    let mut child = Command::new(valence_bin())
        .args(["score", "--json", "--model", "small"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn valence score");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(tiny_diff)
        .expect("write diff");
    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8(out.stdout).expect("utf8");
    assert!(
        json.contains("\"schema\":\"valence.risk.v1\""),
        "got: {json}"
    );
    assert!(json.contains("\"model\":\"small_52kb\""), "got: {json}");
    assert!(json.contains("\"band\":\"low\""), "got: {json}");

    // Nano with threshold 0.0 + --fail-on-high must exit with code 1.
    let mut child_hi = Command::new(valence_bin())
        .args([
            "score",
            "--model",
            "nano",
            "--warn-threshold",
            "0.0",
            "--fail-on-high",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn valence score nano");
    child_hi
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(tiny_diff)
        .expect("write diff");
    let out_hi = child_hi.wait_with_output().expect("wait");
    assert_eq!(out_hi.status.code(), Some(1));
    let line = String::from_utf8(out_hi.stdout).expect("utf8");
    assert!(line.contains("band=high"), "got: {line}");
    assert!(line.contains("model=nano_8kb"), "got: {line}");
    assert!(line.contains("calib=step"), "got: {line}");

    // Interp mode via --calib interp emits calib="interp" and tail_saturated boolean in JSON.
    let mut child_interp = Command::new(valence_bin())
        .args(["score", "--json", "--model", "small", "--calib", "interp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn valence score interp");
    child_interp
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(tiny_diff)
        .expect("write diff");
    let out_interp = child_interp.wait_with_output().expect("wait");
    assert!(out_interp.status.success());
    let json_interp = String::from_utf8(out_interp.stdout).expect("utf8");
    assert!(
        json_interp.contains("\"calib\":\"interp\""),
        "got: {json_interp}"
    );
    assert!(
        json_interp.contains("\"tail_saturated\":false"),
        "got: {json_interp}"
    );

    // Invalid --calib flag fails closed with exit code 2.
    let bad_cal = Command::new(valence_bin())
        .args(["score", "--calib", "bogus"])
        .output()
        .expect("run invalid --calib");
    assert_eq!(bad_cal.status.code(), Some(2));
}

#[test]
fn cli_features_streams_v10_and_v11_q10() {
    let tiny_diff =
        b"diff --git a/src/lib.rs b/src/lib.rs\n@@ -1,1 +1,1 @@\n-let x = 1;\n+let x = 2;\n";
    let mut framed = Vec::new();
    framed.extend_from_slice(&(tiny_diff.len() as u32).to_le_bytes());
    framed.extend_from_slice(tiny_diff);
    for fs in ["v10", "v11"] {
        let mut child_f = Command::new(valence_bin())
            .args(["features", "--featureset", fs, "--q10"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn valence features");
        child_f
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(&framed)
            .expect("write framed stream");
        let out_f = child_f.wait_with_output().expect("wait features");
        assert!(
            out_f.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out_f.stderr)
        );
        assert_eq!(out_f.stdout.len(), 184 * 2);
        let stderr = String::from_utf8_lossy(&out_f.stderr);
        assert!(stderr.contains(&format!("features rows=1 featureset={fs}")));
    }

    for (flag, wire) in [
        ("small-v11", "small_v11_52kb"),
        ("nano-v11", "nano_v11_8kb"),
    ] {
        let mut child_v11 = Command::new(valence_bin())
            .args(["score", "--json", "--model", flag, "--calib", "interp"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn valence score v11");
        child_v11
            .stdin
            .as_mut()
            .expect("stdin")
            .write_all(tiny_diff)
            .expect("write diff");
        let out_v11 = child_v11.wait_with_output().expect("wait v11");
        assert!(out_v11.status.success());
        let j = String::from_utf8(out_v11.stdout).expect("utf8");
        assert!(j.contains(&format!("\"model\":\"{wire}\"")), "got: {j}");
        assert!(j.contains("\"calib\":\"interp\""), "got: {j}");
    }
}
