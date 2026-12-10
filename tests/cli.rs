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
}
