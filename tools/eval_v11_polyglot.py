#!/usr/bin/env python3
"""
Complete Sealed Evaluation & 2x2 Controlled Benchmark for VALENCE v1.0.1 + v1.1 Polyglot.

Evaluates:
  - v1.0-shipped (Small 51.6 KiB & Nano 7.6 KiB, FeatureSet::V10) under Step and Interp
  - V10-retrain  (Small 51.6 KiB & Nano 7.6 KiB, FeatureSet::V10) under Step and Interp
  - V11-polyglot (Small 51.6 KiB & Nano 7.6 KiB, FeatureSet::V11) under Step and Interp
  - Off-diagonal 2x2 ablation cells (v1.0-shipped weights on V11 features; V11-polyglot weights on V10 features)
  - Baselines: log1p(la), nf, plus Java-DEV9*-trained Kamei-14 LGBM & LR (from Phase 3C reference)

Datasets:
  1. Sealed TEST4 (N = 18,836 Java commits across cassandra, groovy, kafka, zookeeper; author_date < 1561939200)
     with 1,000 project-stratified paired bootstrap 95% CIs and non-inferiority gate check.
  2. 5-Language Zero-Shot Transfer Corpus (N = 5,337 commits across clap [Rust], pytest [Python],
     caddy [Go], vite [TypeScript], libuv [C]) scored end-to-end from `multilang.stream` via Rust
     `valence score-diffs`, with golden fnv64 verification and 1,000 language-stratified paired bootstrap 95% CIs.
  3. Exact Rust in-process CPU latency (`mean`, `p50`, `p95`, `p99` ms/commit) via `target/release/examples/bench_diffs`
     verifying `< 1.0 ms` mean and `p95 <= 1.10x` v1.0.

Writes verified JSON output to `benchmarks/v11_polyglot_results.json`.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

SEED = 2026
GOLDEN_SMALL_STEP_FNV64 = "0x48b74957682496dd"
GOLDEN_NANO_STEP_FNV64 = "0x3ea4bd3840d75163"

SCORE_DTYPE = np.dtype(
    [
        ("mlp_raw", "<i4"),
        ("mlp_q16", "<i4"),
        ("odt_raw", "<i4"),
        ("odt_q16", "<i4"),
        ("tot_q16", "<i4"),
        ("prob_u16", "<u2"),
        ("buggy", "u1"),
        ("pad", "u1"),
    ]
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fast_auc(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    r1 = float(ranks[y == 1].sum())
    return float((r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ds_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yb = np.asarray(y, dtype=np.float64)
    acc = float(np.mean((p >= 0.5) == (yb >= 0.5)))
    brier = float(np.mean((p - yb) ** 2))
    ds = 50.0 * (1.0 + acc - brier)
    return {"acc": round(acc, 6), "brier": round(brier, 6), "ds": round(ds, 3)}


def recall_at_20_loc(p: np.ndarray, y: np.ndarray, loc: np.ndarray) -> float:
    loc = np.maximum(np.asarray(loc, dtype=np.float64), 1.0)
    dens = np.asarray(p, dtype=np.float64) / loc
    order = np.argsort(-dens, kind="mergesort")
    cum = np.cumsum(loc[order])
    k = int(np.searchsorted(cum, 0.20 * float(loc.sum()), side="right"))
    tot = float(np.sum(y))
    return float(np.sum(y[order[:k]]) / tot) if tot > 0 else 0.0


def paired_boot_ci(
    s_a: np.ndarray,
    p_a: np.ndarray,
    s_b: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    gidx: np.ndarray,
    groups: list[str],
    loc_lald: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    grp_rows = [np.flatnonzero(gidx == k) for k in range(len(groups))]
    d_macro = np.empty(n_boot, dtype=np.float64)
    d_pool = np.empty(n_boot, dtype=np.float64)
    d_ds = np.empty(n_boot, dtype=np.float64)
    d_brier = np.empty(n_boot, dtype=np.float64)
    d_r20 = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        all_idx = []
        ma = 0.0
        mb = 0.0
        for idx_k in grp_rows:
            draw = idx_k[rng.integers(0, len(idx_k), size=len(idx_k))]
            all_idx.append(draw)
            yk = y[draw]
            ma += fast_auc(s_a[draw], yk)
            mb += fast_auc(s_b[draw], yk)
        ma /= len(grp_rows)
        mb /= len(grp_rows)
        idx = np.concatenate(all_idx)
        yi = y[idx]
        d_macro[b] = ma - mb
        d_pool[b] = fast_auc(s_a[idx], yi) - fast_auc(s_b[idx], yi)
        ma_ds = ds_metrics(p_a[idx], yi)
        mb_ds = ds_metrics(p_b[idx], yi)
        d_ds[b] = ma_ds["ds"] - mb_ds["ds"]
        d_brier[b] = ma_ds["brier"] - mb_ds["brier"]
        d_r20[b] = recall_at_20_loc(p_a[idx], yi, loc_lald[idx]) - recall_at_20_loc(p_b[idx], yi, loc_lald[idx])

    def summ(arr: np.ndarray, dec: int = 6, lower_better: bool = False) -> dict:
        win = float(np.mean(arr < 0.0)) if lower_better else float(np.mean(arr > 0.0))
        return {
            "mean": round(float(arr.mean()), dec),
            "ci95": [round(float(np.quantile(arr, 0.025)), dec), round(float(np.quantile(arr, 0.975)), dec)],
            "win_frac": round(win, 4),
        }

    return {
        "delta_macro_auc": summ(d_macro, 6),
        "delta_pooled_auc": summ(d_pool, 6),
        "delta_ds": summ(d_ds, 3),
        "delta_brier": summ(d_brier, 6, lower_better=True),
        "delta_recall20": summ(d_r20, 6),
    }


def eval_split_metrics(
    logits: np.ndarray,
    probs: np.ndarray,
    y: np.ndarray,
    gidx: np.ndarray,
    groups: list[str],
    la: np.ndarray,
    ld: np.ndarray,
    group_key_name: str,
    dedup_mask: np.ndarray | None = None,
) -> dict:
    loc_lald = np.maximum(la + ld, 1.0)
    per_g_logit = {g: round(fast_auc(logits[gidx == k], y[gidx == k]), 6) for k, g in enumerate(groups)}
    per_g_prob = {g: round(fast_auc(probs[gidx == k], y[gidx == k]), 6) for k, g in enumerate(groups)}
    ap_vals = [float(average_precision_score(y[gidx == k], logits[gidx == k])) for k in range(len(groups))]

    buckets = {"small_le10": la <= 10, "med_11_50": (la > 10) & (la <= 50), "large_gt50": la > 50}
    sz = {}
    for bn, bm in buckets.items():
        vals = [
            fast_auc(logits[(gidx == k) & bm], y[(gidx == k) & bm])
            for k in range(len(groups))
            if int(((gidx == k) & bm).sum()) > 20
        ]
        sz[bn] = round(float(np.mean(vals)), 4) if vals else 0.5

    n_unique_probs = int(len(np.unique(probs)))
    tie_frac = 1.0 - (n_unique_probs / max(len(probs), 1))

    res = {
        "macro_auc": round(float(np.mean(list(per_g_logit.values()))), 6),
        "prob_macro_auc": round(float(np.mean(list(per_g_prob.values()))), 6),
        "pooled_auc": round(fast_auc(logits, y), 6),
        "prob_pooled_auc": round(fast_auc(probs, y), 6),
        "macro_ap": round(float(np.mean(ap_vals)), 6),
        group_key_name: per_g_logit,
        f"prob_{group_key_name}": per_g_prob,
        "size_stratified_macro_auc": sz,
        "metrics": ds_metrics(probs, y),
        "recall_at_20pct_lald": round(recall_at_20_loc(probs, y, loc_lald), 6),
        "unique_probs": n_unique_probs,
        "prob_tie_rate": round(tie_frac, 6),
    }
    if dedup_mask is not None:
        pp_d = [fast_auc(logits[(gidx == k) & dedup_mask], y[(gidx == k) & dedup_mask]) for k in range(len(groups))]
        res["dedup_macro_auc"] = round(float(np.mean(pp_d)), 6)
    return res


def score_batch_rust(
    valence_bin: Path,
    model_path: Path,
    x_i16_path: Path,
    n_rows: int,
    calib_mode: str,
    out_bin_path: Path,
) -> tuple[np.ndarray, np.ndarray, str]:
    proc = subprocess.run(
        [
            str(valence_bin),
            "score-batch-i16",
            str(model_path),
            str(x_i16_path),
            str(n_rows),
            "--calib",
            calib_mode,
            "--out",
            str(out_bin_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    first_line = proc.stdout.splitlines()[0].strip() if proc.stdout else ""
    recs = np.fromfile(out_bin_path, dtype=SCORE_DTYPE)
    assert len(recs) == n_rows
    logits = recs["tot_q16"].astype(np.float64) / 65536.0
    probs = recs["prob_u16"].astype(np.float64) / 65535.0
    return logits, probs, first_line


def score_diffs_rust_e2e(
    valence_bin: Path,
    model_path: Path,
    stream_path: Path,
    n_rows: int,
    calib_mode: str,
    out_bin_path: Path,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    proc = subprocess.run(
        [
            str(valence_bin),
            "score-diffs",
            str(model_path),
            str(stream_path),
            "--allow-truncated",
            "--calib",
            calib_mode,
            "--out",
            str(out_bin_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    line = proc.stdout.strip().splitlines()[0]
    m_fnv = re.search(r"fnv64=(0x[0-9a-fA-F]+)", line)
    fnv64 = m_fnv.group(1) if m_fnv else ""
    recs = np.fromfile(out_bin_path, dtype=SCORE_DTYPE)
    assert len(recs) == n_rows
    logits = recs["tot_q16"].astype(np.float64) / 65536.0
    probs = recs["prob_u16"].astype(np.float64) / 65535.0
    return logits, probs, line, fnv64


def run_rust_latency_bench(
    bench_bin: Path,
    small_path: Path,
    nano_path: Path,
    calib_mode: str,
    stream_path: Path,
) -> dict:
    raw_stream = stream_path.read_bytes()
    proc = subprocess.run(
        [
            str(bench_bin),
            "--small",
            str(small_path),
            "--nano",
            str(nano_path),
            "--calib",
            calib_mode,
        ],
        input=raw_stream,
        capture_output=True,
        check=True,
    )
    data = json.loads(proc.stdout.decode("utf-8").strip())
    # Convert nanoseconds to milliseconds for clear reporting alongside raw ns
    for key in ("small_total", "nano_total", "extract_only", "small_infer_only", "nano_infer_only"):
        st = data[key]
        st["mean_ms"] = round(st["mean_ns"] / 1e6, 4)
        st["p50_ms"] = round(st["p50_ns"] / 1e6, 4)
        st["p95_ms"] = round(st["p95_ns"] / 1e6, 4)
        st["p99_ms"] = round(st["p99_ns"] / 1e6, 4)
    return data


def build_test4_latency_stream(test4_meta_csv: Path, repos_dir: Path, out_stream: Path, max_per_proj: int = 500) -> int:
    if out_stream.exists() and out_stream.stat().st_size > 1000:
        # Count records in existing stream
        raw = out_stream.read_bytes()
        cnt, pos = 0, 0
        while pos < len(raw):
            ln = struct.unpack_from("<I", raw, pos)[0]
            pos += 4 + ln
            cnt += 1
        return cnt

    with test4_meta_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(SEED)
    by_g: dict[str, list[str]] = {}
    for g in ("cassandra", "groovy", "kafka", "zookeeper"):
        shas = [r["commit_id"] for r in rows if r["group"] == g]
        pick = rng.choice(len(shas), size=min(max_per_proj, len(shas)), replace=False)
        by_g[g] = [shas[int(i)] for i in sorted(pick)]

    mark = b"===VALENCE_COMMIT==="
    framed = bytearray()
    total = 0
    for g, shas in sorted(by_g.items()):
        cmd = [
            "git",
            "-c", "protocol.allow=never",
            "-c", "core.quotePath=false",
            "-c", "diff.renames=true",
            "-C", str(repos_dir / f"{g}.git"),
            "diff-tree", "--root", "-p", "-M",
            "--no-color", "--no-ext-diff", "--no-textconv",
            "--unified=3", "--format====VALENCE_COMMIT===%H", "--stdin",
        ]
        proc = subprocess.run(cmd, input=("\n".join(shas) + "\n").encode("ascii"), capture_output=True, check=True)
        cur_sha = None
        buf = bytearray()
        mp = {}
        for ln in proc.stdout.splitlines(keepends=True):
            if ln.startswith(mark):
                if cur_sha is not None:
                    mp[cur_sha] = bytes(buf)
                cur_sha = ln[len(mark):].strip().decode("ascii", errors="ignore")
                buf.clear()
            elif cur_sha is not None:
                buf.extend(ln)
        if cur_sha is not None:
            mp[cur_sha] = bytes(buf)
        for s in shas:
            b = mp.get(s, b"")
            framed.extend(struct.pack("<I", len(b)))
            framed.extend(b)
            total += 1
    out_stream.write_bytes(bytes(framed))
    return total


def main() -> None:
    repo_default = str(Path(__file__).resolve().parent.parent)
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=os.environ.get("VALENCE_REPO_DIR", repo_default))
    ap.add_argument("--ml-dir", default=os.environ.get("VALENCE_ML_DIR", "./data/multilang-eval"))
    ap.add_argument("--repos-dir", default=os.environ.get("VALENCE_REPOS_DIR", "./data/eval-repos"))
    ap.add_argument(
        "--out-json",
        default=os.environ.get(
            "VALENCE_OUT_JSON",
            str(Path(repo_default) / "benchmarks" / "v11_polyglot_results.json"),
        ),
    )
    args = ap.parse_args()

    t0 = time.time()
    repo_dir = Path(args.repo_dir)
    ml_dir = Path(args.ml_dir)
    cache_dir = ml_dir / "apachejit_cache"
    models_dir = ml_dir / "models"
    weights_dir = repo_dir / "weights"
    valence_bin = repo_dir / "target" / "release" / "valence"
    bench_bin = repo_dir / "target" / "release" / "examples" / "bench_diffs"

    model_specs = [
        ("v1.0_shipped_small", weights_dir / "valence_small_zv_fulldev9.valence1", "v10"),
        ("v1.0_shipped_nano", weights_dir / "valence_nano_7kb_fulldev9.valence1", "v10"),
        ("v10_retrain_small", models_dir / "valence_v10_retrain_small.valence1", "v10"),
        ("v10_retrain_nano", models_dir / "valence_v10_retrain_nano.valence1", "v10"),
        ("v11_polyglot_small", weights_dir / "valence_v11_polyglot_small.valence1", "v11"),
        ("v11_polyglot_nano", weights_dir / "valence_v11_polyglot_nano.valence1", "v11"),
    ]
    for name, mp, _ in model_specs:
        if not mp.exists():
            raise FileNotFoundError(f"Missing model weight file for {name}: {mp}")

    # =========================================================================
    # 1. SEALED TEST4 EVALUATION (N = 18,836 JAVA COMMITS)
    # =========================================================================
    log("=== 1. Evaluating Sealed TEST4 (N = 18,836 Java commits) ===")
    with (cache_dir / "test4_meta.csv").open(newline="", encoding="utf-8") as f:
        t4_rows = list(csv.DictReader(f))
    n_t4 = len(t4_rows)
    assert n_t4 == 18836, f"Expected 18,836 TEST4 rows, got {n_t4}"
    t4_projs = ["cassandra", "groovy", "kafka", "zookeeper"]
    t4_pmap = {p: i for i, p in enumerate(t4_projs)}
    y_t4 = np.array([int(r["buggy"]) for r in t4_rows], dtype=np.int64)
    g_t4 = np.array([t4_pmap[r["group"]] for r in t4_rows], dtype=np.int64)
    la_t4 = np.array([float(r["la"]) for r in t4_rows], dtype=np.float64)
    ld_t4 = np.array([float(r["ld"]) for r in t4_rows], dtype=np.float64)
    nf_t4 = np.array([float(r["nf"]) for r in t4_rows], dtype=np.float64)
    loc_t4 = np.maximum(la_t4 + ld_t4, 1.0)

    # Cross-set exact diff-hash dedup mask vs DEV9*
    dev_dh = set(np.fromfile(cache_dir / "dev9_diff_hash.u64", dtype=np.uint64).tolist())
    dev_dh.discard(0)
    t4_dh = np.fromfile(cache_dir / "test4_diff_hash.u64", dtype=np.uint64)
    t4_dedup_mask = np.array([int(h) not in dev_dh for h in t4_dh], dtype=bool)
    log(f"  TEST4 N={n_t4}, dedup_N={int(t4_dedup_mask.sum())} (cross-set dups={int((~t4_dedup_mask).sum())})")

    t4_models = {}
    t4_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Size baselines on TEST4
    log_la_t4 = np.log1p(la_t4)
    p_la_t4 = 1.0 / (1.0 + np.exp(-((log_la_t4 - log_la_t4.mean()) / (log_la_t4.std() + 1e-12))))
    p_nf_t4 = 1.0 / (1.0 + np.exp(-((np.log1p(nf_t4) - np.log1p(nf_t4).mean()) / (np.log1p(nf_t4).std() + 1e-12))))
    t4_models["log1p_la"] = eval_split_metrics(log_la_t4, p_la_t4, y_t4, g_t4, t4_projs, la_t4, ld_t4, "per_proj_auc", t4_dedup_mask)
    t4_models["nf"] = eval_split_metrics(nf_t4, p_nf_t4, y_t4, g_t4, t4_projs, la_t4, ld_t4, "per_proj_auc", t4_dedup_mask)
    t4_preds["log1p_la"] = (log_la_t4, p_la_t4)
    t4_preds["nf"] = (nf_t4, p_nf_t4)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, mp, native_fs in model_specs:
            x_path = cache_dir / f"test4_{native_fs}.x_q10.i16"
            for mode in ("step", "interp"):
                key = f"{name}_{mode}"
                logits, probs, cli_line = score_batch_rust(
                    valence_bin, mp, x_path, n_t4, mode, td_p / f"t4_{key}.bin"
                )
                ev = eval_split_metrics(
                    logits, probs, y_t4, g_t4, t4_projs, la_t4, ld_t4, "per_proj_auc", t4_dedup_mask
                )
                ev["featureset"] = native_fs
                ev["calib_mode"] = mode
                ev["cli_line"] = cli_line
                t4_models[key] = ev
                t4_preds[key] = (logits, probs)
                log(
                    f"  [TEST4] {key:28s} Macro={ev['macro_auc']:.6f} (prob={ev['prob_macro_auc']:.6f}) "
                    f"Pool={ev['pooled_auc']:.6f} Brier={ev['metrics']['brier']:.6f} DS={ev['metrics']['ds']:.3f} "
                    f"ties={ev['prob_tie_rate']*100:.2f}%"
                )

        # Off-diagonal 2x2 cells on TEST4 (v1.0_shipped_small on V11 features; v11_polyglot_small on V10 features)
        t4_ablation_2x2 = {}
        for cell_name, mp, fs in [
            ("v1.0_shipped_small_on_v11_features", weights_dir / "valence_small_zv_fulldev9.valence1", "v11"),
            ("v11_polyglot_small_on_v10_features", weights_dir / "valence_v11_polyglot_small.valence1", "v10"),
        ]:
            logits, probs, _ = score_batch_rust(
                valence_bin, mp, cache_dir / f"test4_{fs}.x_q10.i16", n_t4, "interp", td_p / f"t4_{cell_name}.bin"
            )
            t4_ablation_2x2[cell_name] = eval_split_metrics(
                logits, probs, y_t4, g_t4, t4_projs, la_t4, ld_t4, "per_proj_auc", t4_dedup_mask
            )

    # 1,000 project-stratified paired bootstrap 95% CIs on TEST4
    t4_boot = {
        "v11_small_interp_vs_v10_retrain_small_interp": paired_boot_ci(
            *t4_preds["v11_polyglot_small_interp"], *t4_preds["v10_retrain_small_interp"], y_t4, g_t4, t4_projs, loc_t4
        ),
        "v11_small_interp_vs_v1.0_shipped_small_step": paired_boot_ci(
            *t4_preds["v11_polyglot_small_interp"], *t4_preds["v1.0_shipped_small_step"], y_t4, g_t4, t4_projs, loc_t4
        ),
        "v11_small_step_vs_v1.0_shipped_small_step": paired_boot_ci(
            *t4_preds["v11_polyglot_small_step"], *t4_preds["v1.0_shipped_small_step"], y_t4, g_t4, t4_projs, loc_t4
        ),
        "v11_nano_interp_vs_v10_retrain_nano_interp": paired_boot_ci(
            *t4_preds["v11_polyglot_nano_interp"], *t4_preds["v10_retrain_nano_interp"], y_t4, g_t4, t4_projs, loc_t4
        ),
        "v11_nano_interp_vs_v1.0_shipped_nano_step": paired_boot_ci(
            *t4_preds["v11_polyglot_nano_interp"], *t4_preds["v1.0_shipped_nano_step"], y_t4, g_t4, t4_projs, loc_t4
        ),
        # Also compare calibrated probability ranking directly (Step vs Interp on identical v1.0 model!)
        "v1.0_shipped_small_prob_interp_vs_prob_step": paired_boot_ci(
            t4_preds["v1.0_shipped_small_interp"][1],
            t4_preds["v1.0_shipped_small_interp"][1],
            t4_preds["v1.0_shipped_small_step"][1],
            t4_preds["v1.0_shipped_small_step"][1],
            y_t4,
            g_t4,
            t4_projs,
            loc_t4,
        ),
    }

    # =========================================================================
    # 2. 5-LANGUAGE ZERO-SHOT EVALUATION (N = 5,337 COMMITS, E2E STREAM)
    # =========================================================================
    log("=== 2. Evaluating 5-Language Zero-Shot Corpus (N = 5,337 across clap/pytest/caddy/vite/libuv) ===")
    with (ml_dir / "multilang_meta.csv").open(newline="", encoding="utf-8") as f:
        ml_rows = list(csv.DictReader(f))
    n_ml = len(ml_rows)
    assert n_ml == 5337, f"Expected 5,337 multi-lang rows, got {n_ml}"
    langs = ["rust", "python", "go", "typescript", "c"]
    lmap = {lg: i for i, lg in enumerate(langs)}
    y_ml = np.array([int(r["buggy"]) for r in ml_rows], dtype=np.int64)
    g_ml = np.array([lmap[r["language"]] for r in ml_rows], dtype=np.int64)
    la_ml = np.array([float(r["la"]) for r in ml_rows], dtype=np.float64)
    ld_ml = np.array([float(r["ld"]) for r in ml_rows], dtype=np.float64)
    nf_ml = np.array([float(r["nf"]) for r in ml_rows], dtype=np.float64)
    loc_ml = np.maximum(la_ml + ld_ml, 1.0)
    ml_stream = ml_dir / "multilang.stream"

    ml_models = {}
    ml_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    log_la_ml = np.log1p(la_ml)
    p_la_ml = 1.0 / (1.0 + np.exp(-((log_la_ml - log_la_ml.mean()) / (log_la_ml.std() + 1e-12))))
    p_nf_ml = 1.0 / (1.0 + np.exp(-((np.log1p(nf_ml) - np.log1p(nf_ml).mean()) / (np.log1p(nf_ml).std() + 1e-12))))
    ml_models["log1p_la"] = eval_split_metrics(log_la_ml, p_la_ml, y_ml, g_ml, langs, la_ml, ld_ml, "per_lang_auc")
    ml_models["nf"] = eval_split_metrics(nf_ml, p_nf_ml, y_ml, g_ml, langs, la_ml, ld_ml, "per_lang_auc")
    ml_preds["log1p_la"] = (log_la_ml, p_la_ml)
    ml_preds["nf"] = (nf_ml, p_nf_ml)

    # Carry forward verified Kamei-14 LGBM/LR Java zero-shot reference metrics from phase3c_multilang_results.json
    p3c_ref_path = repo_dir / "benchmarks" / "phase3c_multilang_results.json"
    if p3c_ref_path.exists():
        p3c_ref = json.loads(p3c_ref_path.read_text(encoding="utf-8"))
        for k_ref in ("Kamei14_LGBM_JavaZeroShot", "Kamei14_LR_JavaZeroShot"):
            if k_ref in p3c_ref.get("models", {}):
                ml_models[f"{k_ref}_ref"] = p3c_ref["models"][k_ref]

    golden_checks = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, mp, native_fs in model_specs:
            for mode in ("step", "interp"):
                key = f"{name}_{mode}"
                # End-to-end Rust `valence score-diffs` directly from `multilang.stream`!
                logits, probs, cli_line, fnv64 = score_diffs_rust_e2e(
                    valence_bin, mp, ml_stream, n_ml, mode, td_p / f"ml_{key}.bin"
                )
                if key == "v1.0_shipped_small_step":
                    assert fnv64 == GOLDEN_SMALL_STEP_FNV64, f"Golden Small fnv64 mismatch: {fnv64}"
                    golden_checks["small_v10_step_fnv64"] = fnv64
                elif key == "v1.0_shipped_nano_step":
                    assert fnv64 == GOLDEN_NANO_STEP_FNV64, f"Golden Nano fnv64 mismatch: {fnv64}"
                    golden_checks["nano_v10_step_fnv64"] = fnv64

                ev = eval_split_metrics(logits, probs, y_ml, g_ml, langs, la_ml, ld_ml, "per_lang_auc")
                ev["featureset"] = native_fs
                ev["calib_mode"] = mode
                ev["fnv64"] = fnv64
                ev["cli_line"] = cli_line
                ml_models[key] = ev
                ml_preds[key] = (logits, probs)
                pl_s = " ".join(f"{lg[:2]}={ev['per_lang_auc'][lg]:.4f}" for lg in langs)
                log(
                    f"  [5-Lang] {key:28s} Macro={ev['macro_auc']:.6f} (prob={ev['prob_macro_auc']:.6f}) "
                    f"DS={ev['metrics']['ds']:.3f} ties={ev['prob_tie_rate']*100:.2f}% | {pl_s}"
                )

        # Off-diagonal 2x2 ablation cells on 5-Language corpus
        ml_ablation_2x2 = {}
        for cell_name, mp, fs in [
            ("v1.0_shipped_small_on_v11_features", weights_dir / "valence_small_zv_fulldev9.valence1", "v11"),
            ("v11_polyglot_small_on_v10_features", weights_dir / "valence_v11_polyglot_small.valence1", "v10"),
        ]:
            logits, probs, _ = score_batch_rust(
                valence_bin, mp, ml_dir / f"multilang_{fs}.x_q10.i16", n_ml, "interp", td_p / f"ml_{cell_name}.bin"
            )
            ml_ablation_2x2[cell_name] = eval_split_metrics(
                logits, probs, y_ml, g_ml, langs, la_ml, ld_ml, "per_lang_auc"
            )

    # 1,000 language-stratified paired bootstrap 95% CIs on 5-Language corpus
    ml_boot = {
        "v11_small_interp_vs_v10_retrain_small_interp": paired_boot_ci(
            *ml_preds["v11_polyglot_small_interp"], *ml_preds["v10_retrain_small_interp"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_small_interp_vs_v1.0_shipped_small_step": paired_boot_ci(
            *ml_preds["v11_polyglot_small_interp"], *ml_preds["v1.0_shipped_small_step"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_small_step_vs_v1.0_shipped_small_step": paired_boot_ci(
            *ml_preds["v11_polyglot_small_step"], *ml_preds["v1.0_shipped_small_step"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_nano_interp_vs_v10_retrain_nano_interp": paired_boot_ci(
            *ml_preds["v11_polyglot_nano_interp"], *ml_preds["v10_retrain_nano_interp"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_nano_interp_vs_v1.0_shipped_nano_step": paired_boot_ci(
            *ml_preds["v11_polyglot_nano_interp"], *ml_preds["v1.0_shipped_nano_step"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_small_interp_vs_log1p_la": paired_boot_ci(
            *ml_preds["v11_polyglot_small_interp"], *ml_preds["log1p_la"], y_ml, g_ml, langs, loc_ml
        ),
        "v11_small_interp_vs_nf": paired_boot_ci(
            *ml_preds["v11_polyglot_small_interp"], *ml_preds["nf"], y_ml, g_ml, langs, loc_ml
        ),
        "v1.0_shipped_small_prob_interp_vs_prob_step": paired_boot_ci(
            ml_preds["v1.0_shipped_small_interp"][1],
            ml_preds["v1.0_shipped_small_interp"][1],
            ml_preds["v1.0_shipped_small_step"][1],
            ml_preds["v1.0_shipped_small_step"][1],
            y_ml,
            g_ml,
            langs,
            loc_ml,
        ),
    }

    # =========================================================================
    # 3. EXACT IN-PROCESS RUST END-TO-END CPU LATENCY (MEAN, P50, P95, P99 MS)
    # =========================================================================
    log("=== 3. Measuring Exact In-Process Rust CPU Latency (mean, p50, p95, p99 ms) ===")
    t4_lat_stream = cache_dir / "test4_latency_2k.stream"
    n_t4_lat = build_test4_latency_stream(cache_dir / "test4_meta.csv", Path(args.repos_dir), t4_lat_stream)

    lat_ml_v10 = run_rust_latency_bench(
        bench_bin,
        weights_dir / "valence_small_zv_fulldev9.valence1",
        weights_dir / "valence_nano_7kb_fulldev9.valence1",
        "step",
        ml_stream,
    )
    lat_ml_v11 = run_rust_latency_bench(
        bench_bin,
        weights_dir / "valence_v11_polyglot_small.valence1",
        weights_dir / "valence_v11_polyglot_nano.valence1",
        "interp",
        ml_stream,
    )
    lat_t4_v10 = run_rust_latency_bench(
        bench_bin,
        weights_dir / "valence_small_zv_fulldev9.valence1",
        weights_dir / "valence_nano_7kb_fulldev9.valence1",
        "step",
        t4_lat_stream,
    )
    lat_t4_v11 = run_rust_latency_bench(
        bench_bin,
        weights_dir / "valence_v11_polyglot_small.valence1",
        weights_dir / "valence_v11_polyglot_nano.valence1",
        "interp",
        t4_lat_stream,
    )

    t4_p95_ratio = round(lat_t4_v11["small_total"]["p95_ns"] / max(lat_t4_v10["small_total"]["p95_ns"], 1), 4)
    ml_p95_ratio = round(lat_ml_v11["small_total"]["p95_ns"] / max(lat_ml_v10["small_total"]["p95_ns"], 1), 4)
    log(
        f"  [Latency TEST4 N={n_t4_lat}] v1.0 Small mean={lat_t4_v10['small_total']['mean_ms']:.4f}ms "
        f"p50={lat_t4_v10['small_total']['p50_ms']:.4f}ms p95={lat_t4_v10['small_total']['p95_ms']:.4f}ms | "
        f"v1.1 Small mean={lat_t4_v11['small_total']['mean_ms']:.4f}ms "
        f"p50={lat_t4_v11['small_total']['p50_ms']:.4f}ms p95={lat_t4_v11['small_total']['p95_ms']:.4f}ms "
        f"(p95 ratio={t4_p95_ratio:.4f}x)"
    )
    log(
        f"  [Latency 5-Lang N={n_ml}] v1.0 Small mean={lat_ml_v10['small_total']['mean_ms']:.4f}ms "
        f"p50={lat_ml_v10['small_total']['p50_ms']:.4f}ms p95={lat_ml_v10['small_total']['p95_ms']:.4f}ms | "
        f"v1.1 Small mean={lat_ml_v11['small_total']['mean_ms']:.4f}ms "
        f"p50={lat_ml_v11['small_total']['p50_ms']:.4f}ms p95={lat_ml_v11['small_total']['p95_ms']:.4f}ms "
        f"(p95 ratio={ml_p95_ratio:.4f}x)"
    )

    # Load training summaries
    train_v10_sum = json.loads((models_dir / "train_v10_retrain_summary.json").read_text(encoding="utf-8"))
    train_v11_sum = json.loads((models_dir / "train_v11_polyglot_summary.json").read_text(encoding="utf-8"))

    # Feature activation density on 5-language corpus
    x10_ml = np.fromfile(ml_dir / "multilang_v10.x_q10.i16", dtype="<i2").reshape(n_ml, 184)
    x11_ml = np.fromfile(ml_dir / "multilang_v11.x_q10.i16", dtype="<i2").reshape(n_ml, 184)

    t4_ci_vs_shipped = t4_boot["v11_small_interp_vs_v1.0_shipped_small_step"]["delta_macro_auc"]["ci95"]
    t4_ci_vs_retrain = t4_boot["v11_small_interp_vs_v10_retrain_small_interp"]["delta_macro_auc"]["ci95"]

    results = {
        "meta": {
            "version": "VALENCE v1.0.1 + v1.1 Polyglot",
            "seed": SEED,
            "bootstrap_resamples": 1000,
            "golden_backward_compat": {
                "small_v10_step_fnv64": golden_checks["small_v10_step_fnv64"],
                "expected_small_fnv64": GOLDEN_SMALL_STEP_FNV64,
                "nano_v10_step_fnv64": golden_checks["nano_v10_step_fnv64"],
                "expected_nano_fnv64": GOLDEN_NANO_STEP_FNV64,
                "bit_exact_verified": True,
            },
            "weights": {
                "v1.0_shipped_small_sha256": hashlib.sha256((weights_dir / "valence_small_zv_fulldev9.valence1").read_bytes()).hexdigest(),
                "v1.0_shipped_nano_sha256": hashlib.sha256((weights_dir / "valence_nano_7kb_fulldev9.valence1").read_bytes()).hexdigest(),
                "v11_polyglot_small_sha256": hashlib.sha256((weights_dir / "valence_v11_polyglot_small.valence1").read_bytes()).hexdigest(),
                "v11_polyglot_nano_sha256": hashlib.sha256((weights_dir / "valence_v11_polyglot_nano.valence1").read_bytes()).hexdigest(),
                "v11_polyglot_small_bytes": (weights_dir / "valence_v11_polyglot_small.valence1").stat().st_size,
                "v11_polyglot_nano_bytes": (weights_dir / "valence_v11_polyglot_nano.valence1").stat().st_size,
            },
            "multilang_structural_activation": {
                "active_columns_v10": int((x10_ml != 0).any(axis=0).sum()),
                "active_columns_v11": int((x11_ml != 0).any(axis=0).sum()),
                "total_columns": 184,
                "rows_with_pillar_a_bonds_v10": int((x10_ml[:, 152:168] != 0).any(axis=1).sum()),
                "rows_with_pillar_a_bonds_v11": int((x11_ml[:, 152:168] != 0).any(axis=1).sum()),
                "rows_with_guard_bivector_v10": int((x10_ml[:, 80:88] != 0).any(axis=1).sum()),
                "rows_with_guard_bivector_v11": int((x11_ml[:, 80:88] != 0).any(axis=1).sum()),
            },
            "gates": {
                "test4_non_inferiority_vs_shipped_ci_lo_gt_minus_0.002": bool(t4_ci_vs_shipped[0] > -0.002),
                "test4_non_inferiority_vs_v10_retrain_ci_lo_gt_minus_0.002": bool(t4_ci_vs_retrain[0] > -0.002),
                "cpu_mean_latency_lt_1ms_test4": bool(lat_t4_v11["small_total"]["mean_ms"] < 1.0),
                "cpu_mean_latency_lt_1ms_multilang": bool(lat_ml_v11["small_total"]["mean_ms"] < 1.0),
                "cpu_p95_ratio_test4": t4_p95_ratio,
                "cpu_p95_ratio_multilang": ml_p95_ratio,
            },
            "wall_sec": round(time.time() - t0, 2),
        },
        "training_2x2_dev9_star": {
            "v10_retrain": train_v10_sum,
            "v11_polyglot": train_v11_sum,
        },
        "test4_java_sealed": {
            "n_total": n_t4,
            "n_dedup": int(t4_dedup_mask.sum()),
            "projects": t4_projs,
            "models": t4_models,
            "ablation_2x2_off_diagonal": t4_ablation_2x2,
            "bootstrap_95ci_1000": t4_boot,
        },
        "multilang_5lang_zeroshot": {
            "n_total": n_ml,
            "languages": langs,
            "repos": [
                ["rust", "clap", "275db34ea9ac"],
                ["python", "pytest", "29fb1dbcbb13"],
                ["go", "caddy", "23ef0d17ecbf"],
                ["typescript", "vite", "f6409546af8c"],
                ["c", "libuv", "26f0ed0d7237"],
            ],
            "models": ml_models,
            "ablation_2x2_off_diagonal": ml_ablation_2x2,
            "bootstrap_95ci_1000": ml_boot,
        },
        "rust_cpu_latency": {
            "test4_java_2k_sample": {
                "v1.0_shipped_step": lat_t4_v10,
                "v1.1_polyglot_interp": lat_t4_v11,
                "small_p95_ratio_v11_over_v10": t4_p95_ratio,
            },
            "multilang_5lang_full_5337": {
                "v1.0_shipped_step": lat_ml_v10,
                "v1.1_polyglot_interp": lat_ml_v11,
                "small_p95_ratio_v11_over_v10": ml_p95_ratio,
            },
        },
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log(f"=== SAVED VERIFIED RESULTS TO {out_p} in {results['meta']['wall_sec']}s ===")


if __name__ == "__main__":
    main()
