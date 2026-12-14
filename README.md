<p align="center">
  <img src="docs/assets/valence-hero.jpg" alt="VALENCE optical bench: collimated teal-cyan laser beam passing through twin smoked optical quartz blocks mounted on a matte-black anodized aluminum rail" width="100%">
</p>

# valence

**Pure-integer, zero-dependency, sub-millisecond code defect risk engine in Rust.**

`valence` scores raw unified `git diff` patches for defect risk completely offline using `i8`/`i16`/`i32`/`i64` arithmetic only: zero floating-point operations, zero external Rust crates, `#![deny(unsafe_code)]` (only 3 CPUID-guarded SIMD dispatch blocks in `src/simd_x86.rs`, or zero `unsafe` with `--no-default-features`), and no Python, PyTorch, or GPU required. Two frozen models (`51.6 KiB` Small and `7.6 KiB` Nano) ship compiled directly into the binary, verified by an embedded FIPS 180-4 SHA-256 check, alongside a bit-exact CUDA `sm_89` (`__dp4a`) batch kernel.

[![CI](https://github.com/myelum/valence/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/myelum/valence/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Rust](https://img.shields.io/badge/rust-1.99%2B%20%28edition%202024%29-orange)](Cargo.toml)
[![Dependencies](https://img.shields.io/badge/external%20crates-0-brightgreen)](Cargo.toml)
[![Safety](https://img.shields.io/badge/unsafe%20code-denied%20(3%20CPUID%20SIMD)-brightgreen)](src/lib.rs)

---

## Quick start

### Install from source

Requires Rust `1.99` or newer (edition `2024`). Zero external crates are downloaded or compiled.

```sh
git clone https://github.com/myelum/valence.git && cd valence
cargo install --path . --locked
```

### Score any git diff in under a millisecond

```sh
# Score the latest commit with the embedded 51.6 KiB Small model
git diff HEAD~1 | valence score

# Emit structured JSON (valence.risk.v1)
git diff HEAD~1 | valence score --json

# Use the 7.6 KiB Nano model with a stricter CI gate threshold
git diff HEAD~1 | valence score --model nano --warn-threshold 0.75 --fail-on-high

# Inspect an external .valence1 binary weight file
valence inspect weights/valence_small_zv_fulldev9.valence1
```

Example JSON output (`valence score --json`):

```json
{"schema":"valence.risk.v1","model":"small_52kb","band":"low","prob":0.1420,"prob_bps":1420,"prob_q16":9306,"warn_threshold":0.6500,"warn_threshold_bps":6500,"logit_q16":-98412,"mlp_q16":-41022,"odt_q16":-57390,"recommend_escalate":false,"files":1,"hunks":1,"truncation_flags":0,"elapsed_us":94}
```

### Embed as a zero-dependency Rust library

```rust
use valence::{ValenceProfile, score_unified_diff};

let diff = b"diff --git a/src/lib.rs b/src/lib.rs\n@@ -1,1 +1,1 @@\n-let x = 1;\n+let x = 2;\n";
let report = score_unified_diff(diff, ValenceProfile::Small)?;
println!("band={} prob_bps={} logit_q16={}", report.band.as_str(), report.prob_bps, report.logit_q16);
```

---

## Where this started

`valence` did not begin as a standard tabular ML repository. It started on a CPU-only machine with an intentionally stubborn question: *can a pure-integer Rust engine, small enough to live in L1/L2 cache and fast enough to run inside a git hook without being noticed, catch bug-inducing changes better than classic churn metrics and heavy neural code encoders?*

1. **Spinor (`spinor-cpu`, Dec 8, 2026):** The first prototype modeled code edits as complex phase interference and adversarial minimax games over small call graphs. Forward passes ran in `376 ns` on a single CPU core, and the first audit immediately exposed a real flaw: raising a guard's amplitude could actually *increase* saddle energy. Instead of hiding it behind a tuned test, we froze a strict real-world evaluation gate.
2. **ApacheJIT discipline (`G0`):** Every architecture candidate had to be evaluated on [ApacheJIT](https://zenodo.org/records/5907002) (`106,674` commits across 14 Apache Java repositories, strict temporal cutoff before July 2019, and 4 completely unseen test repositories: `cassandra`, `groovy`, `kafka`, `zookeeper`, `N=18,836`) with paired 1,000-bootstrap 95% confidence intervals against `log1p(lines_added)` (`0.7853` macro AUC).
3. **Holographic wave fields (`Spinor v0.4.0` / `UNIT_FHRR64`):** We replaced fragile graph heuristics with 64-channel unit-amplitude complex wave fields (`i128` inner products, zero `HashMap`, exact `O(64F)` file-level Shapley attribution) fused with quantized lexical features (`SPINOR04`). On strict inner leave-one-project-out validation, wave interference lifted pure geometry by `+0.0118` AUC with `0.0000` int8 quantization loss.
4. **VALENCE v1.0:** We combined diff geometry, a 256-entry periodic table of code atoms, structural bond-breakage detectors (orphaned deleted references, call arity jumps, guard/return/throw deltas, cross-file symbol drift), token entropy/JSD, and phase wave fields into a single `184`-feature pure-integer `Q10` extractor. Feeding those features into a fused `int8` `ReLU2` MLP + `512x6` branchless Oblivious Decision Tree forest + `256`-entry `u16` calibration LUT produced a `51.6 KiB` binary model (`Small`) and a `7.6 KiB` MLP-only binary (`Nano`) that run in microseconds and remain bit-exact across CPU and CUDA.
5. **Cross-language reality checks & `myelum`:** To test whether the features memorized Java syntax or captured real structural risk, we evaluated the frozen Java weights **zero-shot** (zero retraining) on `5,337` commits across Rust, Python, Go, TypeScript, and C, and replayed `310` real commits from `myelum` and `engram`. We also tested the same pure-integer philosophy on offline memory reranking in `myelum`, which clarified exactly where deterministic integer engines excel and where **VALENCE v2** needs a compact semantic encoder.

---

## Verified benchmarks

All benchmark JSON artifacts live in [`benchmarks/`](benchmarks/) and can be audited directly. Paired 95% confidence intervals use 1,000 paired bootstraps.

### 1. Unseen Java holdout (`ApacheJIT TEST4`, `N = 18,836` commits)

Held-out projects never seen during training: `cassandra`, `groovy`, `kafka`, `zookeeper`. `ModernBERT-base` (149M params, `max_len=2048`, FlexAttention + `torch.compile`) was fine-tuned for 3 full epochs on all `81,491` `DEV9*` commits (`193.7 min`, `10.65 GB` peak VRAM on L4 GPU). Sources: [`benchmarks/phase2b_test4_cascade_results.json`](benchmarks/phase2b_test4_cascade_results.json), [`benchmarks/phase3a_kamei14_results.json`](benchmarks/phase3a_kamei14_results.json), and [`benchmarks/phase3b_modernbert_2048_3ep_results.json`](benchmarks/phase3b_modernbert_2048_3ep_results.json).

| Model | Inputs | Footprint | Latency / commit | Macro AUC | Pooled AUC | Macro AP | Brier | R@20% LOC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VALENCE Small (Rust `VALENCE1`)** | Diff only | **51.6 KiB** | **0.090 ms** CPU (`2.4 us` infer) | **0.8268** | **0.8150** | **0.7068** | **0.1710** | **0.6690** |
| **VALENCE Nano (Rust `VALENCE1`)** | Diff only | **7.6 KiB** | **0.086 ms** CPU (`0.64 us` infer) | **0.8264** | **0.8147** | **0.7058** | **0.1735** | **0.6686** |
| `ModernBERT-base 149M` + `Kamei-14` | Diff (2048 tok) + Git history | ~300 MB bf16 | 12.80 ms L4 GPU (~143x slower) | 0.8145 | 0.7976 | 0.6945 | 0.1808 | 0.6557 |
| `ModernBERT-base 149M` + Churn | Diff (2048 tok) + Churn | ~300 MB bf16 | 12.80 ms L4 GPU (~143x slower) | 0.8034 | 0.7883 | 0.6721 | 0.1760 | 0.6541 |
| `UniXcoder-126M` (fine-tuned) | Diff text | ~500 MB | 2.55 ms L4 GPU (~28x slower) | 0.7945 | 0.7968 | 0.6536 | 0.1791 | 0.6564 |
| `Kamei-14` MLP (14 process metrics) | Git history | Float | Python | 0.7941 | 0.7832 | 0.6717 | 0.1945 | 0.6512 |
| `Kamei-14` LightGBM (14 process metrics) | Git history | Float | Python | 0.7925 | 0.7721 | 0.6737 | 0.1957 | 0.6508 |
| `Kamei-14` Logistic Regression | Git history | Float | Python | 0.7904 | 0.7833 | 0.6563 | 0.1928 | 0.6474 |
| `log1p(lines_added)` baseline | Diff size | 0 B | < 0.01 ms | 0.7853 | 0.7687 | 0.6462 | 0.2071 | 0.6399 |
| `ModernBERT-base 149M` (pure, 2048 tok) | Diff text | ~300 MB bf16 | 12.80 ms L4 GPU (~143x slower) | 0.7804 | 0.7840 | 0.6330 | 0.1803 | 0.6530 |

Key paired bootstrap deltas (`N = 18,836`):
- `VALENCE Small` vs `ModernBERT-base` (pure): **+0.0464 Macro AUC** `[+0.0397, +0.0534]` (**100.0%** win; `+0.0167` R@20% LOC) at ~143x lower latency on CPU vs L4 GPU.
- `VALENCE Small` vs `ModernBERT-base + Churn`: **+0.0233 Macro AUC** `[+0.0188, +0.0279]` (**100.0%** win).
- `VALENCE Small` vs `ModernBERT-base + Kamei-14`: **+0.0122 Macro AUC** `[+0.0078, +0.0165]` (**100.0%** win), using zero git history lookup and zero GPU.
- `VALENCE Small` vs `Kamei-14 LightGBM`: **+0.0343 Macro AUC** `[+0.0279, +0.0407]` (**100.0%** win).
- `VALENCE Small` vs `Kamei-14 LR`: **+0.0366 Macro AUC** `[+0.0318, +0.0418]` (**100.0%** win).
- `VALENCE Small` vs `UniXcoder-126M`: **+0.0324 Macro AUC** (`0.8268` vs `0.7945`) at ~28x lower latency on CPU vs L4 GPU.
- Per-project TEST4 AUC: `VALENCE Small` beats `ModernBERT-base` pure and `+ Churn` on all 4 held-out repos (`cassandra` `0.8178`, `groovy` `0.7843`, `kafka` `0.8704`, `zookeeper` `0.8348`), and beats `ModernBERT + Kamei-14` on 3 of 4 while matching `zookeeper` (`0.8348` vs `0.8352`).

### 2. Zero-shot multi-language transfer (`N = 5,337` commits, zero retraining)

Frozen Java-trained weights evaluated directly on 5 unseen languages (`clap` Rust, `pytest` Python, `caddy` Go, `vite` TypeScript, `libuv` C; 90-day right-censored SZZ, mean diff `9.0 KiB`). Neither `VALENCE` nor `ModernBERT-base` was ever trained on these languages. Sources: [`benchmarks/phase3c_multilang_results.json`](benchmarks/phase3c_multilang_results.json) (full neural + CPU run) and [`benchmarks/phase3c_cpu_results.json`](benchmarks/phase3c_cpu_results.json) (CPU-only run).

| Model | Macro AUC | Pooled AUC | Macro AP | Brier | R@20% LOC | Rust | Python | Go | TypeScript | C |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VALENCE Small (51.6 KiB, 0.594 ms CPU)** | **0.7199** | **0.7198** | 0.3803 | **0.1266** | **0.6340** | 0.7390 | 0.6648 | **0.7202** | 0.7141 | **0.7614** |
| **VALENCE Nano (7.6 KiB, 0.583 ms CPU)** | 0.7183 | 0.7185 | **0.3819** | 0.1270 | **0.6340** | 0.7367 | **0.6669** | 0.7160 | **0.7143** | 0.7576 |
| `ModernBERT-base 149M` + Churn (`22.56 ms` GPU) | 0.7055 | 0.7149 | 0.3279 | 0.2241 (`0.1327` raw) | 0.6176 (`0.6264` raw) | **0.7555** | 0.6365 | 0.6804 | 0.7110 | 0.7443 |
| `log1p(lines_added)` baseline | 0.7025 | 0.6971 | 0.3322 | 0.2503 | 0.6035 | 0.7431 | 0.6574 | 0.6762 | 0.6902 | 0.7457 |
| `ModernBERT-base 149M` pure (`22.56 ms` GPU) | 0.6907 | 0.6868 | 0.2841 | 0.1422 | 0.6187 | 0.7217 | 0.6397 | 0.6756 | 0.6833 | 0.7334 |
| `Kamei-14 LR` (Java zero-shot) | 0.6850 | 0.6860 | 0.3169 | 0.1396 | 0.5970 | 0.6809 | 0.6265 | 0.6856 | 0.6986 | 0.7332 |
| `Kamei-14 LightGBM` (Java zero-shot) | 0.6759 | 0.6944 | 0.3284 | 0.1330 | 0.6155 | 0.6242 | 0.6317 | 0.6915 | 0.7138 | 0.7184 |
| `nf` (files changed) | 0.6195 | 0.6475 | 0.2737 | 0.2474 | 0.6013 | 0.5401 | 0.6273 | 0.6345 | 0.6593 | 0.6363 |

Key paired bootstrap deltas (`N = 5,337`, 1,683 commits/s single-threaded CPU, `7.94 us` pure inference for Small / `2.26 us` for Nano):
- `VALENCE Small` vs `ModernBERT-base + Churn`: **+0.0141 Macro AUC** `[+0.0028, +0.0249]` (**99.0%** win; `ModernBERT` win `1.0%`) at ~38x lower latency (`0.594 ms` CPU vs `22.56 ms` L4 GPU).
- `VALENCE Small` vs `Kamei-14 LightGBM`: **+0.0440 Macro AUC** `[+0.0295, +0.0583]` (**100.0%** win).
- `VALENCE Small` vs `Kamei-14 LR`: **+0.0351 Macro AUC** `[+0.0244, +0.0450]` (**100.0%** win).
- `VALENCE Small` vs `log1p(lines_added)`: **+0.0175 Macro AUC** `[+0.0066, +0.0270]` (**100.0%** win; `+0.0265` R@20% LOC, `99.4%` win).
- **Honest Rust (`clap`) caveat:** `ModernBERT-base + Churn` edges out `VALENCE Small` on Rust `clap` (`0.7555` vs `0.7390`, with `log1p(lines_added)` at `0.7431`), while `VALENCE Small`/`Nano` lead on the other 4 languages (`Python`, `Go`, `TypeScript`, `C`) and win overall Macro AUC, Pooled AUC, Macro AP, Brier, and R@20% LOC.
- **Zero-shot vs in-repo `Kamei-14`:** Even when `Kamei-14` is trained in-repo on the chronological first 50% of each target repository, zero-shot `VALENCE Small` still beats it on the same second-half test split across all 5 languages (`Rust` `0.6994` vs `0.6479`, `Python` `0.7873` vs `0.6852`, `Go` `0.7046` vs `0.5871`, `TypeScript` `0.7165` vs `0.6900`, `C` `0.7801` vs `0.7419`).

#### Neural cascade test & diff-risk architecture freeze

To test whether escalating uncertain diffs from `VALENCE Small` to `ModernBERT-base 149M` justifies a GPU second stage, we evaluated `DEV9*`-fitted cascade fusion from `0%` to `100%` escalation:

| Benchmark | `VALENCE Small` (CPU) | `Cascade 100%` (`VALENCE` + `ModernBERT` GPU) | Paired 95% CI (`Cascade 100% - VALENCE`) | Latency cost |
| :--- | ---: | ---: | ---: | ---: |
| `ApacheJIT TEST4` (`N = 18,836`) | `0.8268` Macro AUC (`0.1710` Brier) | `0.8265` Macro AUC (`0.1640` Brier, `0.6694` R@20%) | **`-0.0003`** `[-0.0015, +0.0008]` (noise) | `0.090 ms` -> `12.89 ms` (~144x slower) |
| 5-Language Zero-Shot (`N = 5,337`) | `0.7199` Macro AUC (`0.1266` Brier) | `0.7202` Macro AUC (`0.1324` Brier, `0.6394` R@20%) | **`+0.0004`** `[-0.0022, +0.0033]` (`-0.69` DS) | `0.594 ms` -> `23.16 ms` (~39x slower) |

- On `TEST4`, `20%` escalation is also statistically indistinguishable from zero (`+0.0003` Macro AUC, `[-0.0007, +0.0013]`), and even an offline GPU + git-history mega-stack (`ModernBERT + VALENCE-184 + Kamei-14`) only reaches `0.8278` Macro AUC (`0.8182` Pooled AUC, `0.7110` Macro AP) while degrading Brier (`0.1784`) and R@20% LOC (`0.6634`).
- **Conclusion:** Adding a 149M-parameter, 2048-token GPU transformer adds zero statistically significant Macro AUC gain even at 100% escalation. **Diff-level defect risk is frozen at `VALENCE v1.0`** (`51.6 KiB` / `7.6 KiB`, pure-integer CPU).

### 3. Real Rust edit-time replay (`myelum` + `engram`)

Replayed strictly chronologically offline across `310` non-merge Rust commits (`278` right-censored) and `3,495` single-file edits:
- **Accuracy:** `0.7889` pooled / **`0.7945` right-censored AUC** zero-shot (vs Churn `0.7587`, `nf` `0.7363`), with **9/9** right-censored top-risk hits genuinely bug-inducing (3 to 54 subsequent fixes each).
- **Trivial-edit silence:** **0.0%** false `high` alarms (`>= 0.65`) across all tiny (`<= 10` LOC), test-only, and doc-only edits.
- **Latency:** **`117.6 us`** warm p50 end-to-end per single-file edit (`2.54 us` pure inference for Small; `0.67 us` for Nano).

---

## Architecture & invariants

```text
raw unified diff (bounded <= 2 MiB UTF-8 safe)
  │
  ├─► 184 pure-integer Q10 features (zero floats, zero regex, zero HashMap)
  │     ├── Atom periodic table (256 slots: keywords, ops, verbs, identifiers, guards)
  │     ├── Structural bond breakage (orphan deletes, arity jumps, return/throw deltas)
  │     ├── Hunk & file geometry (spread, concentration, role mix, edit density)
  │     ├── Entropy, JSD, LZ-style complexity & subword statistics
  │     └── 64-channel integer phase-wave interference fields
  │
  ├─► Branch A: int8 MLP (184 -> 32 ReLU2 -> 1) in Q8/Q16 fixed point
  ├─► Branch B: 512 x depth-6 branchless int8 Oblivious Decision Trees (Small only)
  └─► Q16 linear fusion -> 256-entry u16 calibration LUT -> Low / Uncertain / High
```

### Engineering guarantees

- **Zero dependencies:** `Cargo.toml` has empty `[dependencies]` and `[dev-dependencies]`. Nothing is fetched from crates.io or the network.
- **Denied `unsafe`, zero panics:** `#![deny(unsafe_code)]` across the crate (`#![forbid(unsafe_code)]` in the CLI; only 3 runtime CPUID-guarded SIMD target-feature calls in `src/simd_x86.rs`, disabled cleanly via `--no-default-features`), with `unwrap_used = "deny"`, `expect_used = "deny"`, `panic = "deny"`.
- **Zero floating-point math:** All feature extraction, standardization, MLP dot products, ODT traversal, fusion, and calibration run exclusively in `i8`/`i16`/`i32`/`i64`/`u16`/`u32`/`u64`/`u128`.
- **Fail-closed binary codec & SHA-256 verification:** The `VALENCE1` parser rejects bad magic, unknown flags, dimension overflows, trailing bytes, or corrupt spans without panicking. Embedded weights are verified against pinned digests (`small_52kb`: `12282c4da2e75a29b43f193c82ed93b0d188cd775ea90e5894ff1272af38424e`; `nano_8kb`: `caa302e6977ed28ee5bd32b121a38c83cefbba7f368c7e22516bca3bf4b1fd8f`).
- **Bit-exact CUDA `sm_89` kernel:** [`cuda/valence_sm89.cu`](cuda/valence_sm89.cu) implements the exact 3-part `__dp4a` integer split + branchless ODT + LUT256 pipeline with `0 LSB` difference against Rust:

```sh
nvcc -O3 -arch=sm_89 -std=c++17 cuda/valence_sm89.cu -o valence_sm89
```

---

## Honest limitations & roadmap

- **Statistical risk, not formal verification:** `valence` flags structurally risky diffs; it is not a compiler, linter, or proof checker. Treat it as an advisory/shadow signal or Stage-0 triage filter before deeper review.
- **Upper LUT saturation on huge diffs:** The calibrated `LUT256` clamps `prob_bps` at `9320` on massive (>2,000 LOC) milestone commits. Use `logit_q16` when ranking commits inside the top tail.
- **Diff-risk frozen at v1.0; semantic scope moves to v2:** Pure-integer structural and lexical features saturate diff-level defect risk (100% cascade fusion with `ModernBERT-base 149M` adds `-0.0003` Macro AUC on `TEST4` and `+0.0004` on 5 unseen languages), so diff-risk remains frozen at `VALENCE v1.0`. Detecting free-form semantic contradictions with zero lexical or symbol overlap under strict local latency budgets is the separate goal of **VALENCE v2** (compact semantic retrieval and reranking).

---

## Verification & benchmarks

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo nextest run --locked
cargo deny --locked check

# Run the warm in-process single-file latency benchmark (length-prefixed diffs on stdin)
cargo run --release --example bench_diffs < diffs.stream
```

---

## Part of the `myelum` ecosystem

`valence` is a standalone flagship engine in the [myelum](https://github.com/myelum) organization and integrates into [myelum/myelum](https://github.com/myelum/myelum) as an optional offline risk guard.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
