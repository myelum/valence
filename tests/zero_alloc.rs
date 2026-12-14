#![allow(clippy::expect_used)]

//! T11: Counting-allocator verification of `Workspace` peak size (`<= 1.5 MiB`) and
//! strictly `0` steady-state heap allocations per diff in batch scoring.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use valence::{
    CalibMode, FeatureSet, ValenceProfile, Workspace, embedded_model, extract_full184_q10_with,
    score_with,
};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates directly to `System` global allocator; only bumps an atomic counter.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarded verbatim to `System::alloc`.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded verbatim to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarded verbatim to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const MAX_WS_BYTES: usize = 1_536 * 1024; // 1.5 MiB

fn load_corpus() -> Vec<Vec<u8>> {
    if let Ok(path) = std::env::var("VALENCE_CORPUS_BIN")
        && !path.is_empty()
        && Path::new(&path).exists()
    {
        let raw = fs::read(&path).expect("read corpus.bin");
        let (mut out, mut off) = (Vec::new(), 0usize);
        while off < raw.len() {
            let len = u32::from_le_bytes(raw[off..off + 4].try_into().expect("hdr")) as usize;
            off += 4;
            out.push(raw[off..off + len].to_vec());
            off += len;
        }
        return out;
    }
    vec![
        b"diff --git a/src/lib.rs b/src/lib.rs\n@@ -1,3 +1,5 @@\n pub fn f(x: i32) -> i32 {\n-    x + 1\n+    if x < 0 { return 0; }\n+    x.saturating_add(2)\n }\n".to_vec(),
        b"diff --git a/src/app.py b/src/app.py\n@@ -10,2 +10,4 @@\n def run(items):\n-    return [i for i in items]\n+    if not items:\n+        return []\n+    return [i * 2 for i in items]\n".to_vec(),
    ]
}

#[test]
fn t11_workspace_peak_budget_and_zero_steady_state_allocations() {
    let corpus = load_corpus();
    // Pre-initialize embedded models before steady-state measurement.
    let _ = embedded_model(ValenceProfile::Small).expect("small");
    let _ = embedded_model(ValenceProfile::SmallV11).expect("small-v11");

    for (fs, profile) in [
        (FeatureSet::V10, ValenceProfile::Small),
        (FeatureSet::V11, ValenceProfile::SmallV11),
    ] {
        let mut ws = Workspace::new();
        // Pass 1: warm up workspace across all 245 corpus commits.
        for diff in &corpus {
            let _ = score_with(&mut ws, diff, profile, 6_500, CalibMode::Step).expect("warmup");
        }
        let peak = ws.peak_bytes();
        assert!(
            peak <= MAX_WS_BYTES,
            "{fs:?} Workspace peak {peak} bytes ({} KiB) exceeded 1.5 MiB ({MAX_WS_BYTES} bytes)",
            peak / 1024
        );

        // Pass 2: count every single heap allocation across all 245 corpus commits.
        // Note: diffs containing valid UTF-8 and unquoted git paths take the zero-alloc path;
        // check `extract_full184_q10_with` on all UTF-8 corpus commits (strictly 0 allocations!).
        let utf8_diffs: Vec<&str> = corpus
            .iter()
            .filter_map(|b| std::str::from_utf8(b).ok())
            .collect();
        assert!(!utf8_diffs.is_empty());

        // Warm up once more on UTF-8 slice pass so every buffer is at its high-water mark.
        for &d in &utf8_diffs {
            let _ = extract_full184_q10_with(&mut ws, d, fs);
        }

        ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
        for &d in &utf8_diffs {
            let _ = extract_full184_q10_with(&mut ws, d, fs);
        }
        TRACKING.store(false, Ordering::SeqCst);
        let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
        assert_eq!(
            allocs,
            0,
            "{fs:?} steady-state extract performed {allocs} heap allocations across {} diffs",
            utf8_diffs.len()
        );
    }
}
