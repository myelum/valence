#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use valence::*;

fn sample_tiny_model(act_mode: ActMode) -> ValenceModel {
    let layer = MlpLayerI8::try_new(
        4,
        2,
        act_mode,
        16,
        1024,
        vec![
            10, -5, 4, 2, // hidden 0
            -8, 12, 6, -3, // hidden 1
        ],
        vec![128, -64],
    )
    .expect("valid layer");
    let mlp = MlpI8::try_new(
        4,
        vec![0, 512, -512, 1024],
        vec![65_536, 65_536, 65_536, 32_768],
        vec![layer],
        vec![20, -15],
        50,
        65_536,
        8,
    )
    .expect("valid mlp");
    let odt = OdtForestI8::try_new(
        2,
        -16_384,
        64,
        0,
        vec![
            OdtTreeI8::try_new(vec![0, 2], vec![500, 0], vec![-20, 10, 30, 80]).expect("tree 0"),
            OdtTreeI8::try_new(vec![1, 3], vec![1000, 1000], vec![5, -10, 15, -25])
                .expect("tree 1"),
        ],
    )
    .expect("valid odt");
    let vocab = VocabI8::try_new(65_536, vec![12, -8, 24, -16, 4, -4, 30, -30]).expect("vocab");
    ValenceModel::try_new(
        4,
        FusionQ16 {
            bias_q16: 4096,
            mlp_mu_q16: 0,
            mlp_w_q16: 32_768,
            odt_mu_q16: 0,
            odt_w_q16: 32_768,
            voc_mu_q16: 0,
            voc_w_q16: 16_384,
        },
        Some(mlp),
        Some(odt),
        Some(vocab),
        CalibLut256::linear_default(),
    )
    .expect("valid model")
}

#[test]
fn atoms_periodic_table_and_pack_unpack_roundtrip() {
    assert_eq!(keyword_atom("if"), Some(1));
    assert_eq!(keyword_atom("Long"), Some(64));
    assert_eq!(keyword_atom("notAKeyword"), None);
    assert_eq!(op_atom("=="), 65);
    assert_eq!(op_atom("->"), 71);
    assert_eq!(op_atom("@"), 105);
    assert_eq!(op_atom("???"), 106);
    assert_eq!(verb_atom("lock"), Some(113));
    assert_eq!(verb_atom("write"), Some(120));
    assert_eq!(verb_atom("flush"), Some(131));
    assert_eq!(verb_atom("start"), Some(149));
    assert_eq!(verb_atom("end"), Some(149));
    assert_eq!(verb_atom("err"), Some(159));
    assert_eq!(verb_atom("stack"), Some(159));
    assert_eq!(number_atom("0"), 249);
    assert_eq!(number_atom("1"), 250);
    assert_eq!(number_atom("3.14"), 251);
    assert_eq!(number_atom("42"), 252);
    assert_eq!(number_atom("1024"), 253);
    assert!(is_guard_word("ReentrantLock"));
    assert!(!is_guard_word("recordCount"));

    let mut parts = Vec::new();
    split_camel_lower("HTTPResponse200_bufSize", &mut parts);
    assert_eq!(parts, vec!["http", "response", "200", "buf", "size"]);

    let const_id = ident_to_atom("FOO_BAR", false, false, &mut parts);
    assert!((161..=168).contains(&const_id));
    let type_id = ident_to_atom("ZebraWidget", false, false, &mut parts);
    assert!((169..=184).contains(&type_id));
    let dot_call = ident_to_atom("quux", true, true, &mut parts);
    assert!((185..=200).contains(&dot_call));
    let bare_call = ident_to_atom("quux", false, true, &mut parts);
    assert!((201..=216).contains(&bare_call));
    let field_id = ident_to_atom("quux", true, false, &mut parts);
    assert!((217..=232).contains(&field_id));
    let local_id = ident_to_atom("quux", false, false, &mut parts);
    assert!((233..=248).contains(&local_id));

    let tok = AtomToken::pack(
        149,
        AtomPolarity::Added,
        AtomMeta {
            d_ind: 9,
            d_ctrl: 13,
            role: 5,
            has_guard: true,
            next_eq: false,
            next_lparen: true,
        },
    );
    assert_eq!(tok.atom_id(), 149);
    assert_eq!(tok.polarity(), AtomPolarity::Added as u8);
    assert_eq!(tok.shell_byte(), (9u8) | (13u8 << 4));
    assert_eq!(tok.flags(), 5 | 8 | 32);
}

#[test]
fn codec_roundtrip_and_fail_closed_validation() {
    let model = sample_tiny_model(ActMode::Relu2);
    let bytes = encode_model(&model);
    let decoded = decode_model(&bytes).expect("valid VALENCE1 payload");
    assert_eq!(decoded, model);

    // Bad magic
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert_eq!(decode_model(&bad_magic), Err(ValenceError::InvalidMagic));

    // Unsupported version
    let mut bad_ver = bytes.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        decode_model(&bad_ver),
        Err(ValenceError::UnsupportedVersion(99))
    );

    // Unknown flags
    let mut bad_flags = bytes.clone();
    bad_flags[12..16].copy_from_slice(&0x80u32.to_le_bytes());
    assert_eq!(
        decode_model(&bad_flags),
        Err(ValenceError::UnknownFlags(0x80))
    );

    // Non-zero reserved bytes
    let mut bad_res = bytes.clone();
    bad_res[18..20].copy_from_slice(&1u16.to_le_bytes());
    assert!(matches!(
        decode_model(&bad_res),
        Err(ValenceError::InvalidDimension(_))
    ));

    // Truncated payload
    assert!(matches!(
        decode_model(&bytes[..bytes.len() - 1]),
        Err(ValenceError::Truncated { .. })
    ));

    // Trailing bytes
    let mut trailing = bytes.clone();
    trailing.push(0xAA);
    assert_eq!(decode_model(&trailing), Err(ValenceError::TrailingBytes(1)));

    // Invalid ODT feature index >= n_features (enforced at both constructor and codec!)
    let bad_tree = OdtTreeI8::try_new(vec![4, 2], vec![500, 0], vec![1, 2, 3, 4]).unwrap();
    let bad_odt = OdtForestI8::try_new(2, 0, 1, 0, vec![bad_tree]).unwrap();
    assert_eq!(
        ValenceModel::try_new(
            4,
            FusionQ16::default(),
            None,
            Some(bad_odt),
            None,
            CalibLut256::linear_default(),
        ),
        Err(ValenceError::InvalidFeatureIndex {
            fcol: 4,
            n_features: 4
        })
    );

    // Malformed constructor arguments fail closed before inference is ever reachable
    assert!(MlpLayerI8::try_new(4, 2, ActMode::Relu, 16, 1, vec![0; 3], vec![0; 2]).is_err());
    assert!(MlpLayerI8::try_new(4, 2, ActMode::Relu, 32, 1, vec![0; 8], vec![0; 2]).is_err());
    assert!(OdtTreeI8::try_new(vec![0, 1], vec![0], vec![0; 4]).is_err());
    assert!(OdtTreeI8::try_new(vec![0, 1], vec![0, 0], vec![0; 3]).is_err());
    assert!(VocabI8::try_new(65_536, vec![1, 2, 3]).is_err());
    assert_eq!(
        CalibLut256::try_new(0, 0, [0; 256]),
        Err(ValenceError::InvalidSpan(0))
    );

    // Corrupt serialized calib span_q16 -> decode fails closed
    let mut bad_span = bytes.clone();
    // Header=20B, Fusion=28B, lo_q16=4B -> span_q16 at offset 52..56
    bad_span[52..56].copy_from_slice(&0i32.to_le_bytes());
    assert_eq!(decode_model(&bad_span), Err(ValenceError::InvalidSpan(0)));

    // Non-monotone calibration LUT fails closed at both constructor and codec!
    let mut non_mono_lut = [100u16; 256];
    non_mono_lut[42] = 500;
    non_mono_lut[43] = 499;
    assert_eq!(
        CalibLut256::try_new(-65_536, 131_072, non_mono_lut),
        Err(ValenceError::NonMonotoneCalibLut {
            idx: 43,
            prev: 500,
            next: 499,
        })
    );
    let mut bad_lut = bytes.clone();
    // LUT u16[0..256] starts at offset 56; set lut[10] = 3000 (> lut[9]=2313), lut[11] = 2999
    bad_lut[56 + 20..56 + 22].copy_from_slice(&3000u16.to_le_bytes());
    bad_lut[56 + 22..56 + 24].copy_from_slice(&2999u16.to_le_bytes());
    assert_eq!(
        decode_model(&bad_lut),
        Err(ValenceError::NonMonotoneCalibLut {
            idx: 11,
            prev: 3000,
            next: 2999,
        })
    );
}

#[test]
fn calib_interp_knot_identity_monotonicity_tails_and_extremes() {
    let small = embedded_model(ValenceProfile::Small).expect("small model");
    let nano = embedded_model(ValenceProfile::Nano).expect("nano model");
    let ramp = CalibLut256::linear_default();
    let mut custom_arr = [0u16; 256];
    for (i, slot) in custom_arr.iter_mut().enumerate() {
        *slot = (1_000 + (i as u32 * 60_000) / 255) as u16;
    }
    let custom = CalibLut256::try_new(-255_000, 510_000, custom_arr).expect("monotone custom lut");

    for lut in [small.calib(), nano.calib(), &ramp, &custom] {
        // 1. Exact bit-identity across all 256 knots!
        for k in 0u8..=255u8 {
            let xk = i32::try_from(lut.knot_q16(k)).expect("knot in i32");
            let step_v = lut.lookup(xk);
            let interp_v = lut.lookup_interp(xk);
            assert_eq!(
                step_v,
                lut.lut_u16()[usize::from(k)],
                "step knot {k} mismatch at x={xk}"
            );
            assert_eq!(
                interp_v,
                step_v,
                "interp knot {k} mismatch at x={xk} (span={})",
                lut.span_q16()
            );
            assert_eq!(lut.lookup_mode(xk, CalibMode::Step), step_v);
            assert_eq!(lut.lookup_mode(xk, CalibMode::Interp), interp_v);
        }

        // 2. Monotonicity across 65,536 points spanning [lo - span, hi + span] + i32 extremes!
        let lo = i64::from(lut.lo_q16());
        let span = i64::from(lut.span_q16());
        let hi = lo + span;
        let sweep_lo = (lo - span).max(i64::from(i32::MIN));
        let sweep_hi = (hi + span).min(i64::from(i32::MAX));
        let mut prev_s = i32::MIN;
        let mut prev_step = lut.lookup(prev_s);
        let mut prev_interp = lut.lookup_interp(prev_s);
        for i in 0..=65_536i64 {
            let s64 = sweep_lo + ((sweep_hi - sweep_lo) * i) / 65_536;
            let s = s64 as i32;
            let v_step = lut.lookup(s);
            let v_interp = lut.lookup_interp(s);
            if s >= prev_s {
                assert!(
                    v_step >= prev_step,
                    "step non-monotone at {prev_s}->{s}: {prev_step}->{v_step}"
                );
                assert!(
                    v_interp >= prev_interp,
                    "interp non-monotone at {prev_s}->{s}: {prev_interp}->{v_interp}"
                );
            }
            prev_s = s;
            prev_step = v_step;
            prev_interp = v_interp;
        }
        for &ext in &[
            i32::MIN,
            i32::MIN + 1,
            -10_000_000,
            (lo - 1) as i32,
            lo as i32,
            (lo + 1) as i32,
            0,
            (hi - 1) as i32,
            hi as i32,
            (hi + 1) as i32,
            10_000_000,
            i32::MAX - 1,
            i32::MAX,
        ] {
            let _ = lut.lookup(ext);
            let _ = lut.lookup_interp(ext);
        }
        assert!(lut.lookup_interp(i32::MIN) <= lut.lut_u16()[0]);
        assert!(lut.lookup_interp(i32::MAX) >= lut.lut_u16()[255]);
    }

    // 3. Tail saturation flag catches out-of-range logits AND terminal isotonic plateaus.
    assert!(!ramp.is_tail_saturated(0));
    assert!(ramp.is_tail_saturated(ramp.lo_q16()));
    assert!(ramp.is_tail_saturated(ramp.lo_q16() + ramp.span_q16()));
    // Shipped Small plateau starts at index 252 (knot_q16(252) == 144_326).
    let small_cal = small.calib();
    assert_eq!(small_cal.knot_q16(252), 144_326);
    assert!(!small_cal.is_tail_saturated(0));
    assert!(small_cal.is_tail_saturated(144_326));
    assert!(small_cal.is_tail_saturated(i32::MAX));
    // Above hi, Interp strictly lifts probability above the clamped Step ceiling 61_081.
    assert_eq!(small_cal.lookup(i32::MAX), 61_081);
    assert!(small_cal.lookup_interp(i32::MAX) > 61_081);
}

#[test]
fn inference_exact_arithmetic_relu_relu2_odt_vocab_and_extremes() {
    let m_relu = sample_tiny_model(ActMode::Relu);
    let m_relu2 = sample_tiny_model(ActMode::Relu2);
    let x_q10 = [1024i16, 1536, -512, 3072];
    let mlp = m_relu.mlp().unwrap();
    let mut x_std = [0i16; 4];
    standardize_q10_to_q8(&x_q10, mlp.mu_q10(), mlp.inv_sd_q16(), &mut x_std).unwrap();
    assert_eq!(x_std, [256, 256, 0, 256]);

    let (raw_r, q16_r) = eval_mlp_prestd(&x_std, mlp).unwrap();
    assert_eq!(raw_r, 605);
    assert_eq!(q16_r, 154_880);

    let (raw_r2, q16_r2) = eval_mlp_prestd(&x_std, m_relu2.mlp().unwrap()).unwrap();
    assert_eq!(raw_r2, 110);
    assert_eq!(q16_r2, (110 * 65_536 + 128) >> 8);

    let (odt_raw, odt_q16) = eval_odt_forest(&x_q10, m_relu.odt().unwrap()).unwrap();
    assert_eq!(odt_raw, 5);
    assert_eq!(odt_q16, -16_064);

    // Wrong feature lengths fail closed at every public scoring boundary!
    assert_eq!(
        standardize_q10_to_q8(&[0; 3], mlp.mu_q10(), mlp.inv_sd_q16(), &mut x_std),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 3
        })
    );
    assert_eq!(
        eval_mlp_prestd(&[], mlp),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 0
        })
    );
    assert_eq!(
        eval_mlp_prestd(&[0; 5], mlp),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 5
        })
    );
    assert!(eval_odt_forest(&[], m_relu.odt().unwrap()).is_err());
    assert_eq!(
        score_features_q10(&m_relu, &[], &[]),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 0
        })
    );
    assert_eq!(
        score_features_q10(&m_relu, &[0; 5], &[]),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 5
        })
    );
    assert_eq!(
        score_prestd(&m_relu, &x_q10, &[0; 3], &[]),
        Err(ValenceError::FeatureDimMismatch {
            expected: 4,
            got: 3
        })
    );

    // Extreme i16 inputs (including +-16384 and i16::MIN/MAX) match CUDA 3-part dp4a split bit-for-bit!
    let extreme = [i16::MIN, -16_384, 16_384, i16::MAX];
    let sc_ext = score_prestd(&m_relu, &extreme, &extreme, &[]).unwrap();
    assert!(sc_ext.mlp_raw_i32 != 0 || sc_ext.odt_raw_i32 != 0);
    for v in i16::MIN..=i16::MAX {
        let lo = i32::from((v & 0x3F) as i8);
        let mid = i32::from(((v >> 6) & 0x3F) as i8);
        let hi = i32::from((v >> 12) as i8);
        assert_eq!((hi << 12) + (mid << 6) + lo, i32::from(v));
    }

    // Vocab with single entry -> sign * w[slot] * scale_q16
    let voc = m_relu.vocab().unwrap();
    assert_eq!(eval_vocab_i8(&[(2u64, 3u16)], voc), 24 * 65_536);
    assert_eq!(
        eval_vocab_i8(&[(2u64 | (1u64 << 63), 3u16)], voc),
        -24 * 65_536
    );

    let sc = score_features_q10(&m_relu, &x_q10, &[(2u64, 3u16)]).unwrap();
    assert_eq!(sc.mlp_raw_i32, 605);
    assert_eq!(sc.odt_raw_i32, 5);
    assert!(sc.prob_u16 >= 32_768 && sc.buggy_decision);

    assert_eq!(isqrt_u128(0), 0);
    assert_eq!(isqrt_u128(1), 1);
    assert_eq!(isqrt_u128(1_000_000_000_000), 1_000_000);
}

#[test]
fn extract_valence_bonds_atom_entropy_and_sequence() {
    let diff = "\
diff --git a/src/org/apache/demo/LedgerWriter.java b/src/org/apache/demo/LedgerWriter.java
@@ -10,6 +10,8 @@ public class LedgerWriter {
     public void flushBatch(int mode) {
-        staleCursor = openCursor(batchId);
-        commitSegment(staleCursor, mode);
+        int unusedLocal = 42;
+        commitSegment(activeCursor, mode, true);
+        if (activeCursor == null) {
+            throw new IllegalStateException();
+        }
         logCursor(staleCursor);
     }
diff --git a/src/org/apache/demo/LedgerReader.java b/src/org/apache/demo/LedgerReader.java
@@ -20,3 +20,3 @@ public class LedgerReader {
     public void readBatch() {
         inspect(staleCursor);
     }
";
    let ext = extract_valence_diff(diff);
    assert_eq!(ext.files_seen, 2);
    assert_eq!(ext.hunks_seen, 2);
    assert!(ext.tot_atom_add > 10);
    assert!(ext.tot_atom_del > 5);
    assert!(ext.tot_atom_ctx > 5);
    assert_eq!(ext.atom_seq[0].atom_id(), ATOM_FILE_BOUNDARY);
    assert_eq!(ext.atom_seq[1].atom_id(), ATOM_HUNK_BOUNDARY);
    assert!(ext.novel_q10[0] > 0, "orphan_del_ctx > 0");
    assert!(ext.novel_q10[2] > 0, "orphan_xfile > 0");
    assert!(ext.novel_q10[4] > 0, "orphan_lhs_del > 0");
    assert!(ext.novel_q10[5] > 0, "unused_add_def > 0");
    assert!(ext.novel_q10[7] > 0, "arity_break_sum > 0");
    assert_eq!(ext.novel_q10[9], 1024, "arity_max_jump == 1.0 in Q10");
    assert!(ext.novel_q10[15] > 0, "ret_throw_delta > 0");
    assert!(ext.novel_q10[16] > 0, "h1_add > 0");
    assert!(ext.novel_q10[19] > 0, "h2_add > 0");
    assert!(ext.novel_q10[22] > 0, "jsd_add_del > 0");
    assert!(ext.novel_q10[24] > 0, "l1_add_del > 0");
    assert!(ext.novel_q10[26] > 0, "lz_a > 0");
    assert!(ext.novel_q10[31] > 0, "line_ent > 0");

    let empty = extract_valence_diff("");
    assert_eq!(empty.novel_q10, [0i16; VALENCE_NOVEL_DIM]);
    assert!(empty.atom_seq.is_empty());
}

#[test]
fn extract_utf8_multibyte_triple_plus_minus_and_dos_caps() {
    let utf8_diff = "\
diff --git a/src/Demo.java b/src/Demo.java
@@ -1,2 +1,3 @@
+é
+int café = 1; // naïve λ
-int oldVal = 2;
";
    let ext = extract_valence_diff(utf8_diff);
    assert_eq!(ext.files_seen, 1);
    assert_eq!(ext.hunks_seen, 1);
    assert!(ext.tot_atom_add > 0);
    assert!(ext.tot_atom_del > 0);

    // Inside a hunk, added `++ counter;` (`+++ counter;`) and removed `-- counter;` (`--- counter;`)
    // must be scored as changed lines, not dropped as diff headers.
    let triple_diff = "\
diff --git a/src/Counter.java b/src/Counter.java
@@ -5,2 +5,2 @@
--- counter;
+++ counter;
";
    let ext2 = extract_valence_diff(triple_diff);
    assert!(ext2.tot_atom_add > 0, "added `++ counter;` preserved");
    assert!(ext2.tot_atom_del > 0, "deleted `-- counter;` preserved");

    // Deeply nested calls (would be quadratic without O(L) paren precomputation) finish instantly.
    let mut nested = String::from("diff --git a/src/Nest.java b/src/Nest.java\n@@ -1,1 +1,1 @@\n+");
    for _ in 0..400 {
        nested.push_str("foo(");
    }
    nested.push_str("bar");
    for _ in 0..400 {
        nested.push_str(", x)");
    }
    nested.push('\n');
    let ext_nest = extract_valence_diff(&nested);
    assert!(ext_nest.tot_atom_add > 0);
    assert!(!ext_nest.is_feature_truncated());

    // Truncation flags report line-byte, changed-line, total-line, and prod-file exhaustion explicitly.
    let mut over_line = String::from("diff --git a/src/A.java b/src/A.java\n@@ -0,0 +1 @@\n+");
    over_line.push_str(&" ".repeat(MAX_LINE_BYTES));
    over_line.push_str("return x;\n");
    let ext_ol = extract_valence_diff(&over_line);
    assert_ne!(ext_ol.truncated_flags & TRUNC_LINE_BYTES, 0);
    assert!(ext_ol.is_feature_truncated());

    let mut over_chg = String::from("diff --git a/src/A.java b/src/A.java\n@@ -0,0 +1,4005 @@\n");
    for _ in 0..4005 {
        over_chg.push_str("+int x = 1;\n");
    }
    let ext_oc = extract_valence_diff(&over_chg);
    assert_ne!(ext_oc.truncated_flags & TRUNC_CHANGED_LINES, 0);
    assert_ne!(ext_oc.truncated_flags & TRUNC_ATOM_SEQ, 0);
    assert!(ext_oc.is_feature_truncated());

    // Total line cap stops traversal immediately (no scanning past MAX_TOTAL_SCAN_LINES).
    let mut over_tot = String::from("diff --git a/src/A.java b/src/A.java\n@@ -1,1 +1,1 @@\n");
    for _ in 0..(MAX_TOTAL_SCAN_LINES + 500) {
        over_tot.push_str(" ctx\n");
    }
    let ext_ot = extract_valence_diff(&over_tot);
    assert_ne!(ext_ot.truncated_flags & TRUNC_TOTAL_LINES, 0);
    assert!(ext_ot.is_feature_truncated());

    // git format-patch footer after a completed hunk must not be scored as deleted code.
    let base_diff = "\
diff --git a/src/A.java b/src/A.java
@@ -1 +1 @@
-oldValue = 1;
+newValue = 2;
";
    let with_footer = format!("{base_diff}-- \n2.39.0\n");
    assert_eq!(
        extract_valence_diff(base_diff),
        extract_valence_diff(&with_footer),
        "format-patch footer after exhausted hunk must not alter extraction"
    );
}

#[test]
fn embedded_weights_match_magic_sha256_and_decode_cleanly() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    for (profile, expected_len, expect_odt, expect_fs) in [
        (ValenceProfile::Small, 52_810usize, true, FeatureSet::V10),
        (ValenceProfile::Nano, 7_742usize, false, FeatureSet::V10),
        (ValenceProfile::SmallV11, 52_810usize, true, FeatureSet::V11),
        (ValenceProfile::NanoV11, 7_742usize, false, FeatureSet::V11),
    ] {
        let raw = embedded_weight_bytes(profile);
        assert_eq!(
            raw.len(),
            expected_len,
            "byte size mismatch for {profile:?}"
        );
        assert_eq!(
            &raw[0..8],
            &VALENCE1_MAGIC,
            "magic mismatch for {profile:?}"
        );
        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        assert_eq!(version, VALENCE1_VERSION);
        assert_eq!(
            sha256_hex(raw),
            expected_weight_sha256(profile),
            "SHA-256 mismatch for {profile:?}"
        );

        let model = embedded_model(profile).expect("embedded model decodes");
        assert_eq!(usize::from(model.n_features()), VALENCE_FULL_DIM);
        assert_eq!(model.feature_set(), expect_fs);
        assert!(model.mlp().is_some());
        assert_eq!(model.odt().is_some(), expect_odt);
    }
}

#[test]
fn corrupt_weight_blobs_fail_closed_without_panicking() {
    assert!(decode_model(&[]).is_err());
    assert!(decode_model(b"NOTVALENCE").is_err());

    let small = embedded_weight_bytes(ValenceProfile::Small);
    for len in 0..256 {
        assert!(
            decode_model(&small[..len]).is_err(),
            "truncated prefix len={len} should fail"
        );
    }
    assert!(decode_model(&small[..small.len() - 1]).is_err());

    let mut trailing = small.to_vec();
    trailing.push(0x42);
    assert!(decode_model(&trailing).is_err());

    // Flip header/dimension fields to huge values to verify DoS-safe bounded rejection.
    let mut bad_ver = small.to_vec();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert!(decode_model(&bad_ver).is_err());

    let mut bad_dim = small.to_vec();
    bad_dim[16..18].copy_from_slice(&u16::MAX.to_le_bytes());
    assert!(decode_model(&bad_dim).is_err());

    let mut bad_span = small.to_vec();
    // calib span_q16 sits right after header(20) + fusion(28) + lo_q16(4) = offset 52
    bad_span[52..56].copy_from_slice(&0i32.to_le_bytes());
    assert!(decode_model(&bad_span).is_err());

    // Pseudo-random fuzz over corrupt payloads must never panic.
    let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    for trial in 0..64usize {
        let len = (trial * 37) % 1024;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (seed >> 56) as u8;
        }
        if buf.len() >= 12 {
            buf[0..8].copy_from_slice(&VALENCE1_MAGIC);
            buf[8..12].copy_from_slice(&VALENCE1_VERSION.to_le_bytes());
        }
        let _ = decode_model(&buf);
    }
}

#[test]
fn threshold_parsing_band_classification_and_edge_diffs() {
    assert_eq!(parse_threshold_bps("0"), Ok(0));
    assert_eq!(parse_threshold_bps("0.0"), Ok(0));
    assert_eq!(parse_threshold_bps("0.65"), Ok(6_500));
    assert_eq!(parse_threshold_bps("0.6500"), Ok(6_500));
    assert_eq!(parse_threshold_bps(".5"), Ok(5_000));
    assert_eq!(parse_threshold_bps("1"), Ok(10_000));
    assert_eq!(parse_threshold_bps("1.0000"), Ok(10_000));
    assert_eq!(parse_threshold_bps("0.12345"), Ok(1_235));
    for bad in [
        "", "-", "-0.1", "+0.5", "1.0001", "2", "NaN", "0.1.2", "abc",
    ] {
        assert!(
            parse_threshold_bps(bad).is_err(),
            "expected err for {bad:?}"
        );
    }

    assert_eq!(prob_q16_to_bps(0), 0);
    assert_eq!(prob_q16_to_bps(32_768), 5_000);
    assert_eq!(prob_q16_to_bps(65_535), 10_000);

    assert_eq!(classify_band(3_499, 6_500), RiskBand::Low);
    assert_eq!(classify_band(3_500, 6_500), RiskBand::Uncertain);
    assert_eq!(classify_band(6_499, 6_500), RiskBand::Uncertain);
    assert_eq!(classify_band(6_500, 6_500), RiskBand::High);

    // Empty diff, git binary diff marker, raw non-UTF-8 bytes, and > 2 MiB diff.
    let r_empty_1 = score_unified_diff(b"", ValenceProfile::Small).expect("empty diff");
    let r_empty_2 = score_unified_diff(b"", ValenceProfile::Small).expect("empty diff repeat");
    assert_eq!(r_empty_1, r_empty_2);
    assert_eq!(r_empty_1.truncation_flags, 0);

    let bin_marker = b"diff --git a/a.png b/a.png\nindex 111..222 100644\nBinary files a/a.png and b/a.png differ\n";
    let r_bin = score_unified_diff(bin_marker, ValenceProfile::Nano).expect("binary marker");
    assert_eq!(r_bin.truncation_flags, 0);

    let raw_non_utf8 = b"diff --git a/raw.bin b/raw.bin\n+\xff\xfe\x00\x80\xc0\n";
    let _ = score_unified_diff(raw_non_utf8, ValenceProfile::Small).expect("raw non-utf8");

    let mut huge = Vec::with_capacity(MAX_GUARD_STDIN_BYTES + 4096);
    huge.extend_from_slice(b"diff --git a/big.rs b/big.rs\n@@ -1,1 +1,20000 @@\n");
    while huge.len() < MAX_GUARD_STDIN_BYTES + 2048 {
        huge.extend_from_slice(b"+let x = compute_value(a, b, c);\n");
    }
    let r_huge = score_unified_diff(&huge, ValenceProfile::Small).expect("truncated huge diff");
    assert_ne!(r_huge.truncation_flags & u32::from(TRUNC_DIFF_BYTES), 0);
}

#[test]
fn v11_codec_flag_polyglot_roles_java_isolation_and_order_independent_bonds() {
    use valence::scan::FileRole;

    // 1. FLAG_FEATSET_V11 binds ValenceModel to FeatureSet::V11; legacy headers decode as V10.
    let m_v10 = sample_tiny_model(ActMode::Relu2);
    assert_eq!(m_v10.feature_set(), FeatureSet::V10);
    assert_eq!(m_v10.flags() & FLAG_FEATSET_V11, 0);
    let dec_v10 = decode_model(&encode_model(&m_v10)).expect("decode v10");
    assert_eq!(dec_v10.feature_set(), FeatureSet::V10);

    let m_v11 = ValenceModel::try_new_with_featureset(
        FeatureSet::V11,
        4,
        m_v10.fusion(),
        m_v10.mlp().cloned(),
        m_v10.odt().cloned(),
        m_v10.vocab().cloned(),
        m_v10.calib().clone(),
    )
    .expect("v11 model");
    assert_eq!(m_v11.feature_set(), FeatureSet::V11);
    assert_ne!(m_v11.flags() & FLAG_FEATSET_V11, 0);
    let dec_v11 = decode_model(&encode_model(&m_v11)).expect("decode v11");
    assert_eq!(dec_v11.feature_set(), FeatureSet::V11);
    assert_eq!(dec_v11, m_v11);

    // 2. Polyglot source and test path classification under V11 vs V10 freeze.
    let prod_cases = [
        ("src/parser.rs", LangId::Rust),
        ("src/_pytest/main.py", LangId::Python),
        ("modules/caddyhttp/server.go", LangId::Go),
        ("packages/vite/src/node/index.ts", LangId::TsJs),
        ("packages/vite/src/client/app.tsx", LangId::TsJs),
        ("src/helper.js", LangId::TsJs),
        ("src/ui.jsx", LangId::TsJs),
        ("src/unix/pipe.c", LangId::CCpp),
        ("src/net.cc", LangId::CCpp),
        ("src/engine.cpp", LangId::CCpp),
        ("include/uv.h", LangId::CCpp),
        ("include/engine.hpp", LangId::CCpp),
    ];
    for (path, want_lang) in prod_cases {
        let (v10_info, _) = classify_file(path, FeatureSet::V10);
        assert_eq!(v10_info.role, FileRole::OtherCode, "v10 freeze for {path}");
        let (v11_info, _) = classify_file(path, FeatureSet::V11);
        assert_eq!(v11_info.role, FileRole::PROD_CODE, "v11 prod for {path}");
        assert_eq!(v11_info.lang, want_lang);
        assert!(v11_info.is_source && !v11_info.is_test);
    }

    let test_cases = [
        ("modules/caddyhttp/server_test.go", LangId::Go),
        ("src/parser_test.rs", LangId::Rust),
        ("testing/test_runner.py", LangId::Python),
        ("packages/vite/src/config.spec.ts", LangId::TsJs),
        ("packages/vite/src/config.test.tsx", LangId::TsJs),
        ("tests/integration.rs", LangId::Rust),
        ("test/test-tcp.c", LangId::CCpp),
        ("benches/throughput.rs", LangId::Rust),
    ];
    for (path, want_lang) in test_cases {
        let (v11_info, _) = classify_file(path, FeatureSet::V11);
        assert_eq!(v11_info.role, FileRole::TEST_CODE, "v11 test for {path}");
        assert_eq!(v11_info.lang, want_lang);
        assert!(v11_info.is_source && v11_info.is_test);
    }

    // 3. Java isolation: Java identifiers `err`, `len`, `type`, `match`, `defer` stay normal
    // identifiers (not keywords/guards) on `.java` files under BOTH V10 and V11!
    let java_diff = "\
diff --git a/src/org/demo/Worker.java b/src/org/demo/Worker.java
@@ -1,4 +1,5 @@
 public class Worker {
-    int err = computeLen(len, type);
+    int match = computeLen(defer, select);
     useVal(err);
 }
";
    let j10 = extract_full184_diff_with_featureset(java_diff, FeatureSet::V10);
    let j11 = extract_full184_diff_with_featureset(java_diff, FeatureSet::V11);
    // Zero arity change here (both 2 args), so ALL 184 features on this Java diff match bit-for-bit!
    assert_eq!(j10.features_q10, j11.features_q10);
}

#[test]
fn v11_polyglot_structural_activation_and_order_independent_bonds() {
    // Polyglot structural activation + 0->1 arity + multiset arity + reversed file-order invariance!
    let file_caller = "\
diff --git a/src/caller.rs b/src/caller.rs
@@ -5,6 +5,6 @@ pub fn run<'a>(ctx: &'a Ctx) -> Result<(), ErrKind> {
-    init_engine();
-    dispatch(vec![a, b]);
-    dispatch(x, y);
+    init_engine(ctx)?;
+    dispatch(\"a,b\", flag,);
+    dispatch(x, y);
     use_orphan(old_handle);
 }
";
    let file_callee = "\
diff --git a/src/callee.rs b/src/callee.rs
@@ -1,4 +1,4 @@
-pub fn init_engine() {
+pub fn init_engine<'a>(ctx: &'a Ctx) -> Result<(), ErrKind> {
-    let old_handle = acquire_lock();
+    let fresh_unused = acquire_lock()?;
 }
";
    let diff_ab = format!("{file_caller}{file_callee}");
    let diff_ba = format!("{file_callee}{file_caller}");

    let r10 = extract_full184_diff_with_featureset(&diff_ab, FeatureSet::V10);
    let r11_ab = extract_full184_diff_with_featureset(&diff_ab, FeatureSet::V11);
    let r11_ba = extract_full184_diff_with_featureset(&diff_ba, FeatureSet::V11);

    // Under V10, Pillar A bonds [152..168], GuardFieldAcc [80..86], BivectorAcc [86..88] were ALL ZERO on Rust!
    assert_eq!(&r10.features_q10[152..168], &[0i16; 16]);
    assert_eq!(&r10.features_q10[80..88], &[0i16; 8]);

    // Under V11, GuardFieldAcc, BivectorAcc, GramGraph, and Pillar A Bonds ALL fire on Rust!
    assert!(
        r11_ab.features_q10[80..86].iter().any(|&v| v > 0),
        "GuardFieldAcc fires on Rust"
    );
    assert!(r11_ab.features_q10[86] > 0, "BivectorAcc pid fires on Rust");
    assert!(
        r11_ab.features_q10[154] > 0,
        "cross-file orphan_xfile fires on Rust"
    );
    assert!(r11_ab.features_q10[157] > 0, "unused_add_def fires on Rust");
    // Both `init_engine()` (0 -> 1) AND `dispatch` multiset ([1, 2] -> [2, 2], cancelling 2 and catching 1 -> 2) fire!
    assert!(r11_ab.features_q10[159] > 0, "arity_break_sum > 0");
    assert_eq!(
        r11_ab.features_q10[161], 1024,
        "arity_max_jump == 1.0 in Q10"
    );
    // `init_engine` signature changed in callee.rs AND caller.rs updated its call -> sig_unmatched == 0 in BOTH orders!
    assert_eq!(
        r11_ab.features_q10[162], 0,
        "sig_unmatched == 0 when caller first"
    );
    assert_eq!(
        r11_ba.features_q10[162], 0,
        "sig_unmatched == 0 when callee first"
    );
    // All 16 Pillar A Bond features are 100% invariant to reversed diff file order!
    assert_eq!(
        &r11_ab.features_q10[152..168],
        &r11_ba.features_q10[152..168]
    );
}
