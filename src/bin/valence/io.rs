//! Bounded I/O, atomic writes, and JSON/text formatting for `valence`.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use valence::math::fnv64_mix;
use valence::{
    ActMode, Full184Extraction, RiskReport, TriageReport, ValenceExtraction, ValenceModel,
    ValenceScore, decode_model,
};

pub const MAX_MODEL_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_DIFF_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_MATRIX_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_BATCH_ROWS: usize = 2_097_152;

pub fn read_bounded(mut r: impl Read, max: u64, label: &str) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    r.by_ref()
        .take(max.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {label}: {e}"))?;
    if (buf.len() as u64) > max {
        return Err(format!("{label} exceeds limit ({max} bytes)"));
    }
    Ok(buf)
}

pub fn read_file_bounded(p: &Path, max: u64, label: &str) -> Result<Vec<u8>, String> {
    let f = File::open(p).map_err(|e| format!("open {label} `{}`: {e}", p.display()))?;
    if let Ok(m) = f.metadata()
        && m.is_file()
        && m.len() > max
    {
        return Err(format!("{label} `{}` exceeds {max} bytes", p.display()));
    }
    read_bounded(f, max, label)
}

#[cold]
pub fn load_model(p: &Path) -> Result<(ValenceModel, usize), String> {
    let b = read_file_bounded(p, MAX_MODEL_BYTES, "model")?;
    let n = b.len();
    let m = decode_model(&b).map_err(|e| format!("invalid VALENCE1 `{}`: {e}", p.display()))?;
    Ok((m, n))
}

#[cold]
pub fn load_i16_matrix(p: &Path, elems: usize) -> Result<Vec<i16>, String> {
    let bytes_n = elems.checked_mul(2).ok_or("matrix size overflow")?;
    if (bytes_n as u64) > MAX_MATRIX_BYTES {
        return Err(format!("matrix exceeds {MAX_MATRIX_BYTES} bytes"));
    }
    let b = read_file_bounded(p, bytes_n as u64, "matrix")?;
    if b.len() != bytes_n {
        return Err(format!(
            "matrix length mismatch: expected {bytes_n}, got {}",
            b.len()
        ));
    }
    Ok(b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect())
}

pub fn read_diff_bytes(arg: Option<&str>) -> Result<Vec<u8>, String> {
    match arg {
        None | Some("-") => read_bounded(io::stdin(), MAX_DIFF_BYTES, "stdin diff"),
        Some(p) => read_file_bounded(Path::new(p), MAX_DIFF_BYTES, "diff"),
    }
}

pub fn read_diff_input(arg: Option<&str>) -> Result<String, String> {
    String::from_utf8(read_diff_bytes(arg)?)
        .map_err(|e| format!("diff input is not valid UTF-8: {e}"))
}

struct TempFileGuard {
    path: Option<PathBuf>,
    #[cfg(unix)]
    id: (u64, u64),
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            #[cfg(unix)]
            let same = fs::symlink_metadata(&p)
                .map(|m| (m.dev(), m.ino()) == self.id)
                .unwrap_or(false);
            #[cfg(not(unix))]
            let same = true;
            if same {
                let _ = fs::remove_file(p);
            }
        }
    }
}

#[cfg(unix)]
fn current_euid() -> Result<u32, String> {
    fs::metadata("/proc/self")
        .map(|m| m.uid())
        .map_err(|e| format!("failed to determine process effective uid via /proc/self: {e}"))
}

#[cfg(unix)]
fn userns_unmapped_root_uid() -> Option<u32> {
    let uid_map = fs::read_to_string("/proc/self/uid_map").ok()?;
    for line in uid_map.lines() {
        let mut cols = line.split_whitespace();
        let inside: u32 = cols.next()?.parse().ok()?;
        let _outside: u32 = cols.next()?.parse().ok()?;
        let count: u32 = cols.next()?.parse().ok()?;
        if inside == 0 && count > 0 {
            return None;
        }
    }
    fs::read_to_string("/proc/sys/kernel/overflowuid")
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()
}

#[cfg(unix)]
fn verify_trusted_dir_chain(parent: &Path) -> Result<PathBuf, String> {
    let my_uid = current_euid()?;
    let overflow_root = userns_unmapped_root_uid();
    let canon = fs::canonicalize(parent)
        .map_err(|e| format!("failed to resolve output dir `{}`: {e}", parent.display()))?;
    let meta = fs::metadata(&canon)
        .map_err(|e| format!("failed to stat output dir `{}`: {e}", canon.display()))?;
    if !meta.is_dir() {
        return Err(format!(
            "output parent `{}` is not a directory",
            canon.display()
        ));
    }
    let mode = meta.mode();
    let other_w = (mode & 0o022) != 0;
    let sticky = (mode & 0o1000) != 0;
    let owner_ok = meta.uid() == my_uid || (meta.uid() == 0 && sticky);
    if !owner_ok || (other_w && !sticky) {
        return Err(format!(
            "refusing atomic write in untrusted directory `{}` (uid={}, mode=0{:o})",
            canon.display(),
            meta.uid(),
            mode & 0o7777
        ));
    }
    for anc in canon.ancestors().skip(1) {
        let am = fs::metadata(anc)
            .map_err(|e| format!("failed to stat ancestor `{}`: {e}", anc.display()))?;
        let amode = am.mode();
        let a_other_w = (amode & 0o022) != 0;
        let a_sticky = (amode & 0o1000) != 0;
        let anc_owner_ok = am.uid() == 0 || am.uid() == my_uid || overflow_root == Some(am.uid());
        if !anc_owner_ok || (a_other_w && !a_sticky) {
            return Err(format!(
                "refusing atomic write beneath untrusted ancestor `{}`",
                anc.display()
            ));
        }
    }
    Ok(canon)
}

#[cold]
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid output path `{}`", path.display()))?;
    #[cfg(unix)]
    let canon_parent = verify_trusted_dir_chain(parent)?;
    #[cfg(not(unix))]
    let canon_parent = parent.to_path_buf();
    let target = canon_parent.join(fname);

    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut seed = [0u8; 24];
    seed[0..4].copy_from_slice(&pid.to_le_bytes());
    seed[4..20].copy_from_slice(&nanos.to_le_bytes());
    let mut opened = None;
    for attempt in 0u32..64 {
        seed[20..24].copy_from_slice(&attempt.to_le_bytes());
        let tmp = canon_parent.join(format!(".{fname}.tmp.{pid}.{:016x}", fnv64_mix(&seed)));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        match opts.open(&tmp) {
            Ok(f) => {
                opened = Some((tmp, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("failed to create temp `{}`: {e}", tmp.display())),
        }
    }
    let (tmp, mut f) = opened.ok_or_else(|| "failed to allocate unique temp file".to_string())?;
    #[cfg(unix)]
    let (dev, ino) = {
        let fm = f
            .metadata()
            .map_err(|e| format!("failed to fstat `{}`: {e}", tmp.display()))?;
        (fm.dev(), fm.ino())
    };
    let mut guard = TempFileGuard {
        path: Some(tmp.clone()),
        #[cfg(unix)]
        id: (dev, ino),
    };
    f.write_all(data)
        .map_err(|e| format!("failed to write `{}`: {e}", tmp.display()))?;
    f.sync_all()
        .map_err(|e| format!("failed to fsync `{}`: {e}", tmp.display()))?;
    #[cfg(unix)]
    {
        let lm = fs::symlink_metadata(&tmp)
            .map_err(|e| format!("failed to lstat `{}`: {e}", tmp.display()))?;
        if (lm.dev(), lm.ino()) != (dev, ino) {
            return Err(format!(
                "temp file `{}` changed identity before rename",
                tmp.display()
            ));
        }
    }
    drop(f);
    fs::rename(&tmp, &target)
        .map_err(|e| format!("failed to replace `{}`: {e}", target.display()))?;
    guard.path = None;
    let dir_f = File::open(&canon_parent).map_err(|e| {
        format!(
            "output `{}` replaced, but failed to open parent dir for fsync: {e}",
            target.display()
        )
    })?;
    dir_f.sync_all().map_err(|e| {
        format!(
            "output `{}` replaced, but parent dir fsync failed: {e}",
            target.display()
        )
    })?;
    Ok(())
}

pub fn pack_score_record(sc: ValenceScore, dst: &mut Vec<u8>) {
    for v in [
        sc.mlp_raw_i32,
        sc.mlp_q16,
        sc.odt_raw_i32,
        sc.odt_q16,
        sc.total_q16,
    ] {
        dst.extend_from_slice(&v.to_le_bytes());
    }
    dst.extend_from_slice(&sc.prob_u16.to_le_bytes());
    dst.extend_from_slice(&[u8::from(sc.buggy_decision), 0]);
}

pub fn pack_triage_record(r: TriageReport, dst: &mut Vec<u8>) {
    let s = r.score;
    let buggy_byte = match s.buggy_decision {
        Some(false) => 0u8,
        Some(true) => 1u8,
        None => 255u8,
    };
    dst.extend_from_slice(&[
        s.band as u8,
        u8::from(s.is_high),
        buggy_byte,
        u8::from(s.exact_full),
    ]);
    dst.extend_from_slice(&s.trees_evaluated.to_le_bytes());
    dst.extend_from_slice(&s.trees_total.to_le_bytes());
    dst.extend_from_slice(&s.mlp_q16.to_le_bytes());
    dst.extend_from_slice(&s.logit_hi_q16.to_le_bytes());
}

pub fn parse_framed_slices(raw: &[u8]) -> Result<Vec<&[u8]>, String> {
    let (mut out, mut off) = (Vec::new(), 0usize);
    while off < raw.len() {
        if off + 4 > raw.len() {
            return Err(format!("truncated header at offset {off}"));
        }
        let len = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
        off += 4;
        if (len as u64) > MAX_DIFF_BYTES || off + len > raw.len() {
            return Err(format!("invalid frame length {len}"));
        }
        out.push(&raw[off..off + len]);
        off += len;
    }
    if out.is_empty() || out.len() > MAX_BATCH_ROWS {
        return Err(format!("record count {} out of range", out.len()));
    }
    Ok(out)
}

#[cold]
pub fn load_diff_stream(p: &Path) -> Result<Vec<String>, String> {
    let b = read_file_bounded(p, MAX_MATRIX_BYTES, "diff stream")?;
    parse_framed_slices(&b)?
        .into_iter()
        .enumerate()
        .map(|(i, sl)| {
            String::from_utf8(sl.to_vec()).map_err(|e| format!("record {i} invalid UTF-8: {e}"))
        })
        .collect()
}

pub fn format_bps_decimal(bps: u16) -> String {
    format!("{}.{:04}", bps / 10_000, bps % 10_000)
}

pub fn format_risk_report_json(r: &RiskReport, thr: u16, us: u128) -> String {
    format!(
        concat!(
            "{{\"schema\":\"valence.risk.v1\",\"model\":\"{}\",\"calib\":\"{}\",\"band\":\"{}\",",
            "\"prob\":{},\"prob_bps\":{},\"prob_q16\":{},\"warn_threshold\":{},\"warn_threshold_bps\":{},",
            "\"logit_q16\":{},\"mlp_q16\":{},\"odt_q16\":{},\"tail_saturated\":{},\"recommend_escalate\":{},",
            "\"files\":{},\"hunks\":{},\"truncation_flags\":{},\"elapsed_us\":{}}}"
        ),
        r.profile.wire_name(),
        r.calib_mode.as_str(),
        r.band.as_str(),
        format_bps_decimal(r.prob_bps),
        r.prob_bps,
        r.prob_q16,
        format_bps_decimal(thr),
        thr,
        r.logit_q16,
        r.mlp_q16,
        r.odt_q16,
        r.tail_saturated,
        r.recommend_escalate,
        r.files_seen,
        r.hunks_seen,
        r.truncation_flags,
        us,
    )
}

pub fn format_triage_report_json(r: &TriageReport, us: u128) -> String {
    let s = r.score;
    let buggy_str = match s.buggy_decision {
        Some(true) => "true",
        Some(false) => "false",
        None => "null",
    };
    format!(
        concat!(
            "{{\"schema\":\"valence.triage.v1\",\"model\":\"{}\",\"calib\":\"{}\",\"mode\":\"{}\",",
            "\"band\":\"{}\",\"is_high\":{},\"buggy\":{},\"trees_evaluated\":{},\"trees_total\":{},",
            "\"exact_full\":{},\"mlp_q16\":{},\"logit_lo_q16\":{},\"logit_hi_q16\":{},",
            "\"prob_lo_q16\":{},\"prob_hi_q16\":{},\"files\":{},\"hunks\":{},",
            "\"truncation_flags\":{},\"elapsed_us\":{}}}"
        ),
        r.profile.wire_name(),
        r.calib_mode.as_str(),
        r.mode.mode_name(),
        s.band.as_str(),
        s.is_high,
        buggy_str,
        s.trees_evaluated,
        s.trees_total,
        s.exact_full,
        s.mlp_q16,
        s.logit_lo_q16,
        s.logit_hi_q16,
        s.prob_lo_u16,
        s.prob_hi_u16,
        r.files_seen,
        r.hunks_seen,
        r.truncation_flags,
        us,
    )
}

#[cold]
pub fn print_model_summary(m: &ValenceModel, n_bytes: usize) {
    let (f, c) = (m.fusion(), m.calib());
    println!(
        "format=VALENCE1 bytes={n_bytes} flags=0x{:08x} featureset={} n_features={}",
        m.flags(),
        m.feature_set().as_str(),
        m.n_features()
    );
    println!(
        "fusion bias_q16={} mlp=({},w={}) odt=({},w={}) voc=({},w={})",
        f.bias_q16, f.mlp_mu_q16, f.mlp_w_q16, f.odt_mu_q16, f.odt_w_q16, f.voc_mu_q16, f.voc_w_q16
    );
    println!(
        "calib lo_q16={} span_q16={} lut_min={} lut_max={}",
        c.lo_q16(),
        c.span_q16(),
        c.lut_u16()[0],
        c.lut_u16()[255]
    );
    if let Some(mlp) = m.mlp() {
        let mut dims = String::new();
        for (i, l) in mlp.layers().iter().enumerate() {
            if i > 0 {
                dims.push_str("->");
            }
            let act = if l.act_mode() == ActMode::Relu {
                "Relu"
            } else {
                "Relu2"
            };
            let _ = write!(dims, "{}x{}({act})", l.in_dim(), l.out_dim());
        }
        println!(
            "mlp layers={dims} out_mul={} out_shift={}",
            mlp.out_mul(),
            mlp.out_shift()
        );
    }
    if let Some(odt) = m.odt() {
        println!(
            "odt trees={} depth={} base_q16={} scale_mul={} scale_shift={}",
            odt.trees().len(),
            odt.depth(),
            odt.base_q16(),
            odt.scale_mul(),
            odt.scale_shift()
        );
    }
    if let Some(voc) = m.vocab() {
        println!(
            "vocab slots={} scale_q16={}",
            voc.weights_i8().len(),
            voc.scale_q16()
        );
    }
}

fn push_i16s(s: &mut String, vals: &[i16]) {
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v}");
    }
}

#[cold]
pub fn format_full184_json(e: &Full184Extraction) -> String {
    let mut s = String::with_capacity(1400);
    let _ = write!(
        s,
        "{{\"files\":{},\"hunks\":{},\"truncated\":{},\"feature_truncated\":{},\"truncated_flags\":{},\"atoms_add\":{},\"atoms_del\":{},\"atoms_ctx\":{},\"features_q10\":[",
        e.novel.files_seen,
        e.novel.hunks_seen,
        e.is_truncated(),
        e.is_feature_truncated(),
        e.truncated_flags,
        e.novel.tot_atom_add,
        e.novel.tot_atom_del,
        e.novel.tot_atom_ctx,
    );
    push_i16s(&mut s, &e.features_q10);
    s.push_str("]}");
    s
}

#[cold]
pub fn format_extraction_json(e: &ValenceExtraction) -> String {
    let mut s = String::with_capacity(512 + e.atom_seq.len() * 10);
    let _ = write!(
        s,
        "{{\"files\":{},\"hunks\":{},\"truncated\":{},\"feature_truncated\":{},\"truncated_flags\":{},\"atoms_add\":{},\"atoms_del\":{},\"atoms_ctx\":{},\"novel_q10\":[",
        e.files_seen,
        e.hunks_seen,
        e.is_truncated(),
        e.is_feature_truncated(),
        e.truncated_flags,
        e.tot_atom_add,
        e.tot_atom_del,
        e.tot_atom_ctx,
    );
    push_i16s(&mut s, &e.novel_q10);
    s.push_str("],\"atom_seq\":[");
    for (i, &t) in e.atom_seq.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{}", t.0);
    }
    for (lbl, sw) in [
        ("],\"code_subwords\":[", &e.code_subwords),
        ("],\"path_subwords\":[", &e.path_subwords),
    ] {
        s.push_str(lbl);
        for (i, &(h, c)) in sw.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "[{h},{c}]");
        }
    }
    s.push_str("]}");
    s
}
