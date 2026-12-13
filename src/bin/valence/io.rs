//! Bounded file/stdin I/O, inode-verified atomic writes, and JSON serialization for `valence`.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use valence::math::fnv64_mix;
use valence::{
    Full184Extraction, RiskReport, ValenceExtraction, ValenceModel, ValenceScore, decode_model,
};

pub const MAX_MODEL_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_DIFF_BYTES: u64 = 32 * 1024 * 1024;
pub const MAX_MATRIX_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_BATCH_ROWS: usize = 2_097_152;

pub fn read_bounded(mut r: impl Read, max_bytes: u64, label: &str) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    r.by_ref()
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {label}: {e}"))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!("{label} exceeds maximum size ({max_bytes} bytes)"));
    }
    Ok(buf)
}

pub fn read_file_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>, String> {
    let f = File::open(path)
        .map_err(|e| format!("failed to open {label} `{}`: {e}", path.display()))?;
    if let Ok(meta) = f.metadata()
        && meta.is_file()
        && meta.len() > max_bytes
    {
        return Err(format!(
            "{label} `{}` size {} exceeds maximum ({max_bytes} bytes)",
            path.display(),
            meta.len()
        ));
    }
    read_bounded(f, max_bytes, label)
}

pub fn load_model(path: &Path) -> Result<(ValenceModel, usize), String> {
    let bytes = read_file_bounded(path, MAX_MODEL_BYTES, "model")?;
    let len = bytes.len();
    let model =
        decode_model(&bytes).map_err(|e| format!("invalid VALENCE1 `{}`: {e}", path.display()))?;
    Ok((model, len))
}

pub fn load_i16_matrix(path: &Path, expected_elems: usize) -> Result<Vec<i16>, String> {
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or_else(|| "matrix byte count overflow".to_string())?;
    if (expected_bytes as u64) > MAX_MATRIX_BYTES {
        return Err(format!(
            "requested matrix size {expected_bytes} exceeds limit ({MAX_MATRIX_BYTES} bytes)"
        ));
    }
    let bytes = read_file_bounded(path, expected_bytes as u64, "matrix")?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "matrix `{}` byte length mismatch: expected {expected_bytes}, got {}",
            path.display(),
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_elems);
    for &[lo, hi] in bytes.as_chunks::<2>().0 {
        out.push(i16::from_le_bytes([lo, hi]));
    }
    Ok(out)
}

pub fn read_diff_bytes(arg: Option<&str>) -> Result<Vec<u8>, String> {
    match arg {
        None | Some("-") => read_bounded(io::stdin(), MAX_DIFF_BYTES, "stdin diff"),
        Some(p) => read_file_bounded(Path::new(p), MAX_DIFF_BYTES, "diff"),
    }
}

pub fn read_diff_input(arg: Option<&str>) -> Result<String, String> {
    let bytes = read_diff_bytes(arg)?;
    String::from_utf8(bytes).map_err(|e| format!("diff input is not valid UTF-8: {e}"))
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

/// Crash-safe atomic file write into a verified trusted parent directory.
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
    dst.extend_from_slice(&sc.mlp_raw_i32.to_le_bytes());
    dst.extend_from_slice(&sc.mlp_q16.to_le_bytes());
    dst.extend_from_slice(&sc.odt_raw_i32.to_le_bytes());
    dst.extend_from_slice(&sc.odt_q16.to_le_bytes());
    dst.extend_from_slice(&sc.total_q16.to_le_bytes());
    dst.extend_from_slice(&sc.prob_u16.to_le_bytes());
    dst.push(u8::from(sc.buggy_decision));
    dst.push(0u8);
}

fn write_u64_pairs(out: &mut String, pairs: &[(u64, u16)]) {
    out.push('[');
    for (i, &(h, c)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{h},{c}]");
    }
    out.push(']');
}

pub fn format_bps_decimal(bps: u16) -> String {
    let whole = bps / 10_000;
    let frac = bps % 10_000;
    format!("{whole}.{frac:04}")
}

pub fn format_risk_report_json(r: &RiskReport, threshold_bps: u16, elapsed_us: u128) -> String {
    format!(
        concat!(
            "{{\"schema\":\"valence.risk.v1\",\"model\":\"{}\",\"calib\":\"{}\",\"band\":\"{}\",",
            "\"prob\":{},\"prob_bps\":{},\"prob_q16\":{},",
            "\"warn_threshold\":{},\"warn_threshold_bps\":{},",
            "\"logit_q16\":{},\"mlp_q16\":{},\"odt_q16\":{},",
            "\"tail_saturated\":{},\"recommend_escalate\":{},\"files\":{},\"hunks\":{},",
            "\"truncation_flags\":{},\"elapsed_us\":{}}}"
        ),
        r.profile.wire_name(),
        r.calib_mode.as_str(),
        r.band.as_str(),
        format_bps_decimal(r.prob_bps),
        r.prob_bps,
        r.prob_q16,
        format_bps_decimal(threshold_bps),
        threshold_bps,
        r.logit_q16,
        r.mlp_q16,
        r.odt_q16,
        r.tail_saturated,
        r.recommend_escalate,
        r.files_seen,
        r.hunks_seen,
        r.truncation_flags,
        elapsed_us,
    )
}

pub fn format_full184_json(ext: &Full184Extraction) -> String {
    let mut s = String::with_capacity(1400);
    let _ = write!(
        s,
        "{{\"files\":{},\"hunks\":{},\"truncated\":{},\"feature_truncated\":{},\"truncated_flags\":{},\"atoms_add\":{},\"atoms_del\":{},\"atoms_ctx\":{},\"features_q10\":[",
        ext.novel.files_seen,
        ext.novel.hunks_seen,
        ext.is_truncated(),
        ext.is_feature_truncated(),
        ext.truncated_flags,
        ext.novel.tot_atom_add,
        ext.novel.tot_atom_del,
        ext.novel.tot_atom_ctx,
    );
    for (i, &v) in ext.features_q10.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v}");
    }
    s.push_str("]}");
    s
}

/// Reads length-prefixed UTF-8 diffs (`[u32_le byte_len][utf8_bytes]...`) from a bounded file.
pub fn load_diff_stream(path: &Path) -> Result<Vec<String>, String> {
    let bytes = read_file_bounded(path, MAX_MATRIX_BYTES, "diff stream")?;
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        if off + 4 > bytes.len() {
            return Err(format!("truncated length header at byte offset {off}"));
        }
        let len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        off += 4;
        if (len as u64) > MAX_DIFF_BYTES || off + len > bytes.len() {
            return Err(format!("invalid diff record length {len} at offset {off}"));
        }
        let s = String::from_utf8(bytes[off..off + len].to_vec())
            .map_err(|e| format!("record {} is not valid UTF-8: {e}", out.len()))?;
        out.push(s);
        off += len;
    }
    if out.is_empty() || out.len() > MAX_BATCH_ROWS {
        return Err(format!(
            "diff stream record count {} out of range",
            out.len()
        ));
    }
    Ok(out)
}

pub fn print_model_summary(m: &ValenceModel, n_bytes: usize) {
    let (f, cal) = (m.fusion(), m.calib());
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
        cal.lo_q16(),
        cal.span_q16(),
        cal.lut_u16()[0],
        cal.lut_u16()[255]
    );
    if let Some(mlp) = m.mlp() {
        let dims: Vec<String> = mlp
            .layers()
            .iter()
            .map(|l| format!("{}x{}({:?})", l.in_dim(), l.out_dim(), l.act_mode()))
            .collect();
        println!(
            "mlp layers={} out_mul={} out_shift={}",
            dims.join("->"),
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

pub fn format_extraction_json(ext: &ValenceExtraction) -> String {
    let mut s = String::with_capacity(512 + ext.atom_seq.len() * 10);
    let _ = write!(
        s,
        "{{\"files\":{},\"hunks\":{},\"truncated\":{},\"feature_truncated\":{},\"truncated_flags\":{},\"atoms_add\":{},\"atoms_del\":{},\"atoms_ctx\":{},\"novel_q10\":[",
        ext.files_seen,
        ext.hunks_seen,
        ext.is_truncated(),
        ext.is_feature_truncated(),
        ext.truncated_flags,
        ext.tot_atom_add,
        ext.tot_atom_del,
        ext.tot_atom_ctx,
    );
    for (i, &v) in ext.novel_q10.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{v}");
    }
    s.push_str("],\"atom_seq\":[");
    for (i, &tok) in ext.atom_seq.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{}", tok.0);
    }
    s.push_str("],\"code_subwords\":");
    write_u64_pairs(&mut s, &ext.code_subwords);
    s.push_str(",\"path_subwords\":");
    write_u64_pairs(&mut s, &ext.path_subwords);
    s.push('}');
    s
}
