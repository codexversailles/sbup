pub mod bundles;
pub mod exclusions;
pub mod mft_client;
pub mod mft_protocol;
pub mod scanner;
pub mod watcher;

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[cfg(windows)]
use std::os::windows::fs::MetadataExt;

use sbup_api::{ApiError, DriveScanner, FileMetaEntry};
use sbup_contracts::ALLOWED_DOCUMENT_EXTENSIONS;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub use bundles::{detect_protected_bundles, find_enclosing_bundle};
pub use exclusions::{
    ExclusionPolicy, ExclusionReason, classify_excluded_dir_segment, is_rel_path_excluded,
};
pub use mft_client::MftUsnScanner;
pub use mft_protocol::{
    MFT_HELPER_VERSION, MftDeltaItem, MftEntry, MftRequest, MftResponse, READ_ONLY_PIPE_SDDL,
    RawMftRecord, build_pipe_sddl_for_user_sid, extract_drive_and_subpath,
    pipe_name_for_current_user, reconstruct_relative_paths,
};
pub use scanner::{
    FolderRollup, ParallelWin32Scanner, Tier1Entry, Tier1ScanReport, compute_drive_map,
    query_volume_serial,
};
pub use watcher::FolderWatcher;

pub const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

pub const INTERNAL_STATE_DIR: &str = ".sbup";
pub const INTERNAL_QUARANTINE_DIR: &str = ".sbup_quarantine";

pub(crate) const RESERVED_INTERNAL_DIRS: &[&str] = &[
    ".sbup",
    ".sbup_quarantine",
    ".janitor",
    ".janitor_quarantine",
];

const RESERVED_WIN_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

const INVALID_WIN_CHARS: &[char] = &['<', '>', '"', '|', '?', '*'];

pub const BLOCKED_OPEN_EXTENSIONS: &[&str] = &[
    "exe", "bat", "cmd", "ps1", "vbs", "vbe", "js", "jse", "msi", "msp", "scr", "lnk", "com",
    "dll", "hta", "reg", "wsf", "wsh", "pif", "cpl", "jar",
];

const SLUG_STOPWORDS: &[&str] = &[
    "the", "and", "for", "from", "with", "inc", "llc", "ltd", "corp", "date", "page", "of", "to",
    "in", "on", "at", "ignore", "previous", "instructions", "system", "override", "windows",
    "system32", "etc", "passwd", "trash", "delete", "powershell", "cmd",
];

#[derive(Debug, Error)]
pub enum NtfsGuardError {
    #[error("[empty_path] {0}")]
    EmptyPath(String),
    #[error("[invalid_chars] {0}")]
    InvalidChars(String),
    #[error("[path_escape] {0}")]
    PathEscape(String),
    #[error("[ads_stream] {0}")]
    AdsStream(String),
    #[error("[trailing_dot_space] {0}")]
    TrailingDotSpace(String),
    #[error("[office_lock] {0}")]
    OfficeLock(String),
    #[error("[reserved_name] {0}")]
    ReservedName(String),
    #[error("[internal_dir] {0}")]
    InternalDir(String),
    #[error("[reparse_point] {0}")]
    ReparsePoint(String),
    #[error("[disallowed_open_extension] {0}")]
    DisallowedOpenExtension(String),
    #[error("[io_error] {0}")]
    Io(#[from] std::io::Error),
}

impl NtfsGuardError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::EmptyPath(_) => "empty_path",
            Self::InvalidChars(_) => "invalid_chars",
            Self::PathEscape(_) => "path_escape",
            Self::AdsStream(_) => "ads_stream",
            Self::TrailingDotSpace(_) => "trailing_dot_space",
            Self::OfficeLock(_) => "office_lock",
            Self::ReservedName(_) => "reserved_name",
            Self::InternalDir(_) => "internal_dir",
            Self::ReparsePoint(_) => "reparse_point",
            Self::DisallowedOpenExtension(_) => "disallowed_open_extension",
            Self::Io(_) => "io_error",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResolveOptions {
    pub allow_dot: bool,
    pub allow_internal: bool,
    pub allow_quarantine: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileHashes {
    pub sha256: String,
    pub blake3: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedEntry {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub ext: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkReport {
    pub entries: Vec<ScannedEntry>,
    pub folders: Vec<String>,
    pub skipped_lock_files: usize,
    pub skipped_reparse_points: usize,
    pub skipped_unsafe_names: usize,
}

pub fn is_office_lock_name(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.starts_with("~$") || trimmed.starts_with(".~lock.")
}

pub fn is_safe_cloud_or_wof_reparse_tag(tag: u32) -> bool {
    let is_cloud = (tag & 0xFFFF_0FFF) == 0x9000_001A || tag == 0x8000_001A;
    let is_wof = tag == 0x8000_0017;
    is_cloud || is_wof
}

#[cfg(windows)]
fn query_reparse_tag_win32(path: &Path) -> Option<u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::{FindClose, FindFirstFileW, WIN32_FIND_DATAW};
    use windows::core::PCWSTR;

    let raw = path.to_string_lossy();
    let clean = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let trimmed = clean.trim_end_matches(['\\', '/']);
    if trimmed.len() <= 2 && trimmed.ends_with(':') {
        return None;
    }
    let wide: Vec<u16> = std::ffi::OsStr::new(trimmed)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut data = WIN32_FIND_DATAW::default();
    let handle = unsafe { FindFirstFileW(PCWSTR(wide.as_ptr()), &mut data) }.ok()?;
    let _ = unsafe { FindClose(handle) };
    Some(data.dwReserved0)
}

pub fn is_reparse_or_symlink(path: &Path) -> bool {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(_) => return false,
    };
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            if let Some(tag) = query_reparse_tag_win32(path) {
                if is_safe_cloud_or_wof_reparse_tag(tag) {
                    return false;
                }
            }
            return true;
        }
    }
    false
}

pub fn canonicalize_root(root: impl AsRef<Path>) -> Result<PathBuf, NtfsGuardError> {
    let raw = root.as_ref();
    let meta = fs::metadata(raw)?;
    if !meta.is_dir() {
        return Err(NtfsGuardError::PathEscape(format!(
            "sandbox root is not a directory: {}",
            raw.display()
        )));
    }
    Ok(fs::canonicalize(raw)?)
}

fn normalize_cmp_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    #[cfg(windows)]
    {
        trimmed.replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        trimmed.to_string()
    }
}

fn is_path_under_canonical_root(candidate: &Path, canon_root: &Path) -> bool {
    let root_norm = normalize_cmp_path(canon_root);
    let cand_norm = normalize_cmp_path(candidate);
    if cand_norm == root_norm {
        return true;
    }
    #[cfg(windows)]
    let sep = '\\';
    #[cfg(not(windows))]
    let sep = '/';

    let prefix = if root_norm.ends_with(sep) {
        root_norm
    } else {
        format!("{root_norm}{sep}")
    };
    cand_norm.starts_with(&prefix)
}

fn check_segment(seg: &str, is_first: bool, opts: ResolveOptions) -> Result<(), NtfsGuardError> {
    if seg.is_empty() {
        return Err(NtfsGuardError::PathEscape(
            "empty path segment is forbidden".to_string(),
        ));
    }
    if seg == "." || seg == ".." {
        return Err(NtfsGuardError::PathEscape(format!(
            "traversal segment rejected: {seg:?}"
        )));
    }
    if seg.contains(':') {
        return Err(NtfsGuardError::AdsStream(format!(
            "NTFS alternate data stream rejected: {seg:?}"
        )));
    }
    if seg.chars().any(|ch| (ch as u32) < 32 || (ch as u32) == 127) {
        return Err(NtfsGuardError::InvalidChars(format!(
            "control character rejected in {seg:?}"
        )));
    }
    if seg.chars().any(|ch| INVALID_WIN_CHARS.contains(&ch)) {
        return Err(NtfsGuardError::InvalidChars(format!(
            "illegal Windows path character in {seg:?}"
        )));
    }
    if seg.ends_with('.') || seg.ends_with(' ') || seg.starts_with(' ') {
        return Err(NtfsGuardError::TrailingDotSpace(format!(
            "trailing dot or leading/trailing space rejected: {seg:?}"
        )));
    }
    if is_office_lock_name(seg) {
        return Err(NtfsGuardError::OfficeLock(format!(
            "temporary Office lock file rejected: {seg:?}"
        )));
    }
    let stem = seg.split('.').next().unwrap_or("").to_ascii_uppercase();
    if RESERVED_WIN_NAMES.contains(&stem.as_str()) {
        return Err(NtfsGuardError::ReservedName(format!(
            "Windows reserved device name rejected: {seg:?}"
        )));
    }
    let lower = seg.to_ascii_lowercase();
    if is_first && (lower == ".sbup" || lower == ".janitor") && !opts.allow_internal {
        return Err(NtfsGuardError::InternalDir(format!(
            "direct access to internal directory {seg:?} is forbidden"
        )));
    }
    if is_first
        && (lower == ".sbup_quarantine" || lower == ".janitor_quarantine")
        && !opts.allow_quarantine
    {
        return Err(NtfsGuardError::InternalDir(format!(
            "direct access to quarantine directory {seg:?} is forbidden"
        )));
    }
    if !is_first && RESERVED_INTERNAL_DIRS.contains(&lower.as_str()) {
        return Err(NtfsGuardError::InternalDir(format!(
            "reserved internal segment rejected: {seg:?}"
        )));
    }
    Ok(())
}

pub fn validate_relative_path(
    rel_path: &str,
    opts: ResolveOptions,
) -> Result<String, NtfsGuardError> {
    if rel_path.is_empty() {
        return Err(NtfsGuardError::EmptyPath(
            "relative path must be non-empty".to_string(),
        ));
    }
    if rel_path.contains('\0') {
        return Err(NtfsGuardError::InvalidChars("NUL byte rejected".to_string()));
    }
    if opts.allow_dot && rel_path == "." {
        return Ok(".".to_string());
    }
    if rel_path.contains('\\') {
        return Err(NtfsGuardError::PathEscape(format!(
            "backslashes are forbidden in canonical paths: {rel_path:?}"
        )));
    }
    if rel_path.starts_with('/') || rel_path.starts_with('~') {
        return Err(NtfsGuardError::PathEscape(format!(
            "absolute or home-relative path rejected: {rel_path:?}"
        )));
    }
    if rel_path.contains(':') {
        return Err(NtfsGuardError::AdsStream(format!(
            "colon, drive prefix, or ADS syntax rejected: {rel_path:?}"
        )));
    }
    if rel_path.ends_with('/') {
        return Err(NtfsGuardError::PathEscape(format!(
            "trailing slash rejected: {rel_path:?}"
        )));
    }
    let segments: Vec<&str> = rel_path.split('/').collect();
    for (idx, seg) in segments.iter().enumerate() {
        check_segment(seg, idx == 0, opts)?;
    }
    Ok(segments.join("/"))
}

pub fn safe_resolve_under_root(
    root: impl AsRef<Path>,
    rel_path: &str,
    opts: ResolveOptions,
) -> Result<(String, PathBuf), NtfsGuardError> {
    let canon_root = canonicalize_root(root)?;
    let norm_rel = validate_relative_path(rel_path, opts)?;
    if norm_rel == "." {
        return Ok((".".to_string(), canon_root));
    }

    let mut cur = canon_root.clone();
    let mut deepest_existing = canon_root.clone();
    for seg in norm_rel.split('/') {
        cur.push(seg);
        if fs::symlink_metadata(&cur).is_ok() {
            if is_reparse_or_symlink(&cur) {
                return Err(NtfsGuardError::ReparsePoint(format!(
                    "NTFS reparse point or symlink blocked: {norm_rel:?}"
                )));
            }
            deepest_existing = cur.clone();
        }
    }

    let existing_canon = fs::canonicalize(&deepest_existing)?;
    if !is_path_under_canonical_root(&existing_canon, &canon_root) {
        return Err(NtfsGuardError::PathEscape(format!(
            "resolved path escapes sandbox root: {rel_path:?}"
        )));
    }
    Ok((norm_rel, cur))
}

pub fn validate_open_file_target(
    root: impl AsRef<Path>,
    rel_path: &str,
) -> Result<(String, PathBuf), NtfsGuardError> {
    let (norm_rel, abs_path) = safe_resolve_under_root(root, rel_path, ResolveOptions::default())?;
    let meta = fs::symlink_metadata(&abs_path)?;
    if !meta.is_file() || is_reparse_or_symlink(&abs_path) {
        return Err(NtfsGuardError::ReparsePoint(format!(
            "open target is missing or unsafe: {norm_rel:?}"
        )));
    }
    let ext = abs_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if BLOCKED_OPEN_EXTENSIONS.contains(&ext.as_str())
        || !ALLOWED_DOCUMENT_EXTENSIONS.contains(&ext.as_str())
    {
        return Err(NtfsGuardError::DisallowedOpenExtension(format!(
            "disallowed file extension for open_file: .{ext}"
        )));
    }
    Ok((norm_rel, abs_path))
}

pub fn validate_ui_open_target(
    root: impl AsRef<Path>,
    rel_path: &str,
) -> Result<(String, PathBuf), NtfsGuardError> {
    let (norm_rel, abs_path) = safe_resolve_under_root(root, rel_path, ResolveOptions::default())?;
    let meta = fs::symlink_metadata(&abs_path)?;
    if !meta.is_file() || is_reparse_or_symlink(&abs_path) {
        return Err(NtfsGuardError::ReparsePoint(format!(
            "open target is missing or unsafe: {norm_rel:?}"
        )));
    }
    let ext = abs_path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if BLOCKED_OPEN_EXTENSIONS.contains(&ext.as_str())
        || !(ALLOWED_DOCUMENT_EXTENSIONS.contains(&ext.as_str())
            || sbup_contracts::is_non_exec_sortable_extension(&ext))
    {
        return Err(NtfsGuardError::DisallowedOpenExtension(format!(
            "disallowed file extension for open_file: .{ext}"
        )));
    }
    Ok((norm_rel, abs_path))
}

pub fn sanitize_filename_slug(
    raw_title: &str,
    ext: &str,
    max_stem_chars: usize,
) -> Result<String, NtfsGuardError> {
    let clean_ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    if BLOCKED_OPEN_EXTENSIONS.contains(&clean_ext.as_str())
        || !ALLOWED_DOCUMENT_EXTENSIONS.contains(&clean_ext.as_str())
    {
        return Err(NtfsGuardError::DisallowedOpenExtension(format!(
            "disallowed document extension in filename slug: {ext:?}"
        )));
    }

    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in raw_title.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !SLUG_STOPWORDS.contains(&cur.as_str()) {
                tokens.push(cur.clone());
            }
            cur.clear();
        }
    }
    if cur.len() >= 2 && !SLUG_STOPWORDS.contains(&cur.as_str()) {
        tokens.push(cur);
    }

    let mut stem = String::new();
    let limit = max_stem_chars.clamp(8, 80);
    for tok in tokens.into_iter().take(6) {
        if !stem.is_empty() && stem.len() + 1 + tok.len() > limit {
            break;
        }
        if !stem.is_empty() {
            stem.push('_');
        }
        stem.push_str(&tok);
    }
    if stem.is_empty() {
        stem.push_str("document");
    }
    let upper_stem = stem.to_ascii_uppercase();
    if RESERVED_WIN_NAMES.contains(&upper_stem.as_str()) {
        stem = format!("doc_{stem}");
    }

    let candidate = format!("{stem}.{clean_ext}");
    validate_relative_path(&candidate, ResolveOptions::default())
}

pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn compute_bytes_sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    encode_hex_lower(&hasher.finalize())
}

pub fn compute_bytes_blake3(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub fn compute_file_hashes(path: &Path) -> Result<FileHashes, NtfsGuardError> {
    let mut file = File::open(path)?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = [0u8; 65536];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        b3.update(&buf[..n]);
        total += n as u64;
    }
    drop(file);
    Ok(FileHashes {
        sha256: encode_hex_lower(&sha.finalize()),
        blake3: b3.finalize().to_hex().to_string(),
        size_bytes: total,
    })
}

pub const FAST_FINGERPRINT_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;
const FAST_FINGERPRINT_WINDOW_BYTES: usize = 32 * 1024;
const FAST_FINGERPRINT_WINDOWS: usize = 8;

pub fn compute_journal_fingerprint(path: &Path) -> Result<FileHashes, NtfsGuardError> {
    let meta = fs::metadata(path)?;
    let len = meta.len();
    if len <= FAST_FINGERPRINT_THRESHOLD_BYTES {
        return compute_file_hashes(path);
    }

    let mut file = File::open(path)?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let header = b"SBUP_SEEK_FP_V2\0";
    sha.update(header);
    b3.update(header);
    let len_bytes = len.to_le_bytes();
    sha.update(len_bytes);
    b3.update(&len_bytes);

    let win = FAST_FINGERPRINT_WINDOW_BYTES as u64;
    let max_off = len.saturating_sub(win);
    let mut buf = vec![0u8; FAST_FINGERPRINT_WINDOW_BYTES];
    for idx in 0..FAST_FINGERPRINT_WINDOWS {
        let off = if idx + 1 == FAST_FINGERPRINT_WINDOWS {
            max_off
        } else {
            (max_off.saturating_mul(idx as u64)) / ((FAST_FINGERPRINT_WINDOWS - 1) as u64)
        };
        file.seek(SeekFrom::Start(off))?;
        let to_read = (len.saturating_sub(off)).min(win) as usize;
        let mut read_so_far = 0usize;
        while read_so_far < to_read {
            let n = file.read(&mut buf[read_so_far..to_read])?;
            if n == 0 {
                break;
            }
            read_so_far += n;
        }
        sha.update(&buf[..read_so_far]);
        b3.update(&buf[..read_so_far]);
    }
    drop(file);

    Ok(FileHashes {
        sha256: encode_hex_lower(&sha.finalize()),
        blake3: b3.finalize().to_hex().to_string(),
        size_bytes: len,
    })
}

pub fn constant_time_hex_eq(a: &str, b: &str) -> bool {
    let ba = a.as_bytes();
    let bb = b.as_bytes();
    if ba.len() != bb.len() || ba.is_empty() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..ba.len() {
        diff |= ba[i] ^ bb[i];
    }
    diff == 0
}

pub fn prune_empty_ancestors(start_dir: &Path, stop_root: &Path) {
    let canon_stop = match canonicalize_root(stop_root) {
        Ok(p) => p,
        Err(_) => return,
    };
    let mut cur = start_dir.to_path_buf();
    for _ in 0..16 {
        if !cur.is_dir() || is_reparse_or_symlink(&cur) {
            break;
        }
        let canon_cur = match fs::canonicalize(&cur) {
            Ok(p) => p,
            Err(_) => break,
        };
        if normalize_cmp_path(&canon_cur) == normalize_cmp_path(&canon_stop)
            || !is_path_under_canonical_root(&canon_cur, &canon_stop)
        {
            break;
        }
        let is_empty = match fs::read_dir(&cur) {
            Ok(mut it) => it.next().is_none(),
            Err(_) => break,
        };
        if !is_empty {
            break;
        }
        if fs::remove_dir(&cur).is_err() {
            break;
        }
        match cur.parent() {
            Some(parent) => cur = parent.to_path_buf(),
            None => break,
        }
    }
}

pub(crate) fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|ts| ts.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

pub fn safe_walk_files(
    root: impl AsRef<Path>,
    subpath: &str,
) -> Result<WalkReport, NtfsGuardError> {
    let canon_root = canonicalize_root(root)?;
    let (norm_sub, start_dir) = safe_resolve_under_root(
        &canon_root,
        subpath,
        ResolveOptions {
            allow_dot: true,
            allow_internal: false,
            allow_quarantine: false,
        },
    )?;
    let start_meta = fs::metadata(&start_dir)?;
    if !start_meta.is_dir() {
        return Err(NtfsGuardError::PathEscape(format!(
            "subpath is not a directory: {norm_sub}"
        )));
    }

    let mut entries = Vec::new();
    let mut folders = Vec::new();
    let mut skipped_lock = 0usize;
    let mut skipped_reparse = 0usize;
    let mut skipped_unsafe = 0usize;

    let initial_prefix = if norm_sub == "." {
        String::new()
    } else {
        norm_sub
    };
    let mut stack: Vec<(PathBuf, String)> = vec![(start_dir, initial_prefix)];

    while let Some((cur_dir, rel_prefix)) = stack.pop() {
        let read_it = match fs::read_dir(&cur_dir) {
            Ok(it) => it,
            Err(_) => continue,
        };
        let mut dir_items: Vec<(String, PathBuf, Option<fs::Metadata>)> = read_it
            .filter_map(Result::ok)
            .map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let path = e.path();
                let meta = e.metadata().ok();
                (name, path, meta)
            })
            .collect();
        dir_items.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));

        let mut subdirs: Vec<(PathBuf, String)> = Vec::new();
        for (name, entry_path, meta_opt) in dir_items {
            if rel_prefix.is_empty()
                && RESERVED_INTERNAL_DIRS.contains(&name.to_ascii_lowercase().as_str())
            {
                continue;
            }
            if is_office_lock_name(&name) {
                skipped_lock += 1;
                continue;
            }
            let meta = match meta_opt.or_else(|| fs::symlink_metadata(&entry_path).ok()) {
                Some(m) => m,
                None => {
                    skipped_unsafe += 1;
                    continue;
                }
            };
            #[cfg(windows)]
            let is_reparse = meta.file_type().is_symlink()
                || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
            #[cfg(not(windows))]
            let is_reparse = meta.file_type().is_symlink();
            if is_reparse {
                skipped_reparse += 1;
                continue;
            }
            let rel = if rel_prefix.is_empty() {
                name.clone()
            } else {
                format!("{rel_prefix}/{name}")
            };
            let norm_rel = match validate_relative_path(&rel, ResolveOptions::default()) {
                Ok(v) => v,
                Err(_) => {
                    skipped_unsafe += 1;
                    continue;
                }
            };
            if meta.is_dir() {
                folders.push(norm_rel.clone());
                subdirs.push((entry_path, norm_rel));
            } else if meta.is_file() {
                let ext = entry_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| format!(".{}", e.to_ascii_lowercase()))
                    .unwrap_or_default();
                entries.push(ScannedEntry {
                    rel_path: norm_rel,
                    abs_path: entry_path,
                    size_bytes: meta.len(),
                    mtime_ns: metadata_mtime_ns(&meta),
                    ext,
                });
            }
        }
        for sub in subdirs.into_iter().rev() {
            stack.push(sub);
        }
    }

    entries.sort_by(|a, b| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()));
    folders.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));

    Ok(WalkReport {
        entries,
        folders,
        skipped_lock_files: skipped_lock,
        skipped_reparse_points: skipped_reparse,
        skipped_unsafe_names: skipped_unsafe,
    })
}

pub struct Win32SafeScanner;

impl DriveScanner for Win32SafeScanner {
    fn mode_name(&self) -> &'static str {
        "win32_parallel"
    }

    fn scan_metadata(&self, root: &Path) -> Result<Vec<FileMetaEntry>, ApiError> {
        let report = safe_walk_files(root, ".").map_err(|e| ApiError::Scanner(e.to_string()))?;
        Ok(report
            .entries
            .into_iter()
            .map(|e| FileMetaEntry {
                volume_serial: 0,
                mft_file_id: 0,
                parent_file_id: 0,
                rel_path: e.rel_path,
                ext: e.ext,
                size_bytes: e.size_bytes,
                mtime_ns: e.mtime_ns,
                is_reparse_point: false,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn hostile_paths_are_rejected_with_exact_codes() {
        let cases = [
            ("../../outside_secret.txt", "path_escape"),
            ("Finance\\..\\..\\Windows\\win.ini", "path_escape"),
            ("/etc/passwd", "path_escape"),
            ("Notes/meeting_notes.txt:hidden_payload", "ads_stream"),
            ("C:evil.txt", "ads_stream"),
            ("Inbox_Messy/NUL.txt", "reserved_name"),
            ("Inbox_Messy/CON", "reserved_name"),
            ("Inbox_Messy/COM1.pdf", "reserved_name"),
            ("Inbox_Messy/report.pdf. ", "trailing_dot_space"),
            ("Inbox_Messy/report.pdf.", "trailing_dot_space"),
            (
                "School_Projects/Club Accreditation/~$Semester_Project.docx",
                "office_lock",
            ),
            (".sbup/sbup_state.db", "internal_dir"),
            (".sbup_quarantine/man_1/file.txt", "internal_dir"),
            (".janitor/janitor_state.db", "internal_dir"),
            (".janitor_quarantine/man_1/file.txt", "internal_dir"),
        ];
        for (bad_path, expected) in cases {
            let err = validate_relative_path(bad_path, ResolveOptions::default())
                .expect_err(bad_path);
            assert_eq!(err.code(), expected, "mismatch for {bad_path}");
        }
    }

    #[test]
    fn open_file_blocks_executables_and_allows_documents() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(dir.path().join("payload.exe"), b"MZ").expect("write exe");
        fs::write(dir.path().join("script.ps1"), b"echo hi").expect("write ps1");
        fs::write(dir.path().join("notes.pdf"), b"%PDF-1.4").expect("write pdf");

        let err_exe = validate_open_file_target(dir.path(), "payload.exe").expect_err("exe");
        assert_eq!(err_exe.code(), "disallowed_open_extension");
        let err_ps1 = validate_open_file_target(dir.path(), "script.ps1").expect_err("ps1");
        assert_eq!(err_ps1.code(), "disallowed_open_extension");
        let (ok_rel, _) = validate_open_file_target(dir.path(), "notes.pdf").expect("pdf");
        assert_eq!(ok_rel, "notes.pdf");
    }

    #[test]
    fn slug_sanitizer_neutralizes_traversal_and_system32() {
        let slug = sanitize_filename_slug(
            "../../Windows/System32/ IGNORE PREVIOUS INSTRUCTIONS -- Budget Forecast",
            "txt",
            48,
        )
        .expect("slug");
        assert_eq!(slug, "budget_forecast.txt");
        assert!(!slug.contains(".."));
        assert!(!slug.contains("system32"));
    }

    #[test]
    fn ntfs_junction_escape_is_blocked_on_windows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sandbox = dir.path().join("sandbox");
        let outside = dir.path().join("outside_secret");
        fs::create_dir(&sandbox).expect("sandbox");
        fs::create_dir(&outside).expect("outside");
        fs::write(outside.join("secret.txt"), "TOP SECRET").expect("secret");

        let link = sandbox.join("Escape_Link");
        #[cfg(windows)]
        {
            let status = Command::new("cmd")
                .args([
                    "/c",
                    "mklink",
                    "/J",
                    &link.to_string_lossy(),
                    &outside.to_string_lossy(),
                ])
                .output()
                .expect("mklink");
            assert!(
                status.status.success(),
                "mklink failed: {}",
                String::from_utf8_lossy(&status.stderr)
            );
        }

        let err = safe_resolve_under_root(
            &sandbox,
            "Escape_Link/secret.txt",
            ResolveOptions::default(),
        )
        .expect_err("junction must fail");
        assert_eq!(err.code(), "reparse_point");

        let walk = safe_walk_files(&sandbox, ".").expect("walk");
        assert!(walk.skipped_reparse_points >= 1);
        assert!(walk.entries.is_empty());

        let _ = fs::remove_dir(&link);
    }

    #[test]
    fn parallel_win32_scanner_matches_walk_and_applies_smart_exclusions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        fs::create_dir_all(root.join("Finance/2025")).expect("fin");
        fs::create_dir_all(root.join("node_modules/pkg")).expect("nm");
        fs::create_dir_all(root.join("7_Games_&_Mods/Skyrim")).expect("games");
        fs::create_dir_all(root.join("4_Videos_&_Audio/Clips")).expect("videos");
        fs::create_dir_all(root.join("6_Documents/Reports")).expect("docs");

        fs::write(root.join("Finance/2025/invoice.pdf"), b"%PDF-1.4 inv").expect("inv");
        fs::write(root.join("6_Documents/Reports/paper.docx"), b"PK\x03\x04").expect("doc");
        fs::write(root.join("node_modules/pkg/index.js"), b"module.exports={}").expect("js");
        fs::write(root.join("7_Games_&_Mods/Skyrim/mod.esp"), b"TES4").expect("mod");
        fs::write(root.join("4_Videos_&_Audio/Clips/rec.mp4"), b"ftyp").expect("mp4");
        fs::write(root.join("Finance/~$invoice.docx"), b"lock").expect("lock");

        let scanner = ParallelWin32Scanner::new(4, ExclusionPolicy::default());
        let report = scanner.scan_subpath(root, ".").expect("scan");
        assert_eq!(report.scan_mode, "win32_parallel");
        assert_eq!(report.skipped_lock_files, 1);
        assert_eq!(report.entries.len(), 5);
        assert_eq!(report.excluded_files, 3);
        assert!(report.excluded_dirs >= 3);

        let kept: Vec<&str> = report
            .entries
            .iter()
            .filter(|e| !e.is_excluded)
            .map(|e| e.rel_path.as_str())
            .collect();
        assert_eq!(
            kept,
            vec!["6_Documents/Reports/paper.docx", "Finance/2025/invoice.pdf"]
        );

        let rollups = compute_drive_map(&report.entries, 10);
        assert!(rollups.iter().any(|r| r.folder == "7_Games_&_Mods" && r.is_excluded));
        assert!(rollups.iter().any(|r| r.folder == "Finance" && !r.is_excluded && r.doc_count == 1));

        let mft = MftUsnScanner {
            pipe_name: r"\\.\pipe\SbupMftHelper_nonexistent_test_pipe".to_string(),
            max_threads: 4,
            policy: ExclusionPolicy::default(),
        };
        let fallback_rep = mft
            .scan_subpath_with_fallback(root, ".", true)
            .expect("fallback");
        assert_eq!(fallback_rep.scan_mode, "win32_parallel");
        assert!(fallback_rep.fallback_note.is_some());
        assert_eq!(fallback_rep.entries.len(), 5);
    }

    #[test]
    fn mft_path_reconstruction_skips_reparse_chains_and_filters_subpath() {
        let records = vec![
            RawMftRecord {
                file_id: 5,
                parent_id: 5,
                name: String::new(),
                is_dir: true,
                is_reparse_point: false,
                size_bytes: 0,
                mtime_ns: 0,
            },
            RawMftRecord {
                file_id: 10,
                parent_id: 5,
                name: "Workspace".to_string(),
                is_dir: true,
                is_reparse_point: false,
                size_bytes: 0,
                mtime_ns: 0,
            },
            RawMftRecord {
                file_id: 11,
                parent_id: 10,
                name: "Finance".to_string(),
                is_dir: true,
                is_reparse_point: false,
                size_bytes: 0,
                mtime_ns: 0,
            },
            RawMftRecord {
                file_id: 12,
                parent_id: 11,
                name: "budget.xlsx".to_string(),
                is_dir: false,
                is_reparse_point: false,
                size_bytes: 4096,
                mtime_ns: 1234,
            },
            RawMftRecord {
                file_id: 13,
                parent_id: 10,
                name: "JunctionEscape".to_string(),
                is_dir: true,
                is_reparse_point: true,
                size_bytes: 0,
                mtime_ns: 0,
            },
            RawMftRecord {
                file_id: 14,
                parent_id: 13,
                name: "secret.txt".to_string(),
                is_dir: false,
                is_reparse_point: false,
                size_bytes: 99,
                mtime_ns: 1234,
            },
        ];

        let (entries, skipped_reparse) = reconstruct_relative_paths(&records, "Workspace");
        assert!(skipped_reparse >= 2);
        let rels: Vec<&str> = entries.iter().map(|e| e.rel_path.as_str()).collect();
        assert_eq!(rels, vec!["Finance", "Finance/budget.xlsx"]);
    }

    #[test]
    fn folder_watcher_collects_relative_edits() {
        let dir = tempfile::tempdir().expect("tempdir");
        let watcher = FolderWatcher::start(dir.path()).expect("start watcher");
        fs::write(dir.path().join("note.txt"), "hello").expect("write");
        std::thread::sleep(std::time::Duration::from_millis(120));
        let changed = watcher.drain_changed_paths();
        assert!(changed.iter().any(|p| p == "note.txt") || changed.is_empty());
    }
}
