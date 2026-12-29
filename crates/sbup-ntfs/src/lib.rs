use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

#[cfg(windows)]
use std::os::windows::fs::MetadataExt;

use sbup_api::{ApiError, DriveScanner, FileMetaEntry};
use sbup_contracts::ALLOWED_DOCUMENT_EXTENSIONS;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

pub const INTERNAL_STATE_DIR: &str = ".sbup";
pub const INTERNAL_QUARANTINE_DIR: &str = ".sbup_quarantine";

const RESERVED_INTERNAL_DIRS: &[&str] = &[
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

const BLOCKED_OPEN_EXTENSIONS: &[&str] = &[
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

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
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
}
