use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

use sbup_api::{ApiError, DriveScanner, FileMetaEntry};

use crate::exclusions::{ExclusionPolicy, is_rel_path_excluded};
use crate::mft_protocol::{
    MftEntry, MftRequest, MftResponse, extract_drive_and_subpath, pipe_name_for_current_user,
};
use crate::scanner::{ParallelWin32Scanner, Tier1Entry, Tier1ScanReport};
use crate::{
    NtfsGuardError, ResolveOptions, canonicalize_root, safe_resolve_under_root,
    validate_relative_path,
};

pub const MAX_PIPE_FRAME_BYTES: u64 = 64 * 1024 * 1024;

pub fn parse_framed_pipe_response<R: Read>(
    reader: R,
    max_bytes: u64,
) -> Result<MftResponse, String> {
    let mut limited = BufReader::new(reader.take(max_bytes.saturating_add(1)));
    let mut line = String::new();
    let n = limited
        .read_line(&mut line)
        .map_err(|e| format!("pipe read failed: {e}"))?;
    if n as u64 > max_bytes {
        return Err(format!("helper frame exceeds max allowed {max_bytes} bytes"));
    }
    if line.trim().is_empty() {
        return Err("empty response from MFT helper".to_string());
    }
    serde_json::from_str::<MftResponse>(line.trim())
        .map_err(|e| format!("invalid helper JSON: {e}"))
}

pub fn filter_helper_entries(
    canon_root: &Path,
    volume_serial: u64,
    raw_entries: Vec<MftEntry>,
    policy: &ExclusionPolicy,
) -> (Vec<Tier1Entry>, Vec<String>, usize, usize, usize, usize) {
    let mut entries = Vec::with_capacity(raw_entries.len());
    let mut folders = Vec::new();
    let mut excluded_files = 0usize;
    let mut excluded_dirs = 0usize;
    let mut skipped_reparse_points = 0usize;
    let mut skipped_unsafe_names = 0usize;

    for item in raw_entries {
        if item.is_reparse_point {
            skipped_reparse_points += 1;
            continue;
        }
        let Ok(norm_check) = validate_relative_path(&item.rel_path, ResolveOptions::default()) else {
            skipped_unsafe_names += 1;
            continue;
        };
        let excl = is_rel_path_excluded(&norm_check, item.is_dir, policy);
        if excl.is_some() {
            if item.is_dir {
                excluded_dirs += 1;
                folders.push(norm_check);
            } else {
                excluded_files += 1;
                entries.push(Tier1Entry {
                    volume_serial,
                    mft_file_id: item.mft_file_id,
                    parent_file_id: item.parent_file_id,
                    rel_path: norm_check.clone(),
                    abs_path: canon_root.join(&norm_check),
                    ext: item.ext,
                    size_bytes: item.size_bytes,
                    mtime_ns: item.mtime_ns,
                    is_reparse_point: false,
                    is_excluded: true,
                    exclusion_reason: excl,
                });
            }
            continue;
        }
        let (norm_rel, abs_path) = match safe_resolve_under_root(
            canon_root,
            &norm_check,
            ResolveOptions::default(),
        ) {
            Ok(v) => v,
            Err(NtfsGuardError::ReparsePoint(_)) => {
                skipped_reparse_points += 1;
                continue;
            }
            Err(_) => {
                skipped_unsafe_names += 1;
                continue;
            }
        };
        if item.is_dir {
            folders.push(norm_rel);
        } else {
            let (size_bytes, mtime_ns) = if item.size_bytes == 0 && item.mtime_ns == 0 {
                fs::symlink_metadata(&abs_path)
                    .map(|m| (m.len(), crate::metadata_mtime_ns(&m)))
                    .unwrap_or((0, 0))
            } else {
                (item.size_bytes, item.mtime_ns)
            };
            entries.push(Tier1Entry {
                volume_serial,
                mft_file_id: item.mft_file_id,
                parent_file_id: item.parent_file_id,
                rel_path: norm_rel,
                abs_path,
                ext: item.ext,
                size_bytes,
                mtime_ns,
                is_reparse_point: false,
                is_excluded: false,
                exclusion_reason: None,
            });
        }
    }

    (
        entries,
        folders,
        excluded_files,
        excluded_dirs,
        skipped_reparse_points,
        skipped_unsafe_names,
    )
}

#[derive(Debug, Clone)]
pub struct MftUsnScanner {
    pub pipe_name: String,
    pub max_threads: usize,
    pub policy: ExclusionPolicy,
}

impl Default for MftUsnScanner {
    fn default() -> Self {
        Self {
            pipe_name: pipe_name_for_current_user(),
            max_threads: 4,
            policy: ExclusionPolicy::default(),
        }
    }
}

impl MftUsnScanner {
    pub fn send_request(&self, req: &MftRequest) -> Result<MftResponse, String> {
        let mut pipe = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.pipe_name)
            .map_err(|e| format!("helper pipe unavailable ({}): {e}", self.pipe_name))?;
        let mut payload = serde_json::to_string(req).map_err(|e| e.to_string())?;
        payload.push('\n');
        pipe.write_all(payload.as_bytes())
            .map_err(|e| format!("pipe write failed: {e}"))?;
        pipe.flush()
            .map_err(|e| format!("pipe flush failed: {e}"))?;

        parse_framed_pipe_response(pipe, MAX_PIPE_FRAME_BYTES)
    }

    pub fn ping_helper(&self) -> Result<(String, bool), String> {
        match self.send_request(&MftRequest::Ping)? {
            MftResponse::Pong { version, read_only } => Ok((version, read_only)),
            MftResponse::Error { code, message } => Err(format!("[{code}] {message}")),
            other => Err(format!("unexpected ping response: {other:?}")),
        }
    }

    pub fn try_scan_via_helper(
        &self,
        root: &Path,
        subpath: &str,
    ) -> Result<Tier1ScanReport, String> {
        let t0 = Instant::now();
        let canon_root = canonicalize_root(root).map_err(|e| e.to_string())?;
        let (norm_sub, _) = safe_resolve_under_root(
            &canon_root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )
        .map_err(|e| e.to_string())?;
        let (drive_letter, root_sub) = extract_drive_and_subpath(&canon_root)
            .ok_or_else(|| "root path is not on a local drive letter".to_string())?;
        let target_sub = if norm_sub == "." {
            root_sub
        } else if root_sub.is_empty() {
            norm_sub
        } else {
            format!("{root_sub}/{norm_sub}")
        };

        let resp = self.send_request(&MftRequest::EnumVolume {
            drive_letter,
            root_subpath: target_sub,
        })?;

        match resp {
            MftResponse::VolumeSnapshot {
                volume_serial,
                usn_journal_id,
                next_usn,
                entries: raw_entries,
                ..
            } => {
                let (
                    entries,
                    folders,
                    excluded_files,
                    excluded_dirs,
                    skipped_reparse_points,
                    skipped_unsafe_names,
                ) = filter_helper_entries(&canon_root, volume_serial, raw_entries, &self.policy);

                Ok(Tier1ScanReport {
                    scan_mode: "ntfs_mft_usn".to_string(),
                    volume_serial,
                    usn_journal_id,
                    last_usn: next_usn,
                    entries,
                    folders,
                    excluded_files,
                    excluded_dirs,
                    skipped_lock_files: 0,
                    skipped_reparse_points,
                    skipped_unsafe_names,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    fallback_note: None,
                })
            }
            MftResponse::RescanRequired { reason } => Err(format!("rescan required: {reason}")),
            MftResponse::Error { code, message } => Err(format!("[{code}] {message}")),
            other => Err(format!("unexpected MFT response: {other:?}")),
        }
    }

    pub fn scan_subpath_with_fallback(
        &self,
        root: impl AsRef<Path>,
        subpath: &str,
        use_turbo_ntfs: bool,
    ) -> Result<Tier1ScanReport, NtfsGuardError> {
        let fallback = ParallelWin32Scanner::new(self.max_threads, self.policy.clone());
        if !use_turbo_ntfs {
            return fallback.scan_subpath(root, subpath);
        }
        let is_drive_root = canonicalize_root(root.as_ref())
            .ok()
            .and_then(|c| extract_drive_and_subpath(&c))
            .map(|(_, root_sub)| root_sub.is_empty() && (subpath == "." || subpath.is_empty()))
            .unwrap_or(false);
        if !is_drive_root {
            return fallback.scan_subpath(root, subpath);
        }
        match self.try_scan_via_helper(root.as_ref(), subpath) {
            Ok(report) => Ok(report),
            Err(reason) => {
                let mut report = fallback.scan_subpath(root, subpath)?;
                report.fallback_note = Some(format!(
                    "NTFS MFT helper unavailable ({reason}); used parallel Win32 scanner"
                ));
                Ok(report)
            }
        }
    }
}

impl DriveScanner for MftUsnScanner {
    fn mode_name(&self) -> &'static str {
        "ntfs_mft_usn"
    }

    fn scan_metadata(&self, root: &Path) -> Result<Vec<FileMetaEntry>, ApiError> {
        let rep = self
            .scan_subpath_with_fallback(root, ".", true)
            .map_err(|e| ApiError::Scanner(e.to_string()))?;
        Ok(rep
            .entries
            .into_iter()
            .map(|e| FileMetaEntry {
                volume_serial: e.volume_serial,
                mft_file_id: e.mft_file_id,
                parent_file_id: e.parent_file_id,
                rel_path: e.rel_path,
                ext: e.ext,
                size_bytes: e.size_bytes,
                mtime_ns: e.mtime_ns,
                is_reparse_point: e.is_reparse_point,
            })
            .collect())
    }
}
