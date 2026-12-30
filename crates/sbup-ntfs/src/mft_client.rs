use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use sbup_api::{ApiError, DriveScanner, FileMetaEntry};

use crate::exclusions::{ExclusionPolicy, is_rel_path_excluded};
use crate::mft_protocol::{
    MftRequest, MftResponse, extract_drive_and_subpath, pipe_name_for_current_user,
};
use crate::scanner::{ParallelWin32Scanner, Tier1Entry, Tier1ScanReport};
use crate::{NtfsGuardError, ResolveOptions, canonicalize_root, safe_resolve_under_root};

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

        let mut reader = BufReader::new(pipe);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("pipe read failed: {e}"))?;
        if line.trim().is_empty() {
            return Err("empty response from MFT helper".to_string());
        }
        serde_json::from_str::<MftResponse>(line.trim())
            .map_err(|e| format!("invalid helper JSON: {e}"))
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
                let mut entries = Vec::with_capacity(raw_entries.len());
                let mut folders = Vec::new();
                let mut excluded_files = 0usize;
                let mut excluded_dirs = 0usize;

                for item in raw_entries {
                    let excl = is_rel_path_excluded(&item.rel_path, item.is_dir, &self.policy);
                    if item.is_dir {
                        if excl.is_some() {
                            excluded_dirs += 1;
                        }
                        folders.push(item.rel_path);
                    } else {
                        let abs_path = canon_root.join(item.rel_path.replace('/', "\\"));
                        let (size_bytes, mtime_ns) = if item.size_bytes == 0 && item.mtime_ns == 0 {
                            fs::symlink_metadata(&abs_path)
                                .map(|m| (m.len(), crate::metadata_mtime_ns(&m)))
                                .unwrap_or((0, 0))
                        } else {
                            (item.size_bytes, item.mtime_ns)
                        };
                        let is_excluded = excl.is_some();
                        if is_excluded {
                            excluded_files += 1;
                        }
                        entries.push(Tier1Entry {
                            volume_serial,
                            mft_file_id: item.mft_file_id,
                            parent_file_id: item.parent_file_id,
                            rel_path: item.rel_path,
                            abs_path,
                            ext: item.ext,
                            size_bytes,
                            mtime_ns,
                            is_reparse_point: item.is_reparse_point,
                            is_excluded,
                            exclusion_reason: excl,
                        });
                    }
                }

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
                    skipped_reparse_points: 0,
                    skipped_unsafe_names: 0,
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
