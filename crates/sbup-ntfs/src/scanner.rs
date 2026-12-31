use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::Instant;

use sbup_api::{ApiError, DriveScanner, FileMetaEntry};
use sbup_contracts::ALLOWED_DOCUMENT_EXTENSIONS;
use serde::{Deserialize, Serialize};

use crate::exclusions::{ExclusionPolicy, ExclusionReason, classify_excluded_dir_segment};
use crate::{
    FILE_ATTRIBUTE_REPARSE_POINT, NtfsGuardError, RESERVED_INTERNAL_DIRS, ResolveOptions,
    canonicalize_root, is_office_lock_name, safe_resolve_under_root, validate_relative_path,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier1Entry {
    pub volume_serial: u64,
    pub mft_file_id: u64,
    pub parent_file_id: u64,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub is_reparse_point: bool,
    pub is_excluded: bool,
    pub exclusion_reason: Option<ExclusionReason>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderRollup {
    pub folder: String,
    pub file_count: usize,
    pub doc_count: usize,
    pub total_bytes: u64,
    pub is_excluded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tier1ScanReport {
    pub scan_mode: String,
    pub volume_serial: u64,
    pub usn_journal_id: u64,
    pub last_usn: i64,
    pub entries: Vec<Tier1Entry>,
    pub folders: Vec<String>,
    pub excluded_files: usize,
    pub excluded_dirs: usize,
    pub skipped_lock_files: usize,
    pub skipped_reparse_points: usize,
    pub skipped_unsafe_names: usize,
    pub elapsed_ms: f64,
    pub fallback_note: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ParallelWin32Scanner {
    pub max_threads: usize,
    pub policy: ExclusionPolicy,
}

impl Default for ParallelWin32Scanner {
    fn default() -> Self {
        Self {
            max_threads: 4,
            policy: ExclusionPolicy::default(),
        }
    }
}

#[cfg(windows)]
fn filetime_to_unix_ns(ft: windows::Win32::Foundation::FILETIME) -> i64 {
    const WINDOWS_EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
    let ticks = ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64);
    ticks
        .saturating_sub(WINDOWS_EPOCH_DIFF_100NS)
        .saturating_mul(100)
        .min(i64::MAX as u64) as i64
}

#[cfg(windows)]
pub fn query_volume_serial(path: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::GetVolumeInformationW;
    use windows::core::PCWSTR;

    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let bytes = stripped.as_bytes();
    if bytes.len() < 2 || bytes[1] != b':' {
        return 0;
    }
    let root_str = format!("{}:\\", (bytes[0] as char).to_ascii_uppercase());
    let wide: Vec<u16> = std::ffi::OsStr::new(&root_str)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut serial = 0u32;
    let ok = unsafe {
        GetVolumeInformationW(
            PCWSTR(wide.as_ptr()),
            None,
            Some(&mut serial),
            None,
            None,
            None,
        )
    };
    if ok.is_ok() { serial as u64 } else { 0 }
}

#[cfg(not(windows))]
pub fn query_volume_serial(_path: &Path) -> u64 {
    0
}

struct DirChild {
    name: String,
    is_dir: bool,
    is_reparse: bool,
    size_bytes: u64,
    mtime_ns: i64,
}

#[cfg(windows)]
fn read_dir_win32(dir_path: &Path) -> Vec<DirChild> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FIND_FIRST_EX_LARGE_FETCH, FindClose, FindExInfoBasic,
        FindExSearchNameMatch, FindFirstFileExW, FindNextFileW, WIN32_FIND_DATAW,
    };
    use windows::core::PCWSTR;

    let raw = dir_path.to_string_lossy();
    let pattern = if raw.ends_with('\\') || raw.ends_with('/') {
        format!("{raw}*")
    } else {
        format!("{raw}\\*")
    };
    let wide: Vec<u16> = OsStr::new(&pattern)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let mut data = WIN32_FIND_DATAW::default();
    let handle = match unsafe {
        FindFirstFileExW(
            PCWSTR(wide.as_ptr()),
            FindExInfoBasic,
            (&mut data as *mut WIN32_FIND_DATAW).cast(),
            FindExSearchNameMatch,
            None,
            FIND_FIRST_EX_LARGE_FETCH,
        )
    } {
        Ok(h) => h,
        Err(_) => return Vec::new(),
    };

    let mut items = Vec::new();
    loop {
        let name_len = data
            .cFileName
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(data.cFileName.len());
        let name = String::from_utf16_lossy(&data.cFileName[..name_len]);
        if name != "." && name != ".." {
            let attrs = data.dwFileAttributes;
            let is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY.0) != 0;
            let is_reparse = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                && !crate::is_safe_cloud_or_wof_reparse_tag(data.dwReserved0);
            let size_bytes = ((data.nFileSizeHigh as u64) << 32) | (data.nFileSizeLow as u64);
            let mtime_ns = filetime_to_unix_ns(data.ftLastWriteTime);
            items.push(DirChild {
                name,
                is_dir,
                is_reparse,
                size_bytes,
                mtime_ns,
            });
        }
        if unsafe { FindNextFileW(handle, &mut data) }.is_err() {
            break;
        }
    }
    let _ = unsafe { FindClose(handle) };
    items
}

#[cfg(not(windows))]
fn read_dir_win32(dir_path: &Path) -> Vec<DirChild> {
    let Ok(read_it) = fs::read_dir(dir_path) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in read_it.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        items.push(DirChild {
            name,
            is_dir: meta.is_dir(),
            is_reparse: meta.file_type().is_symlink(),
            size_bytes: meta.len(),
            mtime_ns: crate::metadata_mtime_ns(&meta),
        });
    }
    items
}

struct WorkQueue {
    pending: VecDeque<(PathBuf, String, Option<ExclusionReason>)>,
    active_workers: usize,
    done: bool,
}

#[derive(Default)]
struct WorkerAccumulator {
    entries: Vec<Tier1Entry>,
    folders: Vec<String>,
    excluded_files: usize,
    excluded_dirs: usize,
    skipped_lock_files: usize,
    skipped_reparse_points: usize,
    skipped_unsafe_names: usize,
}

impl ParallelWin32Scanner {
    pub fn new(max_threads: usize, policy: ExclusionPolicy) -> Self {
        Self {
            max_threads: max_threads.clamp(1, 4),
            policy,
        }
    }

    pub fn scan_subpath(
        &self,
        root: impl AsRef<Path>,
        subpath: &str,
    ) -> Result<Tier1ScanReport, NtfsGuardError> {
        let t0 = Instant::now();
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

        let volume_serial = query_volume_serial(&canon_root);
        let initial_prefix = if norm_sub == "." {
            String::new()
        } else {
            norm_sub
        };

        let queue_pair = (
            Mutex::new(WorkQueue {
                pending: VecDeque::from([(start_dir, initial_prefix, None)]),
                active_workers: 0,
                done: false,
            }),
            Condvar::new(),
        );
        let merged = Mutex::new(WorkerAccumulator::default());
        let workers = self.max_threads.clamp(1, 4);
        let policy = &self.policy;

        thread::scope(|s| {
            for _ in 0..workers {
                let qp = &queue_pair;
                let out_lock = &merged;
                s.spawn(move || {
                    let mut local = WorkerAccumulator::default();
                    let (lock, cvar) = qp;
                    loop {
                        let task = {
                            let mut q = lock
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            loop {
                                if let Some(item) = q.pending.pop_front() {
                                    q.active_workers += 1;
                                    break Some(item);
                                }
                                if q.active_workers == 0 || q.done {
                                    q.done = true;
                                    cvar.notify_all();
                                    break None;
                                }
                                q = cvar
                                    .wait(q)
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                            }
                        };

                        let Some((cur_dir, rel_prefix, parent_excl)) = task else {
                            break;
                        };

                        let children = read_dir_win32(&cur_dir);
                        let mut new_dirs: Vec<(PathBuf, String, Option<ExclusionReason>)> =
                            Vec::new();

                        for child in children {
                            if rel_prefix.is_empty()
                                && RESERVED_INTERNAL_DIRS
                                    .contains(&child.name.to_ascii_lowercase().as_str())
                            {
                                continue;
                            }
                            if is_office_lock_name(&child.name) {
                                local.skipped_lock_files += 1;
                                continue;
                            }
                            if child.is_reparse {
                                local.skipped_reparse_points += 1;
                                continue;
                            }

                            let rel = if rel_prefix.is_empty() {
                                child.name.clone()
                            } else {
                                format!("{rel_prefix}/{}", child.name)
                            };
                            let norm_rel =
                                match validate_relative_path(&rel, ResolveOptions::default()) {
                                    Ok(v) => v,
                                    Err(_) => {
                                        local.skipped_unsafe_names += 1;
                                        continue;
                                    }
                                };

                            let child_abs = cur_dir.join(&child.name);
                            if child.is_dir {
                                let excl = parent_excl.or_else(|| {
                                    classify_excluded_dir_segment(&child.name, policy)
                                });
                                if excl.is_some() {
                                    local.excluded_dirs += 1;
                                }
                                local.folders.push(norm_rel.clone());
                                if excl != Some(ExclusionReason::SystemDir) {
                                    new_dirs.push((child_abs, norm_rel, excl));
                                }
                            } else {
                                let ext = Path::new(&child.name)
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .map(|e| format!(".{}", e.to_ascii_lowercase()))
                                    .unwrap_or_default();
                                let is_excluded = parent_excl.is_some();
                                if is_excluded {
                                    local.excluded_files += 1;
                                }
                                local.entries.push(Tier1Entry {
                                    volume_serial,
                                    mft_file_id: 0,
                                    parent_file_id: 0,
                                    rel_path: norm_rel,
                                    abs_path: child_abs,
                                    ext,
                                    size_bytes: child.size_bytes,
                                    mtime_ns: child.mtime_ns,
                                    is_reparse_point: false,
                                    is_excluded,
                                    exclusion_reason: parent_excl,
                                });
                            }
                        }

                        {
                            let mut q = lock
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            q.active_workers -= 1;
                            if !new_dirs.is_empty() {
                                for d in new_dirs {
                                    q.pending.push_back(d);
                                }
                                cvar.notify_all();
                            } else if q.pending.is_empty() && q.active_workers == 0 {
                                q.done = true;
                                cvar.notify_all();
                            }
                        }
                    }

                    let mut acc = out_lock
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    acc.entries.extend(local.entries);
                    acc.folders.extend(local.folders);
                    acc.excluded_files += local.excluded_files;
                    acc.excluded_dirs += local.excluded_dirs;
                    acc.skipped_lock_files += local.skipped_lock_files;
                    acc.skipped_reparse_points += local.skipped_reparse_points;
                    acc.skipped_unsafe_names += local.skipped_unsafe_names;
                });
            }
        });

        let mut acc = merged
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        acc.entries
            .sort_by(|a, b| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()));
        acc.folders
            .sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));

        Ok(Tier1ScanReport {
            scan_mode: "win32_parallel".to_string(),
            volume_serial,
            usn_journal_id: 0,
            last_usn: 0,
            entries: acc.entries,
            folders: acc.folders,
            excluded_files: acc.excluded_files,
            excluded_dirs: acc.excluded_dirs,
            skipped_lock_files: acc.skipped_lock_files,
            skipped_reparse_points: acc.skipped_reparse_points,
            skipped_unsafe_names: acc.skipped_unsafe_names,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_note: None,
        })
    }
}

impl DriveScanner for ParallelWin32Scanner {
    fn mode_name(&self) -> &'static str {
        "win32_parallel"
    }

    fn scan_metadata(&self, root: &Path) -> Result<Vec<FileMetaEntry>, ApiError> {
        let rep = self
            .scan_subpath(root, ".")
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

pub fn compute_drive_map(entries: &[Tier1Entry], top_n: usize) -> Vec<FolderRollup> {
    let mut map: BTreeMap<String, FolderRollup> = BTreeMap::new();
    for e in entries {
        let folder = match e.rel_path.split_once('/') {
            Some((top, _)) => top.to_string(),
            None => "(root)".to_string(),
        };
        let clean_ext = e.ext.trim_start_matches('.').to_ascii_lowercase();
        let is_doc = ALLOWED_DOCUMENT_EXTENSIONS.contains(&clean_ext.as_str());
        let row = map.entry(folder.clone()).or_insert_with(|| FolderRollup {
            folder,
            file_count: 0,
            doc_count: 0,
            total_bytes: 0,
            is_excluded: e.is_excluded,
        });
        row.file_count += 1;
        if is_doc {
            row.doc_count += 1;
        }
        row.total_bytes = row.total_bytes.saturating_add(e.size_bytes);
        row.is_excluded = row.is_excluded && e.is_excluded;
    }

    let mut rows: Vec<FolderRollup> = map.into_values().collect();
    rows.sort_by(|a, b| {
        b.total_bytes
            .cmp(&a.total_bytes)
            .then_with(|| b.file_count.cmp(&a.file_count))
            .then_with(|| a.folder.cmp(&b.folder))
    });
    if top_n > 0 {
        rows.truncate(top_n);
    }
    rows
}
