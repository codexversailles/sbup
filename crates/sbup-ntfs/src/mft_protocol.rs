use std::collections::{HashMap, HashSet};
use std::env;

use serde::{Deserialize, Serialize};

use crate::{RESERVED_INTERNAL_DIRS, ResolveOptions, is_office_lock_name, validate_relative_path};

pub const MFT_HELPER_VERSION: &str = "0.1.0";
pub const READ_ONLY_PIPE_SDDL: &str = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;IU)";

pub fn build_pipe_sddl_for_user_sid(user_sid: Option<&str>) -> String {
    match user_sid {
        Some(sid)
            if sid.starts_with("S-1-")
                && sid
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b == b'S' || b == b'-') =>
        {
            format!("D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;{sid})(A;;GRGW;;;IU)")
        }
        _ => READ_ONLY_PIPE_SDDL.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MftEntry {
    pub mft_file_id: u64,
    pub parent_file_id: u64,
    pub rel_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub is_dir: bool,
    pub is_reparse_point: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MftDeltaItem {
    pub mft_file_id: u64,
    pub parent_file_id: u64,
    pub rel_path: Option<String>,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub deleted: bool,
    pub is_reparse_point: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum MftRequest {
    Ping,
    EnumVolume {
        drive_letter: char,
        root_subpath: String,
    },
    ReadUsnDelta {
        drive_letter: char,
        usn_journal_id: u64,
        start_usn: i64,
        root_subpath: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MftResponse {
    Pong {
        version: String,
        read_only: bool,
    },
    VolumeSnapshot {
        volume_serial: u64,
        usn_journal_id: u64,
        next_usn: i64,
        entries: Vec<MftEntry>,
        elapsed_ms: f64,
    },
    UsnDelta {
        volume_serial: u64,
        usn_journal_id: u64,
        next_usn: i64,
        items: Vec<MftDeltaItem>,
        elapsed_ms: f64,
    },
    RescanRequired {
        reason: String,
    },
    Error {
        code: String,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMftRecord {
    pub file_id: u64,
    pub parent_id: u64,
    pub name: String,
    pub is_dir: bool,
    pub is_reparse_point: bool,
    pub size_bytes: u64,
    pub mtime_ns: i64,
}

pub fn pipe_name_for_current_user() -> String {
    let user = env::var("USERNAME").unwrap_or_else(|_| "local".to_string());
    let domain = env::var("USERDOMAIN").unwrap_or_else(|_| "host".to_string());
    let key = format!("{}|{}", domain.to_ascii_lowercase(), user.to_ascii_lowercase());
    let hash = blake3::hash(key.as_bytes()).to_hex();
    format!(r"\\.\pipe\SbupMftHelper_{}", &hash[..12])
}

pub fn extract_drive_and_subpath(canon_root: &std::path::Path) -> Option<(char, String)> {
    let raw = canon_root.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let bytes = stripped.as_bytes();
    if bytes.len() < 2 || bytes[1] != b':' {
        return None;
    }
    let drive = (bytes[0] as char).to_ascii_uppercase();
    if !drive.is_ascii_alphabetic() {
        return None;
    }
    let rest = stripped[2..].trim_start_matches(['\\', '/']);
    let norm = rest.replace('\\', "/").trim_end_matches('/').to_string();
    Some((drive, norm))
}

pub fn reconstruct_relative_paths(
    records: &[RawMftRecord],
    root_subpath: &str,
) -> (Vec<MftEntry>, usize) {
    let mut dir_map: HashMap<u64, &RawMftRecord> = HashMap::new();
    for rec in records {
        if rec.is_dir {
            dir_map.insert(rec.file_id, rec);
        }
    }

    let root_norm = root_subpath
        .replace('\\', "/")
        .trim_matches('/')
        .to_string();
    let root_segs: Vec<String> = if root_norm.is_empty() {
        Vec::new()
    } else {
        root_norm
            .split('/')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect()
    };

    let mut out = Vec::new();
    let mut skipped_reparse = 0usize;

    for rec in records {
        if rec.is_reparse_point {
            skipped_reparse += 1;
            continue;
        }
        if is_office_lock_name(&rec.name) {
            continue;
        }

        let mut segs: Vec<&str> = vec![rec.name.as_str()];
        let mut cur_parent = rec.parent_id;
        let mut seen: HashSet<u64> = HashSet::new();
        seen.insert(rec.file_id);
        let mut blocked = false;

        for _ in 0..128 {
            if !seen.insert(cur_parent) {
                break;
            }
            match dir_map.get(&cur_parent) {
                Some(parent_rec) => {
                    if parent_rec.is_reparse_point {
                        blocked = true;
                        skipped_reparse += 1;
                        break;
                    }
                    if !parent_rec.name.is_empty() && parent_rec.name != "." {
                        segs.push(parent_rec.name.as_str());
                    }
                    if parent_rec.parent_id == parent_rec.file_id {
                        break;
                    }
                    cur_parent = parent_rec.parent_id;
                }
                None => break,
            }
        }
        if blocked {
            continue;
        }

        segs.reverse();
        let sub_rel = if root_segs.is_empty() {
            segs.join("/")
        } else if segs.len() > root_segs.len()
            && segs
                .iter()
                .take(root_segs.len())
                .zip(root_segs.iter())
                .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            segs[root_segs.len()..].join("/")
        } else {
            continue;
        };

        if sub_rel.is_empty() {
            continue;
        }
        let first_seg = sub_rel.split('/').next().unwrap_or("").to_ascii_lowercase();
        if RESERVED_INTERNAL_DIRS.contains(&first_seg.as_str()) {
            continue;
        }
        let Ok(norm_rel) = validate_relative_path(&sub_rel, ResolveOptions::default()) else {
            continue;
        };

        let ext = if rec.is_dir {
            String::new()
        } else {
            std::path::Path::new(&rec.name)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{}", e.to_ascii_lowercase()))
                .unwrap_or_default()
        };

        out.push(MftEntry {
            mft_file_id: rec.file_id,
            parent_file_id: rec.parent_id,
            rel_path: norm_rel,
            ext,
            size_bytes: rec.size_bytes,
            mtime_ns: rec.mtime_ns,
            is_dir: rec.is_dir,
            is_reparse_point: false,
        });
    }

    out.sort_by(|a, b| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()));
    (out, skipped_reparse)
}
