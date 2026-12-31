use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use sbup_contracts::{
    DryRunManifestV2, EMBEDDED_SCHEMA_SQL, ManifestKind, ManifestStatus, OperationKind,
    PlannedOperationV2, SchemaError,
};
use sbup_ntfs::{
    FAST_FINGERPRINT_THRESHOLD_BYTES, INTERNAL_QUARANTINE_DIR, NtfsGuardError, ResolveOptions,
    canonicalize_root, compute_bytes_sha256, compute_journal_fingerprint, constant_time_hex_eq,
    is_reparse_or_symlink, prune_empty_ancestors, safe_resolve_under_root,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum JournalError {
    #[error("[hash_mismatch] {0}")]
    HashMismatch(String),
    #[error("[manifest_not_pending] {0}")]
    NotPending(String),
    #[error("[toctou_conflict] {0}")]
    ToctouConflict(String),
    #[error("[destination_exists] {0}")]
    DestinationExists(String),
    #[error("[not_found] {0}")]
    NotFound(String),
    #[error("[noop_operation] {0}")]
    NoopOperation(String),
    #[error("[invalid_operation] {0}")]
    InvalidOperation(String),
    #[error(transparent)]
    Ntfs(#[from] NtfsGuardError),
    #[error(transparent)]
    Schema(#[from] SchemaError),
    #[error("[sqlite_error] {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("[json_error] {0}")]
    Json(#[from] serde_json::Error),
    #[error("[io_error] {0}")]
    Io(#[from] std::io::Error),
}

impl JournalError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::HashMismatch(_) => "hash_mismatch",
            Self::NotPending(_) => "manifest_not_pending",
            Self::ToctouConflict(_) => "toctou_conflict",
            Self::DestinationExists(_) => "destination_exists",
            Self::NotFound(_) => "not_found",
            Self::NoopOperation(_) => "noop_operation",
            Self::InvalidOperation(_) => "invalid_operation",
            Self::Ntfs(e) => e.code(),
            Self::Schema(_) => "schema_error",
            Self::Sql(_) => "sqlite_error",
            Self::Json(_) => "json_error",
            Self::Io(_) => "io_error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutedOpReceipt {
    pub seq_no: usize,
    pub op: OperationKind,
    pub old_rel_path: String,
    pub new_rel_path: String,
    pub tag_value: Option<String>,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub tx_id: String,
    pub manifest_id: String,
    pub manifest_sha256: String,
    pub applied_count: usize,
    pub operations: Vec<ExecutedOpReceipt>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoneOpReceipt {
    pub row_id: i64,
    pub op: OperationKind,
    pub restored_to: String,
    pub reverted_from: String,
    pub tag_value: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoReceipt {
    pub tx_id: String,
    pub restored_count: usize,
    pub operations: Vec<UndoneOpReceipt>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalEntryView {
    pub id: i64,
    pub tx_id: String,
    pub manifest_id: String,
    pub seq_no: i64,
    pub op: String,
    pub old_rel_path: String,
    pub new_rel_path: String,
    pub tag_value: Option<String>,
    pub sha256_before: String,
    pub sha256_after: String,
    pub status: String,
    pub timestamp: String,
    pub rolled_back_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSummaryView {
    pub manifest_id: String,
    pub manifest_sha256: String,
    pub kind: String,
    pub status: String,
    pub op_count: usize,
    pub created_at: String,
    pub applied_at: Option<String>,
    pub tx_id: Option<String>,
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

pub fn now_utc_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

pub fn generate_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let seed = format!("{prefix}:{nanos}:{pid}:{seq}");
    let hex = blake3::hash(seed.as_bytes()).to_hex();
    format!("{prefix}_{}", &hex[..16])
}

fn canonicalize_value(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(canonicalize_value).collect()),
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_value(v)))
                .collect();
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        other => other,
    }
}

pub fn compute_manifest_hash(
    kind: ManifestKind,
    operations: &[PlannedOperationV2],
) -> Result<String, JournalError> {
    let payload = serde_json::json!({
        "schema_version": "2.0.0",
        "kind": kind,
        "operations": operations,
    });
    let canonical = canonicalize_value(payload);
    let encoded = serde_json::to_vec(&canonical)?;
    Ok(compute_bytes_sha256(&encoded))
}

fn is_valid_tag(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    if bytes.is_empty() || bytes.len() > 40 {
        return false;
    }
    if !matches!(bytes[0], b'a'..=b'z' | b'0'..=b'9') {
        return false;
    }
    bytes
        .iter()
        .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}

fn kind_to_db(kind: ManifestKind) -> &'static str {
    match kind {
        ManifestKind::CommandMove => "command_move",
        ManifestKind::FindAndMove => "find_and_move",
        ManifestKind::BatchSort => "batch_sort",
        ManifestKind::DedupQuarantine => "dedup_quarantine",
        ManifestKind::CommandRename => "command_rename",
        ManifestKind::CommandTag => "command_tag",
    }
}

fn kind_from_db(raw: &str) -> Result<ManifestKind, JournalError> {
    match raw {
        "command_move" => Ok(ManifestKind::CommandMove),
        "find_and_move" => Ok(ManifestKind::FindAndMove),
        "batch_sort" => Ok(ManifestKind::BatchSort),
        "dedup_quarantine" => Ok(ManifestKind::DedupQuarantine),
        "command_rename" => Ok(ManifestKind::CommandRename),
        "command_tag" => Ok(ManifestKind::CommandTag),
        other => Err(JournalError::InvalidOperation(format!(
            "unknown manifest kind: {other}"
        ))),
    }
}

fn status_to_db(status: ManifestStatus) -> &'static str {
    match status {
        ManifestStatus::Pending => "PENDING",
        ManifestStatus::Applied => "APPLIED",
        ManifestStatus::Cancelled => "CANCELLED",
        ManifestStatus::Failed => "FAILED",
        ManifestStatus::Expired => "EXPIRED",
    }
}

fn status_from_db(raw: &str) -> Result<ManifestStatus, JournalError> {
    match raw {
        "PENDING" => Ok(ManifestStatus::Pending),
        "APPLIED" => Ok(ManifestStatus::Applied),
        "CANCELLED" => Ok(ManifestStatus::Cancelled),
        "FAILED" => Ok(ManifestStatus::Failed),
        "EXPIRED" => Ok(ManifestStatus::Expired),
        other => Err(JournalError::InvalidOperation(format!(
            "unknown manifest status: {other}"
        ))),
    }
}

fn op_to_db(op: OperationKind) -> &'static str {
    match op {
        OperationKind::Move => "MOVE",
        OperationKind::Rename => "RENAME",
        OperationKind::Quarantine => "QUARANTINE",
        OperationKind::Tag => "TAG",
    }
}

fn op_from_db(raw: &str) -> Result<OperationKind, JournalError> {
    match raw {
        "MOVE" => Ok(OperationKind::Move),
        "RENAME" => Ok(OperationKind::Rename),
        "QUARANTINE" => Ok(OperationKind::Quarantine),
        "TAG" => Ok(OperationKind::Tag),
        other => Err(JournalError::InvalidOperation(format!(
            "unknown operation kind: {other}"
        ))),
    }
}

fn rel_key(rel: &str) -> String {
    #[cfg(windows)]
    {
        rel.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        rel.to_string()
    }
}

fn extension_lower(rel: &str) -> String {
    Path::new(rel)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

fn parent_rel(rel: &str) -> &str {
    match rel.rsplit_once('/') {
        Some((p, _)) => p,
        None => "",
    }
}

fn file_mtime_ns(path: &Path) -> Result<i64, JournalError> {
    let meta = fs::symlink_metadata(path)?;
    Ok(meta
        .modified()
        .ok()
        .and_then(|ts| ts.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0))
}

fn create_dirs_tracking_new(
    root: &Path,
    dst_rel_path: &str,
    created: &mut Vec<String>,
    created_keys: &mut HashSet<String>,
) -> Result<(), JournalError> {
    let parent = parent_rel(dst_rel_path);
    if parent.is_empty() {
        return Ok(());
    }
    let mut cur_abs = root.to_path_buf();
    let mut rel_accum = String::new();
    for seg in parent.split('/') {
        if seg.is_empty() {
            continue;
        }
        cur_abs.push(seg);
        if !rel_accum.is_empty() {
            rel_accum.push('/');
        }
        rel_accum.push_str(seg);
        if fs::symlink_metadata(&cur_abs).is_err() {
            fs::create_dir(&cur_abs)?;
            let key = rel_key(&rel_accum);
            if created_keys.insert(key) {
                created.push(rel_accum.clone());
            }
        }
    }
    Ok(())
}

fn remove_created_dirs_if_empty(root: &Path, created_dirs: &[String]) {
    let mut sorted: Vec<&str> = created_dirs.iter().map(String::as_str).collect();
    sorted.sort_by(|a, b| {
        b.matches('/')
            .count()
            .cmp(&a.matches('/').count())
            .then_with(|| b.len().cmp(&a.len()))
    });
    for dir_rel in sorted {
        let Ok((_, abs_dir)) = safe_resolve_under_root(
            root,
            dir_rel,
            ResolveOptions {
                allow_dot: false,
                allow_internal: false,
                allow_quarantine: true,
            },
        ) else {
            continue;
        };
        if !abs_dir.is_dir() || is_reparse_or_symlink(&abs_dir) {
            continue;
        }
        let is_empty = match fs::read_dir(&abs_dir) {
            Ok(mut it) => it.next().is_none(),
            Err(_) => false,
        };
        if is_empty {
            let _ = fs::remove_dir(&abs_dir);
        }
    }
}

struct ResolvedPreflightOp {
    op: PlannedOperationV2,
    src_abs: PathBuf,
    dst_abs: PathBuf,
}

struct ManifestClaimGuard<'a> {
    mgr: &'a UndoJournalManager,
    manifest_id: String,
    released: bool,
}

impl<'a> ManifestClaimGuard<'a> {
    fn acquire(mgr: &'a UndoJournalManager, manifest_id: &str) -> Result<Self, JournalError> {
        let mut conn = mgr.open_connection()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let status: String = tx
            .query_row(
                "SELECT status FROM manifests WHERE manifest_id = ?1",
                params![manifest_id],
                |row| row.get(0),
            )
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => {
                    JournalError::NotFound(format!("unknown manifest_id: {manifest_id:?}"))
                }
                other => JournalError::Sql(other),
            })?;
        if status != "PENDING" {
            return Err(JournalError::NotPending(format!(
                "manifest {manifest_id} is {status}, not PENDING"
            )));
        }
        let inserted = tx.execute(
            "INSERT OR IGNORE INTO manifest_locks(manifest_id, claimed_at) VALUES (?1, ?2)",
            params![manifest_id, now_utc_iso()],
        )?;
        if inserted == 0 {
            return Err(JournalError::NotPending(format!(
                "manifest {manifest_id} is already being applied"
            )));
        }
        tx.commit()?;
        drop(conn);
        Ok(Self {
            mgr,
            manifest_id: manifest_id.to_string(),
            released: false,
        })
    }

    fn mark_released(&mut self) {
        self.released = true;
    }
}

impl Drop for ManifestClaimGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            if let Ok(conn) = self.mgr.open_connection() {
                let _ = conn.execute(
                    "DELETE FROM manifest_locks WHERE manifest_id = ?1",
                    params![self.manifest_id],
                );
            }
        }
    }
}

pub struct UndoJournalManager {
    root: PathBuf,
    db_path: PathBuf,
}

impl UndoJournalManager {
    pub fn new(root: impl AsRef<Path>, db_path: impl AsRef<Path>) -> Result<Self, JournalError> {
        let canon_root = canonicalize_root(root)?;
        let db = db_path.as_ref().to_path_buf();
        if let Some(parent) = db.parent() {
            fs::create_dir_all(parent)?;
        }
        let mgr = Self {
            root: canon_root,
            db_path: db,
        };
        let conn = mgr.open_connection()?;
        conn.execute_batch(EMBEDDED_SCHEMA_SQL)?;
        drop(conn);
        Ok(mgr)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn open_connection(&self) -> Result<Connection, JournalError> {
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(Duration::from_secs(15))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON; PRAGMA temp_store = MEMORY;",
        )?;
        Ok(conn)
    }

    pub fn build_operation_from_disk(
        &self,
        op: OperationKind,
        old_rel_path: &str,
        new_rel_path: &str,
        tag_value: Option<String>,
        reason: impl Into<String>,
        confidence: f32,
    ) -> Result<PlannedOperationV2, JournalError> {
        let allow_q = op == OperationKind::Quarantine;
        let (norm_old, src_abs) =
            safe_resolve_under_root(&self.root, old_rel_path, ResolveOptions::default())?;
        let (norm_new, _) = safe_resolve_under_root(
            &self.root,
            new_rel_path,
            ResolveOptions {
                allow_dot: false,
                allow_internal: false,
                allow_quarantine: allow_q,
            },
        )?;
        if op == OperationKind::Tag {
            if norm_old != norm_new {
                return Err(JournalError::InvalidOperation(
                    "TAG operation must keep old_rel_path equal to new_rel_path".to_string(),
                ));
            }
            let Some(ref tag) = tag_value else {
                return Err(JournalError::InvalidOperation(
                    "TAG operation requires tag_value".to_string(),
                ));
            };
            if !is_valid_tag(tag) {
                return Err(JournalError::InvalidOperation(format!(
                    "invalid tag value: {tag:?}"
                )));
            }
            if self.list_tags(&norm_old)?.iter().any(|existing| existing == tag) {
                return Err(JournalError::NoopOperation(format!(
                    "file already has tag {tag:?}: {norm_old}"
                )));
            }
        } else if norm_old == norm_new {
            return Err(JournalError::NoopOperation(format!(
                "source and destination are identical: {norm_old}"
            )));
        }
        if op == OperationKind::Rename {
            if parent_rel(&norm_old) != parent_rel(&norm_new) {
                return Err(JournalError::InvalidOperation(
                    "RENAME must keep file in the same parent folder".to_string(),
                ));
            }
            if extension_lower(&norm_old) != extension_lower(&norm_new) {
                return Err(JournalError::InvalidOperation(
                    "RENAME must preserve original file extension".to_string(),
                ));
            }
        }

        let meta = fs::symlink_metadata(&src_abs)?;
        if !meta.is_file() || is_reparse_or_symlink(&src_abs) {
            return Err(JournalError::ToctouConflict(format!(
                "source is missing or unsafe: {norm_old}"
            )));
        }
        let hashes = compute_journal_fingerprint(&src_abs)?;
        let mtime_ns = file_mtime_ns(&src_abs)?;
        Ok(PlannedOperationV2 {
            op,
            old_rel_path: norm_old,
            new_rel_path: norm_new,
            tag_value,
            sha256_before: hashes.sha256,
            blake3_before: hashes.blake3,
            size_bytes: hashes.size_bytes,
            mtime_ns,
            reason: reason.into(),
            confidence,
        })
    }

    pub fn save_manifest(
        &self,
        kind: ManifestKind,
        operations: Vec<PlannedOperationV2>,
    ) -> Result<DryRunManifestV2, JournalError> {
        if operations.is_empty() {
            return Err(JournalError::InvalidOperation(
                "manifest must include at least one operation".to_string(),
            ));
        }
        let manifest_id = generate_id("man");
        let manifest_sha256 = compute_manifest_hash(kind, &operations)?;
        let created_at = now_utc_iso();
        let manifest = DryRunManifestV2 {
            schema_version: "2.0.0".to_string(),
            manifest_id,
            manifest_sha256,
            kind,
            status: ManifestStatus::Pending,
            created_at,
            operations,
        };
        manifest.validate()?;
        let ops_val = canonicalize_value(serde_json::to_value(&manifest.operations)?);
        let ops_json = serde_json::to_string(&ops_val)?;

        let conn = self.open_connection()?;
        conn.execute(
            "INSERT INTO manifests(
                manifest_id, manifest_sha256, kind, root_canonical, status, operations_json, op_count, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                manifest.manifest_id,
                manifest.manifest_sha256,
                kind_to_db(manifest.kind),
                self.root.to_string_lossy().as_ref(),
                status_to_db(manifest.status),
                ops_json,
                manifest.operations.len() as i64,
                manifest.created_at,
            ],
        )?;
        drop(conn);
        Ok(manifest)
    }

    pub fn get_manifest(&self, manifest_id: &str) -> Result<DryRunManifestV2, JournalError> {
        let conn = self.open_connection()?;
        let row_res = conn.query_row(
            "SELECT manifest_id, manifest_sha256, kind, status, operations_json, created_at
             FROM manifests WHERE manifest_id = ?1",
            params![manifest_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, String>(5)?,
                ))
            },
        );
        drop(conn);

        let (mid, mhash, kind_s, status_s, ops_json, created_at) = match row_res {
            Ok(v) => v,
            Err(rusqlite::Error::QueryReturnedNoRows) => {
                return Err(JournalError::NotFound(format!(
                    "unknown manifest_id: {manifest_id:?}"
                )));
            }
            Err(e) => return Err(JournalError::Sql(e)),
        };

        let operations: Vec<PlannedOperationV2> = serde_json::from_str(&ops_json)?;
        let manifest = DryRunManifestV2 {
            schema_version: "2.0.0".to_string(),
            manifest_id: mid,
            manifest_sha256: mhash,
            kind: kind_from_db(&kind_s)?,
            status: status_from_db(&status_s)?,
            created_at,
            operations,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn apply_manifest(
        &self,
        manifest_id: &str,
        expected_sha256: &str,
    ) -> Result<ExecutionReceipt, JournalError> {
        let t0 = Instant::now();
        let manifest = self.get_manifest(manifest_id)?;
        if manifest.status != ManifestStatus::Pending {
            return Err(JournalError::NotPending(format!(
                "manifest {manifest_id} is {}, not PENDING",
                status_to_db(manifest.status)
            )));
        }

        let provided = expected_sha256.trim().to_ascii_lowercase();
        let recomputed = compute_manifest_hash(manifest.kind, &manifest.operations)?;
        if provided.is_empty()
            || !constant_time_hex_eq(&manifest.manifest_sha256, &recomputed)
            || !constant_time_hex_eq(&manifest.manifest_sha256, &provided)
        {
            return Err(JournalError::HashMismatch(
                "confirmation SHA-256 does not match the dry-run manifest hash".to_string(),
            ));
        }

        let mut claim = ManifestClaimGuard::acquire(self, manifest_id)?;

        let mut resolved: Vec<ResolvedPreflightOp> = Vec::with_capacity(manifest.operations.len());
        let mut seen_sources: HashSet<String> = HashSet::new();
        let mut seen_dests: HashSet<String> = HashSet::new();

        for op in &manifest.operations {
            let allow_q = op.op == OperationKind::Quarantine;
            let (norm_old, src_abs) = safe_resolve_under_root(
                &self.root,
                &op.old_rel_path,
                ResolveOptions::default(),
            )?;
            let (norm_new, dst_abs) = safe_resolve_under_root(
                &self.root,
                &op.new_rel_path,
                ResolveOptions {
                    allow_dot: false,
                    allow_internal: false,
                    allow_quarantine: allow_q,
                },
            )?;

            if op.op == OperationKind::Tag {
                if norm_old != norm_new {
                    return Err(JournalError::InvalidOperation(
                        "TAG operation requires old_rel_path == new_rel_path".to_string(),
                    ));
                }
                let Some(ref tag) = op.tag_value else {
                    return Err(JournalError::InvalidOperation(
                        "TAG operation missing tag_value".to_string(),
                    ));
                };
                if !is_valid_tag(tag) {
                    return Err(JournalError::InvalidOperation(format!(
                        "invalid tag value: {tag:?}"
                    )));
                }
            } else {
                if norm_old == norm_new {
                    return Err(JournalError::NoopOperation(format!(
                        "source and destination are identical: {norm_old}"
                    )));
                }
                if op.op == OperationKind::Rename
                    && (parent_rel(&norm_old) != parent_rel(&norm_new)
                        || extension_lower(&norm_old) != extension_lower(&norm_new))
                {
                    return Err(JournalError::InvalidOperation(
                        "RENAME must preserve folder and extension".to_string(),
                    ));
                }
                let old_k = rel_key(&norm_old);
                let new_k = rel_key(&norm_new);
                let is_case_only_rename = op.op == OperationKind::Rename && old_k == new_k;
                if !seen_sources.insert(old_k) || !seen_dests.insert(new_k) {
                    return Err(JournalError::DestinationExists(format!(
                        "duplicate source or destination in manifest: {norm_new}"
                    )));
                }
                if !is_case_only_rename && fs::symlink_metadata(&dst_abs).is_ok() {
                    return Err(JournalError::DestinationExists(format!(
                        "destination already exists (refusing overwrite): {norm_new}"
                    )));
                }
            }

            let src_meta = match fs::symlink_metadata(&src_abs) {
                Ok(m) => m,
                Err(_) => {
                    return Err(JournalError::ToctouConflict(format!(
                        "source missing before apply: {norm_old}"
                    )));
                }
            };
            if !src_meta.is_file() || is_reparse_or_symlink(&src_abs) {
                return Err(JournalError::ToctouConflict(format!(
                    "source unsafe before apply: {norm_old}"
                )));
            }
            let live = compute_journal_fingerprint(&src_abs)?;
            let mtime_changed = op.size_bytes > FAST_FINGERPRINT_THRESHOLD_BYTES
                && op.mtime_ns > 0
                && file_mtime_ns(&src_abs)? != op.mtime_ns;
            if live.size_bytes != op.size_bytes
                || mtime_changed
                || !constant_time_hex_eq(&live.sha256, &op.sha256_before)
            {
                return Err(JournalError::ToctouConflict(format!(
                    "file changed since dry-run plan (TOCTOU abort): {norm_old}"
                )));
            }

            resolved.push(ResolvedPreflightOp {
                op: op.clone(),
                src_abs,
                dst_abs,
            });
        }

        let tx_id = generate_id("tx");
        let now_iso = now_utc_iso();
        let mut completed: Vec<(usize, PlannedOperationV2, PathBuf, PathBuf, String)> =
            Vec::with_capacity(resolved.len());
        let mut created_dirs: Vec<String> = Vec::new();
        let mut created_dir_keys: HashSet<String> = HashSet::new();

        let exec_result: Result<(), JournalError> = (|| {
            for (idx, item) in resolved.into_iter().enumerate() {
                let seq_no = idx + 1;
                if item.op.op == OperationKind::Tag {
                    completed.push((
                        seq_no,
                        item.op.clone(),
                        item.src_abs,
                        item.dst_abs,
                        item.op.sha256_before.clone(),
                    ));
                    continue;
                }
                create_dirs_tracking_new(
                    &self.root,
                    &item.op.new_rel_path,
                    &mut created_dirs,
                    &mut created_dir_keys,
                )?;
                let is_case_only_rename = item.op.op == OperationKind::Rename
                    && rel_key(&item.op.old_rel_path) == rel_key(&item.op.new_rel_path);
                if is_case_only_rename {
                    let hop_name = format!(
                        ".sbup_casehop_{}_{}",
                        generate_id("ren"),
                        item.dst_abs
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("file")
                    );
                    let hop_abs = item
                        .dst_abs
                        .parent()
                        .unwrap_or(&self.root)
                        .join(hop_name);
                    fs::rename(&item.src_abs, &hop_abs)?;
                    if let Err(e) = fs::rename(&hop_abs, &item.dst_abs) {
                        let _ = fs::rename(&hop_abs, &item.src_abs);
                        return Err(e.into());
                    }
                } else {
                    fs::rename(&item.src_abs, &item.dst_abs)?;
                }
                let post = compute_journal_fingerprint(&item.dst_abs)?;
                if post.size_bytes != item.op.size_bytes
                    || !constant_time_hex_eq(&post.sha256, &item.op.sha256_before)
                {
                    return Err(JournalError::ToctouConflict(format!(
                        "post-move checksum mismatch for {}",
                        item.op.new_rel_path
                    )));
                }
                completed.push((seq_no, item.op, item.src_abs, item.dst_abs, post.sha256));
            }
            Ok(())
        })();

        if let Err(err) = exec_result {
            for (_, op, src_abs, dst_abs, _) in completed.into_iter().rev() {
                if op.op != OperationKind::Tag
                    && fs::symlink_metadata(&dst_abs).is_ok()
                    && fs::symlink_metadata(&src_abs).is_err()
                {
                    if let Some(parent) = src_abs.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let _ = fs::rename(&dst_abs, &src_abs);
                }
            }
            remove_created_dirs_if_empty(&self.root, &created_dirs);
            if let Ok(mut conn) = self.open_connection() {
                if let Ok(tx) = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                {
                    let _ = tx.execute(
                        "UPDATE manifests SET status = 'FAILED'
                         WHERE manifest_id = ?1 AND status = 'PENDING'",
                        params![manifest_id],
                    );
                    let _ = tx.execute(
                        "DELETE FROM manifest_locks WHERE manifest_id = ?1",
                        params![manifest_id],
                    );
                    let _ = tx.commit();
                    claim.mark_released();
                }
            }
            return Err(err);
        }

        let mut conn = self.open_connection()?;
        let tx = conn.transaction()?;
        for (seq_no, op, _, _, sha_after) in &completed {
            tx.execute(
                "INSERT INTO undo_journal(
                    tx_id, manifest_id, seq_no, op, old_rel_path, new_rel_path, tag_value,
                    sha256_before, sha256_after, size_bytes, status, timestamp
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 'COMMITTED', ?11)",
                params![
                    tx_id,
                    manifest_id,
                    *seq_no as i64,
                    op_to_db(op.op),
                    op.old_rel_path,
                    op.new_rel_path,
                    op.tag_value,
                    op.sha256_before,
                    sha_after,
                    op.size_bytes as i64,
                    now_iso,
                ],
            )?;
            if op.op == OperationKind::Tag {
                if let Some(ref tag) = op.tag_value {
                    tx.execute(
                        "INSERT OR IGNORE INTO file_tags(rel_path, tag, tx_id, created_at)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![op.old_rel_path, tag, tx_id, now_iso],
                    )?;
                }
            }
        }
        for dir_rel in &created_dirs {
            tx.execute(
                "INSERT OR IGNORE INTO tx_created_dirs(tx_id, dir_rel_path) VALUES (?1, ?2)",
                params![tx_id, dir_rel],
            )?;
        }
        tx.execute(
            "UPDATE manifests SET status = 'APPLIED', applied_at = ?1, tx_id = ?2
             WHERE manifest_id = ?3",
            params![now_iso, tx_id, manifest_id],
        )?;
        tx.execute(
            "DELETE FROM manifest_locks WHERE manifest_id = ?1",
            params![manifest_id],
        )?;
        tx.commit()?;
        claim.mark_released();
        drop(conn);

        let operations = completed
            .into_iter()
            .map(|(seq_no, op, _, _, sha256)| ExecutedOpReceipt {
                seq_no,
                op: op.op,
                old_rel_path: op.old_rel_path,
                new_rel_path: op.new_rel_path,
                tag_value: op.tag_value,
                sha256,
            })
            .collect::<Vec<_>>();

        Ok(ExecutionReceipt {
            tx_id,
            manifest_id: manifest.manifest_id,
            manifest_sha256: manifest.manifest_sha256,
            applied_count: operations.len(),
            operations,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn undo_transaction(&self, tx_id: &str) -> Result<UndoReceipt, JournalError> {
        let t0 = Instant::now();
        let conn = self.open_connection()?;
        let mut stmt = conn.prepare(
            "SELECT id, op, old_rel_path, new_rel_path, tag_value, sha256_after, size_bytes, status
             FROM undo_journal WHERE tx_id = ?1 ORDER BY seq_no DESC",
        )?;
        let rows: Vec<(i64, String, String, String, Option<String>, String, i64, String)> = stmt
            .query_map(params![tx_id], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        let mut dir_stmt = conn.prepare(
            "SELECT dir_rel_path FROM tx_created_dirs WHERE tx_id = ?1",
        )?;
        let created_dirs: Vec<String> = dir_stmt
            .query_map(params![tx_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(dir_stmt);
        drop(conn);

        if rows.is_empty() {
            return Err(JournalError::NotFound(format!(
                "unknown transaction id: {tx_id:?}"
            )));
        }
        let committed: Vec<_> = rows
            .into_iter()
            .filter(|r| r.7 == "COMMITTED")
            .collect();
        if committed.is_empty() {
            return Err(JournalError::NotPending(format!(
                "transaction {tx_id} has already been rolled back"
            )));
        }

        struct UndoPlanRow {
            row_id: i64,
            op: OperationKind,
            old_rel: String,
            new_rel: String,
            tag_value: Option<String>,
            cur_abs: PathBuf,
            old_abs: PathBuf,
        }

        let mut plan = Vec::with_capacity(committed.len());
        for (row_id, op_s, old_rel, new_rel, tag_value, sha_after, expected_size, _) in committed {
            let op = op_from_db(&op_s)?;
            let allow_q = op == OperationKind::Quarantine;
            let (_, cur_abs) = safe_resolve_under_root(
                &self.root,
                &new_rel,
                ResolveOptions {
                    allow_dot: false,
                    allow_internal: false,
                    allow_quarantine: allow_q,
                },
            )?;
            let (_, old_abs) =
                safe_resolve_under_root(&self.root, &old_rel, ResolveOptions::default())?;

            if op != OperationKind::Tag {
                let meta = match fs::symlink_metadata(&cur_abs) {
                    Ok(m) => m,
                    Err(_) => {
                        return Err(JournalError::ToctouConflict(format!(
                            "cannot undo: moved file missing at {new_rel}"
                        )));
                    }
                };
                if !meta.is_file() || is_reparse_or_symlink(&cur_abs) {
                    return Err(JournalError::ToctouConflict(format!(
                        "cannot undo: moved file unsafe at {new_rel}"
                    )));
                }
                let is_case_only_undo =
                    op == OperationKind::Rename && rel_key(&old_rel) == rel_key(&new_rel);
                if !is_case_only_undo && fs::symlink_metadata(&old_abs).is_ok() {
                    return Err(JournalError::DestinationExists(format!(
                        "cannot undo: original location occupied at {old_rel}"
                    )));
                }
                let live = compute_journal_fingerprint(&cur_abs)?;
                if live.size_bytes != (expected_size as u64)
                    || !constant_time_hex_eq(&live.sha256, &sha_after)
                {
                    return Err(JournalError::ToctouConflict(format!(
                        "cannot undo: file edited after move at {new_rel}"
                    )));
                }
            }

            plan.push(UndoPlanRow {
                row_id,
                op,
                old_rel,
                new_rel,
                tag_value,
                cur_abs,
                old_abs,
            });
        }

        let now_iso = now_utc_iso();
        let mut restored = Vec::with_capacity(plan.len());
        for row in plan {
            if row.op != OperationKind::Tag {
                if let Some(parent) = row.old_abs.parent() {
                    fs::create_dir_all(parent)?;
                }
                let is_case_only_undo = row.op == OperationKind::Rename
                    && rel_key(&row.old_rel) == rel_key(&row.new_rel);
                if is_case_only_undo {
                    let hop_name = format!(
                        ".sbup_casehop_{}_{}",
                        generate_id("undo"),
                        row.old_abs
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("file")
                    );
                    let hop_abs = row.old_abs.parent().unwrap_or(&self.root).join(hop_name);
                    fs::rename(&row.cur_abs, &hop_abs)?;
                    if let Err(e) = fs::rename(&hop_abs, &row.old_abs) {
                        let _ = fs::rename(&hop_abs, &row.cur_abs);
                        return Err(e.into());
                    }
                } else {
                    fs::rename(&row.cur_abs, &row.old_abs)?;
                }
                if row.op == OperationKind::Quarantine && created_dirs.is_empty() {
                    if let Some(parent) = row.cur_abs.parent() {
                        let q_root = self.root.join(INTERNAL_QUARANTINE_DIR);
                        if q_root.is_dir() {
                            prune_empty_ancestors(parent, &q_root);
                        }
                    }
                }
            }
            restored.push(UndoneOpReceipt {
                row_id: row.row_id,
                op: row.op,
                restored_to: row.old_rel,
                reverted_from: row.new_rel,
                tag_value: row.tag_value,
            });
        }
        remove_created_dirs_if_empty(&self.root, &created_dirs);

        let mut conn = self.open_connection()?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM file_tags WHERE tx_id = ?1", params![tx_id])?;
        tx.execute(
            "UPDATE undo_journal SET status = 'ROLLED_BACK', rolled_back_at = ?1
             WHERE tx_id = ?2 AND status = 'COMMITTED'",
            params![now_iso, tx_id],
        )?;
        tx.commit()?;
        drop(conn);

        Ok(UndoReceipt {
            tx_id: tx_id.to_string(),
            restored_count: restored.len(),
            operations: restored,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn manifest_kind_for_tx(&self, tx_id: &str) -> Result<Option<ManifestKind>, JournalError> {
        let conn = self.open_connection()?;
        let row_res = conn.query_row(
            "SELECT kind FROM manifests WHERE tx_id = ?1 LIMIT 1",
            params![tx_id],
            |r| r.get::<_, String>(0),
        );
        match row_res {
            Ok(kind_s) => Ok(Some(kind_from_db(&kind_s)?)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(JournalError::Sql(e)),
        }
    }

    pub fn list_tags(&self, rel_path: &str) -> Result<Vec<String>, JournalError> {
        let conn = self.open_connection()?;
        let mut stmt = conn.prepare(
            "SELECT tag FROM file_tags WHERE rel_path = ?1 ORDER BY tag ASC",
        )?;
        let tags = stmt
            .query_map(params![rel_path], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(tags)
    }

    pub fn list_journal(&self, limit: usize) -> Result<Vec<JournalEntryView>, JournalError> {
        let conn = self.open_connection()?;
        let mut stmt = conn.prepare(
            "SELECT id, tx_id, manifest_id, seq_no, op, old_rel_path, new_rel_path, tag_value,
                    sha256_before, sha256_after, status, timestamp, rolled_back_at
             FROM undo_journal ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit.max(1) as i64], |r| {
                Ok(JournalEntryView {
                    id: r.get(0)?,
                    tx_id: r.get(1)?,
                    manifest_id: r.get(2)?,
                    seq_no: r.get(3)?,
                    op: r.get(4)?,
                    old_rel_path: r.get(5)?,
                    new_rel_path: r.get(6)?,
                    tag_value: r.get(7)?,
                    sha256_before: r.get(8)?,
                    sha256_after: r.get(9)?,
                    status: r.get(10)?,
                    timestamp: r.get(11)?,
                    rolled_back_at: r.get(12)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_manifests(&self, limit: usize) -> Result<Vec<ManifestSummaryView>, JournalError> {
        let conn = self.open_connection()?;
        let mut stmt = conn.prepare(
            "SELECT manifest_id, manifest_sha256, kind, status, op_count, created_at, applied_at, tx_id
             FROM manifests ORDER BY created_at DESC, rowid DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit.max(1) as i64], |r| {
                Ok(ManifestSummaryView {
                    manifest_id: r.get(0)?,
                    manifest_sha256: r.get(1)?,
                    kind: r.get(2)?,
                    status: r.get(3)?,
                    op_count: r.get::<_, i64>(4)? as usize,
                    created_at: r.get(5)?,
                    applied_at: r.get(6)?,
                    tx_id: r.get(7)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sbup_ntfs::compute_file_hashes;

    #[test]
    fn manifest_hash_toctou_replay_collision_and_undo_parity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        fs::create_dir_all(root.join("Inbox_Messy")).expect("inbox");
        fs::create_dir_all(root.join("Finance")).expect("finance");
        let src = root.join("Inbox_Messy/invoice_acme_2025.txt");
        let orig = b"INVOICE Acme 5519\nAmount Due: $2,322.00\n";
        fs::write(&src, orig).expect("write");

        let db = root.join(".sbup/sbup_state.db");
        let mgr = UndoJournalManager::new(root, &db).expect("mgr");
        let op = mgr
            .build_operation_from_disk(
                OperationKind::Move,
                "Inbox_Messy/invoice_acme_2025.txt",
                "Finance/invoice_acme_2025.txt",
                None,
                "move_invoice",
                0.95,
            )
            .expect("build op");
        let manifest = mgr
            .save_manifest(ManifestKind::CommandMove, vec![op])
            .expect("save");

        let forged = mgr
            .apply_manifest(&manifest.manifest_id, &"0".repeat(64))
            .expect_err("forged");
        assert_eq!(forged.code(), "hash_mismatch");

        let empty = mgr
            .apply_manifest(&manifest.manifest_id, "")
            .expect_err("empty");
        assert_eq!(empty.code(), "hash_mismatch");

        fs::write(&src, b"TAMPERED MID-FLIGHT").expect("tamper");
        let toctou = mgr
            .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
            .expect_err("toctou");
        assert_eq!(toctou.code(), "toctou_conflict");
        assert!(src.exists());
        assert!(!root.join("Finance/invoice_acme_2025.txt").exists());

        fs::write(&src, orig).expect("restore");
        let dst = root.join("Finance/invoice_acme_2025.txt");
        fs::write(&dst, b"COLLISION").expect("collision");
        let coll = mgr
            .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
            .expect_err("collision");
        assert_eq!(coll.code(), "destination_exists");
        fs::remove_file(&dst).expect("clean collision");

        let receipt = mgr
            .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
            .expect("apply");
        assert_eq!(receipt.applied_count, 1);
        assert!(dst.exists());
        assert!(!src.exists());

        let replay = mgr
            .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
            .expect_err("replay");
        assert_eq!(replay.code(), "manifest_not_pending");

        let undo = mgr.undo_transaction(&receipt.tx_id).expect("undo");
        assert_eq!(undo.restored_count, 1);
        assert!(src.exists());
        assert!(!dst.exists());
        assert_eq!(
            compute_file_hashes(&src).expect("hash").sha256,
            manifest.operations[0].sha256_before
        );
    }

    #[test]
    fn rename_and_tag_operations_roundtrip_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        fs::create_dir_all(root.join("Notes")).expect("notes");
        let file_path = root.join("Notes/draft.txt");
        fs::write(&file_path, b"Draft notes content").expect("write");

        let mgr = UndoJournalManager::new(root, root.join(".sbup/sbup_state.db")).expect("mgr");
        let bad_ext = mgr
            .build_operation_from_disk(
                OperationKind::Rename,
                "Notes/draft.txt",
                "Notes/draft.exe",
                None,
                "bad_rename",
                0.9,
            )
            .expect_err("extension change blocked");
        assert_eq!(bad_ext.code(), "invalid_operation");

        let tag_op = mgr
            .build_operation_from_disk(
                OperationKind::Tag,
                "Notes/draft.txt",
                "Notes/draft.txt",
                Some("urgent_2025".to_string()),
                "tag_file",
                1.0,
            )
            .expect("tag op");
        let m_tag = mgr
            .save_manifest(ManifestKind::CommandTag, vec![tag_op])
            .expect("save tag");
        let r_tag = mgr
            .apply_manifest(&m_tag.manifest_id, &m_tag.manifest_sha256)
            .expect("apply tag");
        assert_eq!(
            mgr.list_tags("Notes/draft.txt").expect("tags"),
            vec!["urgent_2025".to_string()]
        );
        let dup_tag = mgr
            .build_operation_from_disk(
                OperationKind::Tag,
                "Notes/draft.txt",
                "Notes/draft.txt",
                Some("urgent_2025".to_string()),
                "dup_tag",
                1.0,
            )
            .expect_err("duplicate tag must be noop");
        assert_eq!(dup_tag.code(), "noop_operation");

        mgr.undo_transaction(&r_tag.tx_id).expect("undo tag");
        assert!(mgr.list_tags("Notes/draft.txt").expect("tags").is_empty());

        let ren_op = mgr
            .build_operation_from_disk(
                OperationKind::Rename,
                "Notes/draft.txt",
                "Notes/final_notes.txt",
                None,
                "rename_file",
                1.0,
            )
            .expect("rename op");
        let m_ren = mgr
            .save_manifest(ManifestKind::CommandRename, vec![ren_op])
            .expect("save ren");
        let r_ren = mgr
            .apply_manifest(&m_ren.manifest_id, &m_ren.manifest_sha256)
            .expect("apply ren");
        assert!(root.join("Notes/final_notes.txt").is_file());
        assert!(!root.join("Notes/draft.txt").exists());
        mgr.undo_transaction(&r_ren.tx_id).expect("undo ren");
        assert!(root.join("Notes/draft.txt").is_file());

        let case_op = mgr
            .build_operation_from_disk(
                OperationKind::Rename,
                "Notes/draft.txt",
                "Notes/Draft.txt",
                None,
                "case_rename",
                1.0,
            )
            .expect("case op");
        let m_case = mgr
            .save_manifest(ManifestKind::CommandRename, vec![case_op])
            .expect("save case");
        let r_case = mgr
            .apply_manifest(&m_case.manifest_id, &m_case.manifest_sha256)
            .expect("apply case");
        mgr.undo_transaction(&r_case.tx_id).expect("undo case");
        assert!(root.join("Notes/draft.txt").is_file());
    }
}
