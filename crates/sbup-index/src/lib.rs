pub mod dedup;
pub mod embedder;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use sbup_api::{
    FolderChildDirView, OcrPageResult, OcrWordBox, ScannedFileItemView, SearchHitView, SearchQuery,
};
use sbup_contracts::{
    ALLOWED_DOCUMENT_EXTENSIONS, DedupRules, EMBEDDED_DEDUP_RULES_JSON, EMBEDDED_RRF_CONFIG_JSON,
    EMBEDDED_SCHEMA_SQL, RrfConfig,
};
use sbup_extract::{
    DocumentChunk, ExtractError, ExtractedDocument, MediaHeaderMeta, MediaHeaderReader,
    WinRtOcrProvider, build_extracted_document_from_text, chunk_document, classify_media_kind,
    extract_document, is_bogus_media_date, is_extractable_extension, is_ocr_candidate_extension,
    is_ocr_image_extension, merge_ocr_pages, needs_ocr_fallback, normalize_ext, summarize_text,
};
use sbup_ntfs::{
    ExclusionPolicy, FolderRollup, INTERNAL_STATE_DIR, MftUsnScanner, NtfsGuardError,
    ResolveOptions, canonicalize_root, compute_drive_map, compute_file_hashes,
    detect_protected_bundles, find_enclosing_bundle,
    safe_resolve_under_root, safe_walk_files,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use dedup::{DedupItem, DedupReport, DuplicateCluster, DuplicatePair};
pub use embedder::{CompactVectorEmbedder, int8_to_bytes, is_zero_vector};

static VEC_INIT: Once = Once::new();

pub fn register_sqlite_vec() {
    VEC_INIT.call_once(|| unsafe {
        type AutoExtFn = unsafe extern "C" fn(
            *mut rusqlite::ffi::sqlite3,
            *mut *mut std::os::raw::c_char,
            *const rusqlite::ffi::sqlite3_api_routines,
        ) -> std::os::raw::c_int;
        let init_fn: AutoExtFn = std::mem::transmute(sqlite_vec::sqlite3_vec_init as *const ());
        rusqlite::ffi::sqlite3_auto_extension(Some(init_fn));
    });
}

const FTS_STOPWORDS: &[&str] = &[
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "been", "by", "can", "did", "do",
    "does", "during", "for", "from", "had", "has", "have", "how", "in", "into", "is", "it", "its",
    "much", "of", "on", "or", "our", "that", "the", "their", "there", "these", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "with", "would",
];

const CMD_EXTRA_STOPWORDS: &[&str] = &[
    "move", "put", "file", "files", "relocate", "transfer", "place", "shift", "send", "folder",
    "folders", "directory", "archive", "find", "search", "look", "locate", "check", "duplicates",
    "duplicate", "dupes", "please", "pls", "hey", "could", "you", "my", "all", "over", "under",
    "inside", "rename", "tag", "open", "summarize", "undo", "sort", "organize", "photos",
    "pictures", "images", "events", "docs", "documents", "pangitaa", "asa", "ibalhin", "ibutang",
    "usba", "ngalan", "ablihi", "hulagway", "litrato", "hanapin", "ilipat", "palitan", "pangalan",
    "buksan", "ibuod", "ayusin", "ibalik", "ang", "mga", "sa", "ug", "nga", "gikan", "padulong",
    "yung", "mula", "papunta", "ito", "iyan", "ni", "ng", "ko", "mo", "nako", "tanang", "lahat",
];

#[derive(Debug, Error)]
pub enum IndexError {
    #[error(transparent)]
    Ntfs(#[from] NtfsGuardError),
    #[error("sqlite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexLocation {
    InsideRoot,
    CustomDb(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefreshOptions {
    pub use_turbo_ntfs: bool,
    pub ocr_enabled: bool,
    pub include_excluded: bool,
    pub tier1_only: bool,
    pub max_worker_threads: usize,
    pub max_ocr_pages: usize,
}

impl Default for RefreshOptions {
    fn default() -> Self {
        Self {
            use_turbo_ntfs: false,
            ocr_enabled: true,
            include_excluded: false,
            tier1_only: false,
            max_worker_threads: 4,
            max_ocr_pages: 5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanMetrics {
    pub scan_mode: String,
    pub total_files: usize,
    pub indexed_new_or_changed: usize,
    pub unchanged_skipped: usize,
    pub removed_files: usize,
    pub excluded_files: usize,
    pub ocr_pages_run: usize,
    pub ocr_cache_hits: usize,
    pub skipped_lock_files: usize,
    pub skipped_reparse_points: usize,
    pub skipped_unsafe_names: usize,
    pub elapsed_ms: f64,
    pub db_size_kb: f64,
    pub fallback_note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriveMapSummary {
    pub scan_mode: String,
    pub total_files: usize,
    pub total_bytes: u64,
    pub excluded_files: usize,
    pub excluded_bytes: u64,
    pub doc_files: usize,
    pub folders: Vec<FolderRollup>,
    pub elapsed_ms: f64,
    pub fallback_note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryResult {
    pub rel_path: String,
    pub sentences: Vec<String>,
    pub cached: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrInspectResult {
    pub rel_path: String,
    pub blake3_hash: String,
    pub text: String,
    pub boxes: Vec<OcrWordBox>,
    pub lang: String,
    pub page_count: usize,
    pub cached: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub rel_path: String,
    pub title: String,
    pub heading_path: String,
    pub snippet: String,
    pub score: f64,
    pub fts_rank: Option<usize>,
    pub vec_rank: Option<usize>,
}

impl From<SearchHit> for SearchHitView {
    fn from(hit: SearchHit) -> Self {
        Self {
            rel_path: hit.rel_path,
            title: hit.title,
            heading_path: hit.heading_path,
            snippet: hit.snippet,
            score: hit.score as f32,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub query: String,
    pub hits: Vec<SearchHit>,
    pub fast_path_used: bool,
    pub embedder_mode: String,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateSlots {
    pub file_slots: Vec<(String, String)>,
    pub folder_slots: Vec<(String, String)>,
    pub basename_to_paths: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub ambiguous_slots: Vec<String>,
    pub all_file_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexedDocumentText {
    pub rel_path: String,
    pub content_hash: String,
    pub text: String,
    pub ocr_boxes: Vec<OcrWordBox>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryEntry {
    pub rel_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub content_hash: String,
}

fn fts_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\p{L}\p{N}]+").expect("fts_token_re"))
}

fn contains_word_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = haystack[..idx]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let after_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if before_ok && after_ok {
            return true;
        }
        let step = haystack[idx..]
            .chars()
            .next()
            .map(char::len_utf8)
            .unwrap_or(1);
        start = idx + step;
    }
    false
}

fn is_batch_or_search_command(cmd_lower: &str) -> bool {
    let trimmed = cmd_lower.trim_start();
    let search_prefixes = [
        "find ",
        "search ",
        "locate ",
        "look for ",
        "show ",
        "list ",
        "pangitaa ",
        "asa ",
        "hanapin ",
        "nasaan ",
    ];
    if search_prefixes.iter().any(|p| trimmed.starts_with(p)) {
        return true;
    }
    let batch_words = ["them", "all", "every", "mga", "lahat", "tanang"];
    trimmed
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| batch_words.contains(&w))
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn iso_date_to_epoch_ns(iso: &str, end_of_day: bool) -> Option<i64> {
    let parts: Vec<&str> = iso.trim().split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let y: i64 = parts[0].parse().ok()?;
    let m: i64 = parts[1].parse().ok()?;
    let d: i64 = parts[2].parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    let secs = if end_of_day {
        days * 86_400 + 86_399
    } else {
        days * 86_400
    };
    let nanos = if end_of_day { 999_999_999i128 } else { 0 };
    let total = (secs as i128) * 1_000_000_000 + nanos;
    Some(total.clamp(0, i64::MAX as i128) as i64)
}

fn now_utc_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    let rem = secs.rem_euclid(86_400);
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

pub fn extract_query_tokens(raw_query: &str) -> Vec<String> {
    let raw_tokens: Vec<String> = fts_token_re()
        .find_iter(raw_query)
        .map(|m| m.as_str().to_string())
        .collect();
    if raw_tokens.is_empty() {
        return Vec::new();
    }
    let filtered: Vec<String> = raw_tokens
        .iter()
        .filter(|tok| {
            let low = tok.to_ascii_lowercase();
            !FTS_STOPWORDS.contains(&low.as_str())
                && (tok.len() >= 2 || tok.chars().all(|c| c.is_ascii_digit()))
        })
        .cloned()
        .collect();
    let chosen = if filtered.is_empty() {
        raw_tokens
    } else {
        filtered
    };
    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for tok in chosen {
        let key = tok.to_ascii_lowercase();
        if seen.insert(key) {
            unique.push(tok);
        }
    }
    unique
}

pub fn build_fts5_query(raw_query: &str) -> String {
    let tokens = extract_query_tokens(raw_query);
    if tokens.is_empty() {
        return String::new();
    }
    tokens
        .into_iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn build_centered_snippet(raw_text: &str, query_tokens: &[String], max_len: usize) -> String {
    let full = raw_text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = full.chars().collect();
    if chars.len() <= max_len {
        return full;
    }

    let lower_full = full.to_lowercase();
    let mut match_char_pos: Option<usize> = None;
    for tok in query_tokens {
        let lt = tok.to_lowercase();
        if let Some(byte_idx) = lower_full.find(&lt) {
            let char_idx = lower_full[..byte_idx].chars().count();
            match_char_pos = Some(match match_char_pos {
                Some(prev) => prev.min(char_idx),
                None => char_idx,
            });
        }
    }

    let Some(m_pos) = match_char_pos else {
        let mut end = max_len.min(chars.len());
        let min_cut = max_len / 2;
        while end > min_cut && !chars[end - 1].is_whitespace() {
            end -= 1;
        }
        let s: String = chars[..end].iter().collect();
        return format!("{}...", s.trim_end());
    };

    let half = max_len / 2;
    let mut start = m_pos.saturating_sub(half);
    let mut end = (start + max_len).min(chars.len());
    if end - start < max_len {
        start = end.saturating_sub(max_len);
    }
    if start > 0 {
        let mut probe = start;
        while probe < m_pos && !chars[probe].is_whitespace() {
            probe += 1;
        }
        if probe < m_pos {
            start = (probe + 1).min(m_pos);
        }
    }
    if end < chars.len() {
        let mut probe = end;
        while probe > m_pos && !chars[probe - 1].is_whitespace() {
            probe -= 1;
        }
        if probe > m_pos {
            end = probe;
        }
    }
    let slice: String = chars[start..end].iter().collect();
    let prefix = if start > 0 { "..." } else { "" };
    let suffix = if end < chars.len() { "..." } else { "" };
    format!("{prefix}{}{suffix}", slice.trim())
}

pub struct IndexStore {
    root: PathBuf,
    db_path: PathBuf,
    embedder: Arc<CompactVectorEmbedder>,
    dedup_rules: DedupRules,
    rrf_config: RrfConfig,
    read_conn: Mutex<Option<Connection>>,
}

impl IndexStore {
    pub fn open(
        root: impl AsRef<Path>,
        location: IndexLocation,
        svd_dir: Option<&Path>,
    ) -> Result<Self, IndexError> {
        let embedder = Arc::new(CompactVectorEmbedder::from_svd_dir(svd_dir));
        Self::open_with_shared_embedder(root, location, embedder)
    }

    pub fn open_with_shared_embedder(
        root: impl AsRef<Path>,
        location: IndexLocation,
        embedder: Arc<CompactVectorEmbedder>,
    ) -> Result<Self, IndexError> {
        register_sqlite_vec();
        let canon_root = canonicalize_root(root)?;
        let db_path = match location {
            IndexLocation::InsideRoot => canon_root.join(INTERNAL_STATE_DIR).join("sbup_state.db"),
            IndexLocation::CustomDb(p) => p,
        };
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let dedup_rules: DedupRules = serde_json::from_str(EMBEDDED_DEDUP_RULES_JSON)?;
        let rrf_config: RrfConfig = serde_json::from_str(EMBEDDED_RRF_CONFIG_JSON)?;

        let store = Self {
            root: canon_root,
            db_path,
            embedder,
            dedup_rules,
            rrf_config,
            read_conn: Mutex::new(None),
        };
        store.init_schema()?;
        Ok(store)
    }

    pub fn shared_embedder(&self) -> Arc<CompactVectorEmbedder> {
        Arc::clone(&self.embedder)
    }

    pub fn indexed_file_count(&self) -> usize {
        self.open_read_connection()
            .ok()
            .and_then(|conn| {
                conn.query_row("SELECT COUNT(*) FROM files_inventory", [], |r| {
                    r.get::<_, i64>(0)
                })
                .ok()
            })
            .unwrap_or(0)
            .max(0) as usize
    }

    pub fn clear_routing_feedback(&self) -> Result<(), IndexError> {
        let conn = self.open_connection()?;
        conn.execute("DELETE FROM routing_feedback", [])?;
        Ok(())
    }

    pub fn clear_index_memory(&self) -> Result<usize, IndexError> {
        self.close_read_connection();
        let prev_count = self.indexed_file_count();
        let mut conn = self.open_connection()?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM chunks_vec", [])?;
        tx.execute("DELETE FROM chunks", [])?;
        tx.execute("DELETE FROM documents", [])?;
        tx.execute("DELETE FROM files_inventory", [])?;
        tx.execute("DELETE FROM dedup_sketches", [])?;
        tx.execute("DELETE FROM ocr_cache", [])?;
        tx.execute("DELETE FROM media_metadata", [])?;
        tx.execute("DELETE FROM file_tags", [])?;
        tx.execute("DELETE FROM routing_feedback", [])?;
        tx.execute("DELETE FROM drive_volumes", [])?;
        tx.execute("DELETE FROM index_meta WHERE key = 'last_scan_at'", [])?;
        tx.commit()?;
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        Ok(prev_count)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn embedder_mode(&self) -> &str {
        self.embedder.mode()
    }

    pub fn embed_document_f32(&self, text: &str) -> Vec<f32> {
        self.embedder.encode_f32(text)
    }

    pub fn has_neural_embedder(&self) -> bool {
        self.embedder.is_neural_semantic()
    }

    pub fn load_cached_doc_embeddings(
        &self,
        subpath: &str,
    ) -> Result<HashMap<String, Vec<f32>>, IndexError> {
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let conn = self.open_read_connection()?;
        let mut out = HashMap::new();
        let decode_blob = |raw: Vec<u8>| -> Option<Vec<f32>> {
            if raw.is_empty() {
                return None;
            }
            let mut v: Vec<f32> = raw.into_iter().map(|b| (b as i8) as f32).collect();
            let norm = v
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                .sqrt() as f32;
            if norm <= 1e-8 {
                return None;
            }
            for x in &mut v {
                *x /= norm;
            }
            Some(v)
        };
        if norm_sub == "." {
            let mut stmt = conn.prepare(
                "SELECT c.doc_id, v.embedding
                 FROM chunks c
                 JOIN chunks_vec v ON v.chunk_id = c.chunk_id
                 WHERE c.chunk_index = 0",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?;
            for row in rows {
                let (doc_id, blob) = row?;
                if let Some(vec) = decode_blob(blob) {
                    out.insert(doc_id, vec);
                }
            }
        } else {
            let prefix = format!("{norm_sub}/");
            let mut upper = prefix.clone();
            upper.pop();
            upper.push('0');
            let mut stmt = conn.prepare(
                "SELECT c.doc_id, v.embedding
                 FROM chunks c
                 JOIN chunks_vec v ON v.chunk_id = c.chunk_id
                 WHERE c.chunk_index = 0 AND c.doc_id >= ?1 AND c.doc_id < ?2",
            )?;
            let rows = stmt.query_map(params![prefix, upper], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?;
            for row in rows {
                let (doc_id, blob) = row?;
                if let Some(vec) = decode_blob(blob) {
                    out.insert(doc_id, vec);
                }
            }
        }
        Ok(out)
    }

    pub fn open_connection(&self) -> Result<Connection, IndexError> {
        register_sqlite_vec();
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(Duration::from_secs(15))?;
        conn.execute_batch(
            "PRAGMA foreign_keys = ON; PRAGMA temp_store = MEMORY; PRAGMA cache_size = -32768;",
        )?;
        Ok(conn)
    }

    pub fn open_read_connection(&self) -> Result<Connection, IndexError> {
        register_sqlite_vec();
        let conn = Connection::open_with_flags(
            &self.db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::from_secs(15))?;
        let _ = conn.execute_batch("PRAGMA temp_store = MEMORY; PRAGMA cache_size = -32768;");
        Ok(conn)
    }

    pub fn close_read_connection(&self) {
        if let Ok(mut guard) = self.read_conn.lock() {
            *guard = None;
        }
    }

    fn init_schema(&self) -> Result<(), IndexError> {
        let conn = self.open_connection()?;
        conn.execute_batch(EMBEDDED_SCHEMA_SQL)?;

        let existing_dim: Option<String> = conn
            .query_row(
                "SELECT value FROM index_meta WHERE key = 'vec_dim'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let target_dim = self.embedder.dim().to_string();
        if existing_dim.as_deref() != Some(target_dim.as_str()) {
            conn.execute("DROP TABLE IF EXISTS chunks_vec", [])?;
        }

        let vec_ddl = format!(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(chunk_id INTEGER PRIMARY KEY, embedding int8[{}] distance_metric=cosine)",
            self.embedder.dim()
        );
        conn.execute(&vec_ddl, [])?;
        conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('vec_dim', ?1)",
            params![target_dim],
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('root_canonical', ?1)",
            params![self.root.to_string_lossy().as_ref()],
        )?;
        conn.execute(
            "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedder_mode', ?1)",
            params![self.embedder.mode()],
        )?;
        drop(conn);
        Ok(())
    }

    fn delete_document_rows(conn: &Connection, doc_id: &str) -> Result<(), IndexError> {
        let mut stmt = conn.prepare("SELECT chunk_id FROM chunks WHERE doc_id = ?1")?;
        let chunk_ids: Vec<i64> = stmt
            .query_map(params![doc_id], |r| r.get(0))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        for cid in chunk_ids {
            conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?1", params![cid])?;
        }
        conn.execute("DELETE FROM documents WHERE doc_id = ?1", params![doc_id])?;
        Ok(())
    }

    fn load_cached_ocr_pages(
        conn: &Connection,
        blake3_hash: &str,
    ) -> Result<Option<Vec<OcrPageResult>>, IndexError> {
        let mut stmt = conn.prepare(
            "SELECT ocr_text, word_boxes_json, lang
             FROM ocr_cache
             WHERE blake3_hash = ?1 AND lang != 'none'
             ORDER BY page_index ASC",
        )?;
        let rows: Vec<OcrPageResult> = stmt
            .query_map(params![blake3_hash], |r| {
                let text: String = r.get(0)?;
                let boxes_json: String = r.get(1)?;
                let lang: String = r.get(2)?;
                let boxes: Vec<OcrWordBox> = serde_json::from_str(&boxes_json).unwrap_or_default();
                Ok(OcrPageResult { text, boxes, lang })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        if rows.is_empty() {
            Ok(None)
        } else {
            Ok(Some(rows))
        }
    }

    fn save_cached_ocr_pages(
        conn: &Connection,
        blake3_hash: &str,
        pages: &[OcrPageResult],
        now_iso: &str,
    ) -> Result<(), IndexError> {
        if pages.is_empty() {
            conn.execute(
                "INSERT OR REPLACE INTO ocr_cache(blake3_hash, page_index, ocr_text, word_boxes_json, lang, created_at)
                 VALUES (?1, 0, '', '[]', 'empty', ?2)",
                params![blake3_hash, now_iso],
            )?;
            return Ok(());
        }
        for (idx, page) in pages.iter().enumerate() {
            let boxes_json = serde_json::to_string(&page.boxes)?;
            conn.execute(
                "INSERT OR REPLACE INTO ocr_cache(blake3_hash, page_index, ocr_text, word_boxes_json, lang, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    blake3_hash,
                    idx as i64,
                    page.text,
                    boxes_json,
                    page.lang,
                    now_iso,
                ],
            )?;
        }
        Ok(())
    }

    pub fn refresh_index(&self, subpath: &str) -> Result<ScanMetrics, IndexError> {
        self.refresh_index_with_options(subpath, &RefreshOptions::default())
    }

    pub fn refresh_index_with_options(
        &self,
        subpath: &str,
        opts: &RefreshOptions,
    ) -> Result<ScanMetrics, IndexError> {
        self.refresh_index_with_options_cancellable(subpath, opts, None)
    }

    pub fn refresh_index_with_options_cancellable(
        &self,
        subpath: &str,
        opts: &RefreshOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<ScanMetrics, IndexError> {
        let t0 = Instant::now();
        let policy = if opts.include_excluded {
            ExclusionPolicy::include_everything()
        } else {
            ExclusionPolicy::default()
        };
        let scanner = MftUsnScanner {
            max_threads: opts.max_worker_threads.clamp(1, 4),
            policy,
            ..MftUsnScanner::default()
        };
        let tier1 = scanner.scan_subpath_with_fallback(&self.root, subpath, opts.use_turbo_ntfs)?;
        if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
            return Ok(ScanMetrics {
                scan_mode: tier1.scan_mode,
                total_files: tier1.entries.len(),
                indexed_new_or_changed: 0,
                unchanged_skipped: 0,
                removed_files: 0,
                excluded_files: tier1.excluded_files,
                ocr_pages_run: 0,
                ocr_cache_hits: 0,
                skipped_lock_files: tier1.skipped_lock_files,
                skipped_reparse_points: tier1.skipped_reparse_points,
                skipped_unsafe_names: tier1.skipped_unsafe_names,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                db_size_kb: 0.0,
                fallback_note: tier1.fallback_note,
            });
        }
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let now_iso = now_utc_iso();

        let mut conn = self.open_connection()?;
        let mut existing: HashMap<String, (u64, i64, i64, i64, i64, bool)> = HashMap::new();
        {
            if norm_sub == "." {
                let mut stmt = conn.prepare(
                    "SELECT rel_path, size_bytes, mtime_ns, is_excluded, is_text_indexed, ocr_applied, blake3
                     FROM files_inventory",
                )?;
                let rows = stmt.query_map([], |r| {
                    let b3: String = r.get(6)?;
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u64,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, i64>(5)?,
                        !b3.is_empty(),
                    ))
                })?;
                for row in rows {
                    let (rel, sz, mt, excl, is_txt, ocr_ap, has_b3) = row?;
                    existing.insert(rel, (sz, mt, excl, is_txt, ocr_ap, has_b3));
                }
            } else {
                let prefix = format!("{norm_sub}/%");
                let mut stmt = conn.prepare(
                    "SELECT rel_path, size_bytes, mtime_ns, is_excluded, is_text_indexed, ocr_applied, blake3
                     FROM files_inventory
                     WHERE rel_path = ?1 OR rel_path LIKE ?2",
                )?;
                let rows = stmt.query_map(params![norm_sub, prefix], |r| {
                    let b3: String = r.get(6)?;
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u64,
                        r.get::<_, i64>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, i64>(5)?,
                        !b3.is_empty(),
                    ))
                })?;
                for row in rows {
                    let (rel, sz, mt, excl, is_txt, ocr_ap, has_b3) = row?;
                    existing.insert(rel, (sz, mt, excl, is_txt, ocr_ap, has_b3));
                }
            }
        }

        let mut existing_sketches: HashSet<String> = if opts.tier1_only {
            HashSet::new()
        } else {
            let mut stmt = conn.prepare("SELECT content_hash FROM dedup_sketches")?;
            let set = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<Result<HashSet<_>, _>>()?;
            set
        };

        let mut folder_totals: HashMap<String, (usize, usize)> = HashMap::new();
        let mut total_standalone_images = 0usize;
        for entry in &tier1.entries {
            if entry.is_excluded {
                continue;
            }
            let is_img = is_ocr_image_extension(&entry.ext);
            if is_img {
                total_standalone_images += 1;
            }
            if let Some((parent, _)) = entry.rel_path.rsplit_once('/') {
                let slot = folder_totals.entry(parent.to_ascii_lowercase()).or_insert((0, 0));
                slot.0 += 1;
                if is_img {
                    slot.1 += 1;
                }
            }
        }
        let bulk_skip_standalone_images = total_standalone_images > 40;
        let photo_album_dirs: HashSet<String> = folder_totals
            .into_iter()
            .filter_map(|(dir, (tot, imgs))| {
                (imgs >= 12 && tot > 0 && (imgs as f32 / tot as f32) >= 0.80).then_some(dir)
            })
            .collect();

        let mut seen_paths: HashSet<String> = HashSet::with_capacity(tier1.entries.len());
        let mut unchanged = 0usize;
        let mut changed = 0usize;
        let mut ocr_pages_run = 0usize;
        let mut ocr_cache_hits = 0usize;
        let mut runtime_skipped_locks = 0usize;
        let mut ocr_provider: Option<Option<WinRtOcrProvider>> = None;

        let mut meta_only_indices: Vec<usize> = Vec::new();
        let mut work_items: Vec<(usize, bool)> = Vec::new();

        for (entry_idx, entry) in tier1.entries.iter().enumerate() {
            seen_paths.insert(entry.rel_path.clone());
            let want_excl = i64::from(entry.is_excluded);
            let clean_ext_early = normalize_ext(&entry.ext);
            let is_doc_or_ocr = ALLOWED_DOCUMENT_EXTENSIONS.contains(&clean_ext_early.as_str());
            let is_photo_album_img = is_ocr_image_extension(&entry.ext)
                && (bulk_skip_standalone_images
                    || entry.size_bytes > 2 * 1024 * 1024
                    || entry
                        .rel_path
                        .rsplit_once('/')
                        .map(|(p, _)| photo_album_dirs.contains(&p.to_ascii_lowercase()))
                        .unwrap_or(false));
            if let Some(&(prev_size, prev_mtime, prev_excl, prev_text, prev_ocr, prev_has_b3)) =
                existing.get(&entry.rel_path)
            {
                let same_meta = prev_size == entry.size_bytes
                    && prev_mtime == entry.mtime_ns
                    && prev_excl == want_excl;
                let needs_tier2_upgrade = !opts.tier1_only
                    && !entry.is_excluded
                    && is_doc_or_ocr
                    && entry.size_bytes > 0
                    && !prev_has_b3
                    && !is_photo_album_img;
                let needs_ocr_retry = !opts.tier1_only
                    && !entry.is_excluded
                    && opts.ocr_enabled
                    && !is_photo_album_img
                    && prev_text == 0
                    && prev_ocr == 0
                    && is_ocr_candidate_extension(&entry.ext);
                if same_meta && !needs_tier2_upgrade && !needs_ocr_retry {
                    unchanged += 1;
                    continue;
                }
            }

            if opts.tier1_only || entry.is_excluded || (!is_doc_or_ocr && entry.size_bytes > 0) {
                meta_only_indices.push(entry_idx);
            } else {
                work_items.push((entry_idx, is_photo_album_img));
            }
        }

        {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT OR REPLACE INTO drive_volumes(
                    volume_serial, root_path, usn_journal_id, last_usn, scan_mode, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    tier1.volume_serial as i64,
                    self.root.to_string_lossy().as_ref(),
                    tier1.usn_journal_id as i64,
                    tier1.last_usn,
                    tier1.scan_mode,
                    now_iso,
                ],
            )?;
            for entry_idx in meta_only_indices {
                let entry = &tier1.entries[entry_idx];
                let want_excl = i64::from(entry.is_excluded);
                if entry.is_excluded && existing.contains_key(&entry.rel_path) {
                    Self::delete_document_rows(&tx, &entry.rel_path)?;
                }
                let mut inv_stmt = tx.prepare_cached(
                    "INSERT OR REPLACE INTO files_inventory(
                        volume_serial, mft_file_id, parent_file_id, rel_path, size_bytes, mtime_ns,
                        blake3, sha256, content_hash, ext, is_reparse_point, is_excluded,
                        is_text_indexed, ocr_applied, indexed_at
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, '', '', '', ?7, ?8, ?9, 0, 0, ?10)",
                )?;
                inv_stmt.execute(params![
                    entry.volume_serial as i64,
                    entry.mft_file_id as i64,
                    entry.parent_file_id as i64,
                    entry.rel_path,
                    entry.size_bytes as i64,
                    entry.mtime_ns,
                    entry.ext,
                    i64::from(entry.is_reparse_point),
                    want_excl,
                    now_iso,
                ])?;
                changed += 1;
            }
            tx.commit()?;
        }

        struct PreparedFileWork {
            entry_idx: usize,
            skipped_lock: bool,
            hashes: sbup_ntfs::FileHashes,
            extracted_doc: Option<ExtractedDocument>,
            base_needs_ocr: bool,
            chunks_with_vecs: Vec<(DocumentChunk, Option<Vec<u8>>)>,
            sketch: Option<dedup::CachedSketch>,
        }

        let is_skippable_io = |err: &std::io::Error| -> bool {
            if matches!(
                err.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
            ) {
                return true;
            }
            #[cfg(windows)]
            {
                if matches!(err.raw_os_error(), Some(5 | 32 | 33)) {
                    return true;
                }
            }
            false
        };

        let prepare_one = |entry_idx: usize, is_photo_album_img: bool| -> Result<PreparedFileWork, IndexError> {
            let entry = &tier1.entries[entry_idx];
            let hashes = if is_photo_album_img {
                sbup_ntfs::FileHashes {
                    blake3: String::new(),
                    sha256: String::new(),
                    size_bytes: entry.size_bytes,
                }
            } else {
                match compute_file_hashes(&entry.abs_path) {
                    Ok(h) => h,
                    Err(NtfsGuardError::Io(ref e)) if is_skippable_io(e) => {
                        return Ok(PreparedFileWork {
                            entry_idx,
                            skipped_lock: true,
                            hashes: sbup_ntfs::FileHashes {
                                blake3: String::new(),
                                sha256: String::new(),
                                size_bytes: entry.size_bytes,
                            },
                            extracted_doc: None,
                            base_needs_ocr: false,
                            chunks_with_vecs: Vec::new(),
                            sketch: None,
                        });
                    }
                    Err(e) => return Err(IndexError::Ntfs(e)),
                }
            };

            let extracted_doc = if is_extractable_extension(&entry.ext) {
                match extract_document(&entry.abs_path, &entry.rel_path) {
                    Ok(d) => Some(d),
                    Err(ExtractError::Io(ref e)) if is_skippable_io(e) => {
                        return Ok(PreparedFileWork {
                            entry_idx,
                            skipped_lock: true,
                            hashes,
                            extracted_doc: None,
                            base_needs_ocr: false,
                            chunks_with_vecs: Vec::new(),
                            sketch: None,
                        });
                    }
                    Err(_) => None,
                }
            } else {
                None
            };

            let clean_ext = normalize_ext(&entry.ext);
            let base_needs_ocr = if is_photo_album_img {
                false
            } else {
                match extracted_doc.as_ref() {
                    Some(doc) => {
                        needs_ocr_fallback(&doc.cleaned_text)
                            || (clean_ext == "pdf"
                                && entry.size_bytes > 500_000
                                && doc.cleaned_text.chars().filter(|c| c.is_alphabetic()).count()
                                    < 300)
                    }
                    None => is_ocr_candidate_extension(&entry.ext),
                }
            };

            let will_run_ocr =
                opts.ocr_enabled && is_ocr_candidate_extension(&entry.ext) && base_needs_ocr;

            let mut chunks_with_vecs = Vec::new();
            let mut sketch = None;
            let neural_vec_chunk_cap = if self.embedder.is_neural_semantic() {
                2usize
            } else {
                usize::MAX
            };
            if !will_run_ocr {
                if let Some(ref doc) = extracted_doc {
                    if !doc.cleaned_text.is_empty() {
                        let chunks = chunk_document(&entry.rel_path, &doc.title, &doc.cleaned_text);
                        chunks_with_vecs.reserve(chunks.len());
                        for (idx, ch) in chunks.into_iter().enumerate() {
                            let vec_opt = if idx < neural_vec_chunk_cap {
                                let passage =
                                    format!("{}\n{}\n{}", ch.title, ch.heading_path, ch.text);
                                let vec = self.embedder.encode_int8(&passage);
                                Some(int8_to_bytes(&vec))
                            } else {
                                None
                            };
                            chunks_with_vecs.push((ch, vec_opt));
                        }
                        sketch = Some(dedup::build_cached_sketch(
                            &doc.content_hash,
                            &doc.cleaned_text,
                        ));
                    }
                }
            }

            Ok(PreparedFileWork {
                entry_idx,
                skipped_lock: false,
                hashes,
                extracted_doc,
                base_needs_ocr,
                chunks_with_vecs,
                sketch,
            })
        };

        const SCAN_BATCH_SIZE: usize = 64;
        let worker_count = opts.max_worker_threads.clamp(1, 4);
        let mut was_cancelled = false;

        for batch in work_items.chunks(SCAN_BATCH_SIZE) {
            if cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false) {
                was_cancelled = true;
                break;
            }
            let prepared_batch: Vec<PreparedFileWork> = if worker_count > 1 && batch.len() >= 8 {
                let chunk_sz = batch.len().div_ceil(worker_count);
                let mut results: Vec<Result<Vec<PreparedFileWork>, IndexError>> = Vec::new();
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for sub in batch.chunks(chunk_sz) {
                        handles.push(s.spawn(move || {
                            let mut local = Vec::with_capacity(sub.len());
                            for &(entry_idx, is_photo) in sub {
                                local.push(prepare_one(entry_idx, is_photo)?);
                            }
                            Ok::<Vec<PreparedFileWork>, IndexError>(local)
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok(r) => results.push(r),
                            Err(_) => results.push(Err(IndexError::InvalidArgument(
                                "scan worker thread panicked".to_string(),
                            ))),
                        }
                    }
                });
                let mut flat = Vec::with_capacity(batch.len());
                for r in results {
                    flat.extend(r?);
                }
                flat
            } else {
                let mut flat = Vec::with_capacity(batch.len());
                for &(entry_idx, is_photo) in batch {
                    flat.push(prepare_one(entry_idx, is_photo)?);
                }
                flat
            };

            let tx = conn.transaction()?;
            for mut item in prepared_batch {
                if item.skipped_lock {
                    runtime_skipped_locks += 1;
                    continue;
                }
                let entry = &tier1.entries[item.entry_idx];
                changed += 1;
                let hashes = item.hashes;
                let mut is_text = 0i64;
                let mut ocr_applied = 0i64;
                let mut content_hash = if hashes.blake3.len() >= 32 {
                    hashes.blake3[..32].to_string()
                } else {
                    blake3::hash(entry.rel_path.as_bytes()).to_hex()[..32].to_string()
                };
                if existing.contains_key(&entry.rel_path) {
                    Self::delete_document_rows(&tx, &entry.rel_path)?;
                }

                if opts.ocr_enabled && is_ocr_candidate_extension(&entry.ext) && item.base_needs_ocr
                {
                    let cached_pages = Self::load_cached_ocr_pages(&tx, &hashes.blake3)?;
                    let pages_opt = if let Some(cached) = cached_pages {
                        ocr_cache_hits += 1;
                        Some(cached)
                    } else {
                        let provider_ref = ocr_provider
                            .get_or_insert_with(|| WinRtOcrProvider::new().ok())
                            .as_ref();
                        if let Some(prov) = provider_ref {
                            match prov.ocr_file_pages(&entry.abs_path, opts.max_ocr_pages) {
                                Ok(pages) => {
                                    ocr_pages_run += pages.len();
                                    Self::save_cached_ocr_pages(
                                        &tx,
                                        &hashes.blake3,
                                        &pages,
                                        &now_iso,
                                    )?;
                                    Some(pages)
                                }
                                Err(_) => {
                                    let _ = Self::save_cached_ocr_pages(
                                        &tx,
                                        &hashes.blake3,
                                        &[],
                                        &now_iso,
                                    );
                                    Some(Vec::new())
                                }
                            }
                        } else {
                            None
                        }
                    };

                    if let Some(pages) = pages_opt {
                        ocr_applied = 1;
                        let (joined_ocr, _) = merge_ocr_pages(&pages);
                        if !joined_ocr.trim().is_empty() {
                            let source_ext = normalize_ext(&entry.ext);
                            let merged_raw = match item.extracted_doc.as_ref() {
                                Some(prev)
                                    if !prev.cleaned_text.trim().is_empty()
                                        && !needs_ocr_fallback(&prev.cleaned_text) =>
                                {
                                    format!("{}\n\n{}", prev.cleaned_text, joined_ocr)
                                }
                                _ => joined_ocr,
                            };
                            item.extracted_doc = Some(build_extracted_document_from_text(
                                &entry.rel_path,
                                &source_ext,
                                merged_raw,
                                None,
                                entry.size_bytes,
                            ));
                        }
                    }

                    if let Some(ref doc) = item.extracted_doc {
                        if !doc.cleaned_text.is_empty() {
                            let chunks =
                                chunk_document(&entry.rel_path, &doc.title, &doc.cleaned_text);
                            let neural_vec_chunk_cap = if self.embedder.is_neural_semantic() {
                                2usize
                            } else {
                                usize::MAX
                            };
                            item.chunks_with_vecs.clear();
                            for (idx, ch) in chunks.into_iter().enumerate() {
                                let vec_opt = if idx < neural_vec_chunk_cap {
                                    let passage =
                                        format!("{}\n{}\n{}", ch.title, ch.heading_path, ch.text);
                                    let vec = self.embedder.encode_int8(&passage);
                                    Some(int8_to_bytes(&vec))
                                } else {
                                    None
                                };
                                item.chunks_with_vecs.push((ch, vec_opt));
                            }
                            if !existing_sketches.contains(&doc.content_hash) {
                                item.sketch = Some(dedup::build_cached_sketch(
                                    &doc.content_hash,
                                    &doc.cleaned_text,
                                ));
                            }
                        }
                    }
                }

                if let Some(doc) = item.extracted_doc {
                    content_hash = doc.content_hash.clone();
                    if !doc.cleaned_text.is_empty() {
                        is_text = 1;
                        {
                            let mut doc_stmt = tx.prepare_cached(
                                "INSERT OR REPLACE INTO documents(
                                    doc_id, source_path, source_type, title, raw_bytes, clean_bytes, content_hash, summary_cache, updated_at
                                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, '', ?8)",
                            )?;
                            doc_stmt.execute(params![
                                entry.rel_path,
                                entry.rel_path,
                                doc.source_type,
                                doc.title,
                                doc.raw_bytes as i64,
                                doc.clean_bytes as i64,
                                doc.content_hash,
                                now_iso,
                            ])?;
                        }
                        for (ch, vec_opt) in item.chunks_with_vecs {
                            {
                                let mut ch_stmt = tx.prepare_cached(
                                    "INSERT INTO chunks(doc_id, chunk_index, title, heading_path, text, char_count, token_count)
                                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                                )?;
                                ch_stmt.execute(params![
                                    ch.doc_id,
                                    ch.chunk_index as i64,
                                    ch.title,
                                    ch.heading_path,
                                    ch.text,
                                    ch.char_count as i64,
                                    (ch.char_count / 4).max(1) as i64,
                                ])?;
                            }
                            if let Some(vec_bytes) = vec_opt {
                                let chunk_id = tx.last_insert_rowid();
                                let mut vec_stmt = tx.prepare_cached(
                                    "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?1, vec_int8(?2))",
                                )?;
                                vec_stmt.execute(params![chunk_id, vec_bytes])?;
                            }
                        }
                        if !existing_sketches.contains(&doc.content_hash) {
                            let sketch = item.sketch.unwrap_or_else(|| {
                                dedup::build_cached_sketch(&doc.content_hash, &doc.cleaned_text)
                            });
                            let mut sk_stmt = tx.prepare_cached(
                                "INSERT OR REPLACE INTO dedup_sketches(
                                    content_hash, normalized_hash, word_count, minhash_u32, anchors_json, normalized_text
                                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                            )?;
                            sk_stmt.execute(params![
                                sketch.content_hash,
                                sketch.normalized_hash,
                                sketch.word_count as i64,
                                sketch.minhash_u32,
                                dedup::serialize_anchors(&sketch.anchors),
                                sketch.normalized_text,
                            ])?;
                            existing_sketches.insert(doc.content_hash);
                        }
                    }
                }

                let mut inv_stmt = tx.prepare_cached(
                    "INSERT OR REPLACE INTO files_inventory(
                        volume_serial, mft_file_id, parent_file_id, rel_path, size_bytes, mtime_ns,
                        blake3, sha256, content_hash, ext, is_reparse_point, is_excluded,
                        is_text_indexed, ocr_applied, indexed_at
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0, ?12, ?13, ?14)",
                )?;
                inv_stmt.execute(params![
                    entry.volume_serial as i64,
                    entry.mft_file_id as i64,
                    entry.parent_file_id as i64,
                    entry.rel_path,
                    entry.size_bytes as i64,
                    entry.mtime_ns,
                    hashes.blake3,
                    hashes.sha256,
                    content_hash,
                    entry.ext,
                    i64::from(entry.is_reparse_point),
                    is_text,
                    ocr_applied,
                    now_iso,
                ])?;
            }
            tx.commit()?;
        }

        let mut removed = 0usize;
        if !was_cancelled {
            let tx = conn.transaction()?;
            for old_path in existing.keys() {
                if !seen_paths.contains(old_path) {
                    removed += 1;
                    Self::delete_document_rows(&tx, old_path)?;
                    tx.execute(
                        "DELETE FROM files_inventory WHERE rel_path = ?1",
                        params![old_path],
                    )?;
                }
            }

            tx.execute(
                "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('last_scan_at', ?1)",
                params![now_iso],
            )?;
            tx.commit()?;
        }
        drop(conn);

        let db_size_kb = fs::metadata(&self.db_path)
            .map(|m| (m.len() as f64) / 1024.0)
            .unwrap_or(0.0);

        Ok(ScanMetrics {
            scan_mode: tier1.scan_mode,
            total_files: tier1.entries.len(),
            indexed_new_or_changed: changed,
            unchanged_skipped: unchanged,
            removed_files: removed,
            excluded_files: tier1.excluded_files,
            ocr_pages_run,
            ocr_cache_hits,
            skipped_lock_files: tier1.skipped_lock_files + runtime_skipped_locks,
            skipped_reparse_points: tier1.skipped_reparse_points,
            skipped_unsafe_names: tier1.skipped_unsafe_names,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            db_size_kb,
            fallback_note: tier1.fallback_note,
        })
    }

    pub fn build_drive_map(
        &self,
        subpath: &str,
        top_n: usize,
        opts: &RefreshOptions,
    ) -> Result<DriveMapSummary, IndexError> {
        let t0 = Instant::now();
        let policy = if opts.include_excluded {
            ExclusionPolicy::include_everything()
        } else {
            ExclusionPolicy::default()
        };
        let scanner = MftUsnScanner {
            max_threads: opts.max_worker_threads.clamp(1, 4),
            policy,
            ..MftUsnScanner::default()
        };
        let tier1 = scanner.scan_subpath_with_fallback(&self.root, subpath, opts.use_turbo_ntfs)?;
        let mut total_bytes = 0u64;
        let mut excluded_bytes = 0u64;
        let mut doc_files = 0usize;
        for e in &tier1.entries {
            total_bytes = total_bytes.saturating_add(e.size_bytes);
            if e.is_excluded {
                excluded_bytes = excluded_bytes.saturating_add(e.size_bytes);
            } else {
                let clean = e.ext.trim_start_matches('.').to_ascii_lowercase();
                if ALLOWED_DOCUMENT_EXTENSIONS.contains(&clean.as_str()) {
                    doc_files += 1;
                }
            }
        }
        let folders = compute_drive_map(&tier1.entries, top_n);
        Ok(DriveMapSummary {
            scan_mode: tier1.scan_mode,
            total_files: tier1.entries.len(),
            total_bytes,
            excluded_files: tier1.excluded_files,
            excluded_bytes,
            doc_files,
            folders,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_note: tier1.fallback_note,
        })
    }

    pub fn build_drive_map_from_index(
        &self,
        subpath: &str,
        top_n: usize,
    ) -> Result<Option<DriveMapSummary>, IndexError> {
        let t0 = Instant::now();
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let conn = self.open_read_connection()?;
        let total_rows: i64 =
            conn.query_row("SELECT COUNT(*) FROM files_inventory", [], |r| r.get(0))?;
        if total_rows <= 0 {
            return Ok(None);
        }

        let prefix = if norm_sub == "." {
            String::new()
        } else {
            format!("{norm_sub}/")
        };
        let upper = if prefix.is_empty() {
            String::new()
        } else {
            let mut u = prefix.clone();
            u.pop();
            u.push('0');
            u
        };

        let mut total_files = 0usize;
        let mut total_bytes = 0u64;
        let mut excluded_files = 0usize;
        let mut excluded_bytes = 0u64;
        let mut doc_files = 0usize;
        let mut folder_stats: HashMap<String, (usize, u64, usize, bool)> = HashMap::new();

        {
            let sql = if prefix.is_empty() {
                "SELECT rel_path, ext, size_bytes, is_excluded FROM files_inventory"
            } else {
                "SELECT rel_path, ext, size_bytes, is_excluded FROM files_inventory WHERE rel_path >= ?1 AND rel_path < ?2"
            };
            let mut stmt = conn.prepare(sql)?;
            let mut accumulate = |rel_path: String, ext: String, size_bytes: u64, is_excluded: bool| {
                total_files += 1;
                total_bytes = total_bytes.saturating_add(size_bytes);
                let mut is_doc = false;
                if is_excluded {
                    excluded_files += 1;
                    excluded_bytes = excluded_bytes.saturating_add(size_bytes);
                } else {
                    let clean = ext.trim_start_matches('.').to_ascii_lowercase();
                    if ALLOWED_DOCUMENT_EXTENSIONS.contains(&clean.as_str()) {
                        doc_files += 1;
                        is_doc = true;
                    }
                }
                let rest = if prefix.is_empty() {
                    rel_path.as_str()
                } else {
                    rel_path.strip_prefix(&prefix).unwrap_or(rel_path.as_str())
                };
                let bucket = match rest.split_once('/') {
                    Some((first, _)) => {
                        if prefix.is_empty() {
                            first.to_string()
                        } else {
                            format!("{prefix}{first}")
                        }
                    }
                    None => {
                        if norm_sub == "." {
                            ".".to_string()
                        } else {
                            norm_sub.clone()
                        }
                    }
                };
                let slot = folder_stats.entry(bucket).or_insert((0, 0, 0, true));
                slot.0 += 1;
                slot.1 = slot.1.saturating_add(size_bytes);
                if is_doc {
                    slot.2 += 1;
                }
                if !is_excluded {
                    slot.3 = false;
                }
            };
            if prefix.is_empty() {
                let rows = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?.max(0) as u64,
                        r.get::<_, i64>(3)? != 0,
                    ))
                })?;
                for row in rows {
                    let (rp, ext, sz, ex) = row?;
                    accumulate(rp, ext, sz, ex);
                }
            } else {
                let rows = stmt.query_map(params![prefix, upper], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?.max(0) as u64,
                        r.get::<_, i64>(3)? != 0,
                    ))
                })?;
                for row in rows {
                    let (rp, ext, sz, ex) = row?;
                    accumulate(rp, ext, sz, ex);
                }
            }
        }
        let scan_mode: String = conn
            .query_row(
                "SELECT scan_mode FROM drive_volumes ORDER BY updated_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_else(|| "indexed_cache".to_string());
        drop(conn);

        if total_files == 0 {
            return Ok(None);
        }

        let mut folders: Vec<FolderRollup> = folder_stats
            .into_iter()
            .map(|(folder, (file_count, tb, doc_count, is_excluded))| FolderRollup {
                folder,
                file_count,
                total_bytes: tb,
                doc_count,
                is_excluded,
            })
            .collect();
        folders.sort_by(|a, b| {
            b.total_bytes
                .cmp(&a.total_bytes)
                .then_with(|| a.folder.cmp(&b.folder))
        });
        folders.truncate(top_n.max(1));

        Ok(Some(DriveMapSummary {
            scan_mode: format!("{scan_mode} (cached)"),
            total_files,
            total_bytes,
            excluded_files,
            excluded_bytes,
            doc_files,
            folders,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            fallback_note: None,
        }))
    }

    pub fn sync_moved_paths(&self, moves: &[(String, String)]) -> Result<(), IndexError> {
        if moves.is_empty() {
            return Ok(());
        }
        self.close_read_connection();
        let mut conn = self.open_connection()?;
        let now_iso = now_utc_iso();
        let tx = conn.transaction()?;
        for (old_rel, new_rel) in moves {
            let norm_old = old_rel.replace('\\', "/");
            let norm_new = new_rel.replace('\\', "/");
            if norm_old == norm_new {
                continue;
            }
            if norm_new.starts_with(".sbup_quarantine/") || norm_new.starts_with(".sbup/") {
                Self::delete_document_rows(&tx, &norm_old)?;
                let _ = tx.execute(
                    "DELETE FROM files_inventory WHERE rel_path = ?1",
                    params![norm_old],
                );
                continue;
            }
            let _ = tx.execute(
                "DELETE FROM files_inventory WHERE rel_path = ?1",
                params![norm_new],
            );
            let updated_inv = tx.execute(
                "UPDATE files_inventory SET rel_path = ?1, indexed_at = ?2 WHERE rel_path = ?3",
                params![norm_new, now_iso, norm_old],
            )?;
            let doc_row: Option<(String, String, i64, i64, String, String)> = tx
                .query_row(
                    "SELECT source_type, title, raw_bytes, clean_bytes, content_hash, summary_cache
                     FROM documents WHERE doc_id = ?1",
                    params![norm_old],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
                )
                .optional()?;
            if let Some((stype, title, raw_b, clean_b, chash, scache)) = doc_row {
                let mut old_chunks = Vec::new();
                {
                    let mut cstmt = tx.prepare(
                        "SELECT chunk_id, chunk_index, title, heading_path, text, char_count, token_count
                         FROM chunks WHERE doc_id = ?1 ORDER BY chunk_index ASC",
                    )?;
                    let rows = cstmt.query_map(params![norm_old], |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, i64>(5)?,
                            r.get::<_, i64>(6)?,
                        ))
                    })?;
                    for r in rows {
                        old_chunks.push(r?);
                    }
                }
                let mut vec_map: HashMap<i64, Vec<u8>> = HashMap::new();
                for (cid, ..) in &old_chunks {
                    if let Some(blob) = tx
                        .query_row(
                            "SELECT embedding FROM chunks_vec WHERE chunk_id = ?1",
                            params![cid],
                            |r| r.get::<_, Vec<u8>>(0),
                        )
                        .optional()?
                    {
                        vec_map.insert(*cid, blob);
                    }
                }
                Self::delete_document_rows(&tx, &norm_old)?;
                Self::delete_document_rows(&tx, &norm_new)?;
                tx.execute(
                    "INSERT OR REPLACE INTO documents(
                        doc_id, source_path, source_type, title, raw_bytes, clean_bytes, content_hash, summary_cache, updated_at
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![norm_new, norm_new, stype, title, raw_b, clean_b, chash, scache, now_iso],
                )?;
                for (old_cid, cidx, ctitle, hpath, ctext, cchars, ctoks) in old_chunks {
                    tx.execute(
                        "INSERT INTO chunks(doc_id, chunk_index, title, heading_path, text, char_count, token_count)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                        params![norm_new, cidx, ctitle, hpath, ctext, cchars, ctoks],
                    )?;
                    let new_cid = tx.last_insert_rowid();
                    if let Some(blob) = vec_map.remove(&old_cid) {
                        tx.execute(
                            "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?1, vec_int8(?2))",
                            params![new_cid, blob],
                        )?;
                    }
                }
            }
            if updated_inv == 0 {
                if let Ok((_, abs)) =
                    safe_resolve_under_root(&self.root, &norm_new, ResolveOptions::default())
                {
                    if let Ok(meta) = fs::metadata(&abs) {
                        let ext = abs
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| format!(".{}", e.to_ascii_lowercase()))
                            .unwrap_or_default();
                        let mtime_ns = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_nanos() as i64)
                            .unwrap_or(0);
                        tx.execute(
                            "INSERT OR REPLACE INTO files_inventory(
                                volume_serial, mft_file_id, parent_file_id, rel_path, size_bytes, mtime_ns,
                                blake3, sha256, content_hash, ext, is_reparse_point, is_excluded,
                                is_text_indexed, ocr_applied, indexed_at
                             ) VALUES (0, 0, 0, ?1, ?2, ?3, '', '', '', ?4, 0, 0, 0, 0, ?5)",
                            params![norm_new, meta.len() as i64, mtime_ns, ext, now_iso],
                        )?;
                    }
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_or_compute_summary(
        &self,
        rel_path: &str,
        max_sentences: usize,
    ) -> Result<SummaryResult, IndexError> {
        let t0 = Instant::now();
        let limit = max_sentences.clamp(1, 7);
        let (norm_rel, abs_path) =
            safe_resolve_under_root(&self.root, rel_path, ResolveOptions::default())?;

        #[derive(Serialize, Deserialize)]
        struct CachedSummaryPayload {
            max_sentences: usize,
            sentences: Vec<String>,
        }

        let conn = self.open_connection()?;
        let cached_row: Option<(String, String)> = conn
            .query_row(
                "SELECT title, summary_cache FROM documents WHERE doc_id = ?1",
                params![norm_rel],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()?;

        if let Some((_, ref cache_str)) = cached_row {
            if !cache_str.is_empty() {
                if let Ok(payload) = serde_json::from_str::<CachedSummaryPayload>(cache_str) {
                    if payload.max_sentences == limit && !payload.sentences.is_empty() {
                        return Ok(SummaryResult {
                            rel_path: norm_rel,
                            sentences: payload.sentences,
                            cached: true,
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        });
                    }
                }
            }
        }

        let (title, full_text) = if let Some((doc_title, _)) = cached_row {
            let mut stmt = conn.prepare(
                "SELECT text FROM chunks WHERE doc_id = ?1 ORDER BY chunk_index ASC",
            )?;
            let parts: Vec<String> = stmt
                .query_map(params![norm_rel], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            (doc_title, parts.join("\n"))
        } else {
            let ext = abs_path
                .extension()
                .and_then(|e| e.to_str())
                .map(normalize_ext)
                .unwrap_or_default();
            let doc = extract_document(&abs_path, &norm_rel).ok();
            let mut text = doc
                .as_ref()
                .map(|d| d.cleaned_text.clone())
                .unwrap_or_default();
            let mut title = doc
                .as_ref()
                .map(|d| d.title.clone())
                .unwrap_or_else(|| norm_rel.clone());
            if needs_ocr_fallback(&text) && is_ocr_candidate_extension(&ext) {
                let hashes = compute_file_hashes(&abs_path)?;
                let pages = if let Some(cached) = Self::load_cached_ocr_pages(&conn, &hashes.blake3)? {
                    cached
                } else if let Ok(prov) = WinRtOcrProvider::new() {
                    let p = prov.ocr_file_pages(&abs_path, 5).unwrap_or_default();
                    let _ = Self::save_cached_ocr_pages(&conn, &hashes.blake3, &p, &now_utc_iso());
                    p
                } else {
                    Vec::new()
                };
                let (ocr_txt, _) = merge_ocr_pages(&pages);
                if !ocr_txt.trim().is_empty() {
                    let ocr_doc = build_extracted_document_from_text(
                        &norm_rel,
                        &ext,
                        ocr_txt,
                        None,
                        hashes.size_bytes,
                    );
                    title = ocr_doc.title;
                    text = ocr_doc.cleaned_text;
                }
            }
            (title, text)
        };

        let sentences = summarize_text(&title, &full_text, limit);
        if !sentences.is_empty() {
            let payload = CachedSummaryPayload {
                max_sentences: limit,
                sentences: sentences.clone(),
            };
            if let Ok(json_str) = serde_json::to_string(&payload) {
                let _ = conn.execute(
                    "UPDATE documents SET summary_cache = ?1 WHERE doc_id = ?2",
                    params![json_str, norm_rel],
                );
            }
        }

        Ok(SummaryResult {
            rel_path: norm_rel,
            sentences,
            cached: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn inspect_ocr(
        &self,
        rel_path: &str,
        max_pages: usize,
    ) -> Result<OcrInspectResult, IndexError> {
        let t0 = Instant::now();
        let (norm_rel, abs_path) =
            safe_resolve_under_root(&self.root, rel_path, ResolveOptions::default())?;
        let hashes = compute_file_hashes(&abs_path)?;
        let conn = self.open_connection()?;
        let (pages, cached) = if let Some(hit) = Self::load_cached_ocr_pages(&conn, &hashes.blake3)? {
            (hit, true)
        } else {
            let prov = WinRtOcrProvider::new()
                .map_err(|e| IndexError::Io(std::io::Error::other(e.to_string())))?;
            let fresh = prov
                .ocr_file_pages(&abs_path, max_pages.clamp(1, 20))
                .map_err(|e| IndexError::Io(std::io::Error::other(e.to_string())))?;
            Self::save_cached_ocr_pages(&conn, &hashes.blake3, &fresh, &now_utc_iso())?;
            (fresh, false)
        };
        let lang = pages
            .first()
            .map(|p| p.lang.clone())
            .unwrap_or_else(|| "none".to_string());
        let page_count = pages.len();
        let (text, boxes) = merge_ocr_pages(&pages);
        Ok(OcrInspectResult {
            rel_path: norm_rel,
            blake3_hash: hashes.blake3,
            text,
            boxes,
            lang,
            page_count,
            cached,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn search_files(&self, query: &SearchQuery) -> Result<SearchResponse, IndexError> {
        let t0 = Instant::now();
        let top_k = query.top_k.max(1);
        let pool_k = (top_k * 4).max(self.rrf_config.rrf.candidate_pool_k);
        let fts_query = build_fts5_query(&query.query);
        let q_tokens = extract_query_tokens(&query.query);

        let ext_filter = query
            .ext
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!(".{}", s.trim_start_matches('.').to_ascii_lowercase()));
        let min_mtime = match query.date_from.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(iso_date_to_epoch_ns(d, false).ok_or_else(|| {
                IndexError::InvalidArgument(format!(
                    "invalid --date-from {d:?} (expected YYYY-MM-DD)"
                ))
            })?),
            None => None,
        };
        let max_mtime = match query.date_to.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Some(iso_date_to_epoch_ns(d, true).ok_or_else(|| {
                IndexError::InvalidArgument(format!(
                    "invalid --date-to {d:?} (expected YYYY-MM-DD)"
                ))
            })?),
            None => None,
        };

        let matches_meta = |ext: &str, mtime_ns: i64| -> bool {
            if let Some(ref want_ext) = ext_filter {
                if ext.to_ascii_lowercase() != *want_ext {
                    return false;
                }
            }
            if let Some(lo) = min_mtime {
                if mtime_ns < lo {
                    return false;
                }
            }
            if let Some(hi) = max_mtime {
                if mtime_ns > hi {
                    return false;
                }
            }
            true
        };

        struct RowData {
            doc_id: String,
            title: String,
            heading_path: String,
            text: String,
        }

        let mut guard = self
            .read_conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(self.open_read_connection()?);
        }
        let conn = guard.as_ref().expect("read connection");

        let mut fts_by_doc: HashMap<String, (usize, f64, RowData)> = HashMap::new();
        let mut fts_order: Vec<String> = Vec::new();
        if !fts_query.is_empty() {
            let mut stmt = conn.prepare_cached(
                "SELECT c.doc_id, c.title, c.heading_path, c.text,
                        -bm25(chunks_fts, 2.5, 1.75, 1.0) AS score,
                        f.ext, f.mtime_ns
                 FROM chunks_fts
                 JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                 JOIN files_inventory f ON f.rel_path = c.doc_id
                 WHERE chunks_fts MATCH ?1
                 ORDER BY score DESC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![fts_query, (pool_k * 2) as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                ))
            })?;
            for row in rows {
                let (doc_id, title, heading_path, text, score, ext, mtime_ns) = row?;
                if !matches_meta(&ext, mtime_ns) {
                    continue;
                }
                if !fts_by_doc.contains_key(&doc_id) {
                    let rank = fts_by_doc.len() + 1;
                    fts_order.push(doc_id.clone());
                    fts_by_doc.insert(
                        doc_id.clone(),
                        (
                            rank,
                            score,
                            RowData {
                                doc_id,
                                title,
                                heading_path,
                                text,
                            },
                        ),
                    );
                    if fts_by_doc.len() >= pool_k {
                        break;
                    }
                }
            }
        }

        let mut fast_path = false;
        if !fts_order.is_empty() && !q_tokens.is_empty() {
            let (_, top1_score, ref top1_row) = fts_by_doc[&fts_order[0]];
            let hay = format!(
                "{} {} {} {}",
                top1_row.doc_id, top1_row.title, top1_row.heading_path, top1_row.text
            );
            let hay_toks: HashSet<String> = fts_token_re()
                .find_iter(&hay)
                .map(|m| m.as_str().to_ascii_lowercase())
                .collect();
            let matched = q_tokens
                .iter()
                .filter(|t| hay_toks.contains(&t.to_ascii_lowercase()))
                .count();
            let cov = (matched as f64) / (q_tokens.len() as f64);
            let margin = if fts_order.len() > 1 {
                let second_score = fts_by_doc[&fts_order[1]].1;
                top1_score / second_score.max(1e-6)
            } else {
                99.0
            };
            if cov >= 0.65 && top1_score >= 6.0 && margin >= 1.35 {
                fast_path = true;
            }
        }

        let mut vec_by_doc: HashMap<String, (usize, RowData)> = HashMap::new();
        if !fast_path && !query.query.trim().is_empty() {
            let q_vec = self.embedder.encode_query_int8(&query.query);
            if !is_zero_vector(&q_vec) {
                let mut stmt = conn.prepare_cached(
                    "SELECT v.distance, c.doc_id, c.title, c.heading_path, c.text, f.ext, f.mtime_ns
                     FROM chunks_vec v
                     JOIN chunks c ON c.chunk_id = v.chunk_id
                     JOIN files_inventory f ON f.rel_path = c.doc_id
                     WHERE v.embedding MATCH vec_int8(?1) AND k = ?2
                     ORDER BY v.distance ASC",
                )?;
                let rows = stmt.query_map(params![int8_to_bytes(&q_vec), pool_k as i64], |r| {
                    Ok((
                        r.get::<_, Option<f64>>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, i64>(6)?,
                    ))
                })?;
                let max_vec_dist = if self.embedder.is_neural_semantic() {
                    0.48
                } else {
                    0.85
                };
                for row in rows {
                    let (dist_opt, doc_id, title, heading_path, text, ext, mtime_ns) = row?;
                    let Some(dist) = dist_opt else {
                        continue;
                    };
                    if dist > max_vec_dist || !matches_meta(&ext, mtime_ns) {
                        continue;
                    }
                    if !vec_by_doc.contains_key(&doc_id) {
                        let rank = vec_by_doc.len() + 1;
                        vec_by_doc.insert(
                            doc_id.clone(),
                            (
                                rank,
                                RowData {
                                    doc_id,
                                    title,
                                    heading_path,
                                    text,
                                },
                            ),
                        );
                    }
                }
            }
        }
        drop(guard);

        let mut all_docs: HashSet<String> = HashSet::new();
        all_docs.extend(fts_by_doc.keys().cloned());
        all_docs.extend(vec_by_doc.keys().cloned());

        let rrf_k = self.rrf_config.rrf.k;
        let fts_w = self.rrf_config.rrf.fts_weight;
        let vec_w = self.rrf_config.rrf.vec_weight;

        let mut scored: Vec<SearchHit> = Vec::with_capacity(all_docs.len());
        for doc_id in all_docs {
            let f_entry = fts_by_doc.get(&doc_id);
            let v_entry = vec_by_doc.get(&doc_id);
            let mut rrf = 0.0f64;
            if let Some((rank, _, _)) = f_entry {
                rrf += fts_w / (rrf_k + *rank as f64);
            }
            if let Some((rank, _)) = v_entry {
                rrf += vec_w / (rrf_k + *rank as f64);
            }
            let chosen = match (f_entry, v_entry) {
                (Some((_, _, row)), _) => row,
                (None, Some((_, row))) => row,
                (None, None) => continue,
            };
            let snippet = build_centered_snippet(&chosen.text, &q_tokens, 220);
            scored.push(SearchHit {
                rel_path: chosen.doc_id.clone(),
                title: chosen.title.clone(),
                heading_path: chosen.heading_path.clone(),
                snippet,
                score: (rrf * 1_000_000.0).round() / 1_000_000.0,
                fts_rank: f_entry.map(|(r, _, _)| *r),
                vec_rank: v_entry.map(|(r, _)| *r),
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        scored.truncate(top_k);

        Ok(SearchResponse {
            query: query.query.clone(),
            hits: scored,
            fast_path_used: fast_path,
            embedder_mode: self.embedder.mode().to_string(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn list_indexed_documents(
        &self,
        subpath: &str,
    ) -> Result<Vec<IndexedDocumentText>, IndexError> {
        let (norm, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let prefix = if norm == "." {
            String::new()
        } else {
            format!("{norm}/")
        };
        let conn = self.open_read_connection()?;
        let mut inv_stmt = conn.prepare(
            "SELECT f.rel_path, f.content_hash, COALESCE(o.word_boxes_json, '')
             FROM files_inventory f
             LEFT JOIN ocr_cache o ON o.blake3_hash = f.blake3 AND o.page_index = 0
             WHERE f.is_excluded = 0
             ORDER BY f.rel_path ASC",
        )?;
        let inv_rows: Vec<(String, String, String)> = inv_stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut chunk_stmt = conn.prepare(
            "SELECT doc_id, text FROM chunks ORDER BY doc_id ASC, chunk_index ASC",
        )?;
        let mut text_by_doc: HashMap<String, Vec<String>> = HashMap::new();
        let chunk_iter = chunk_stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for row in chunk_iter {
            let (doc_id, txt) = row?;
            text_by_doc.entry(doc_id).or_default().push(txt);
        }

        let mut out = Vec::new();
        for (rel, content_hash, boxes_json) in inv_rows {
            if !prefix.is_empty() && rel != norm && !rel.starts_with(&prefix) {
                continue;
            }
            let text = text_by_doc
                .remove(&rel)
                .map(|parts| parts.join("\n"))
                .unwrap_or_default();
            let ocr_boxes: Vec<OcrWordBox> = if boxes_json.is_empty() {
                Vec::new()
            } else {
                serde_json::from_str(&boxes_json).unwrap_or_default()
            };
            out.push(IndexedDocumentText {
                rel_path: rel,
                content_hash,
                text,
                ocr_boxes,
            });
        }
        Ok(out)
    }

    pub fn get_indexed_document(
        &self,
        rel_path: &str,
    ) -> Result<Option<IndexedDocumentText>, IndexError> {
        let (norm, _) = safe_resolve_under_root(&self.root, rel_path, ResolveOptions::default())?;
        let conn = self.open_read_connection()?;
        let row: Option<(String, String)> = conn
            .query_row(
                "SELECT f.content_hash, COALESCE(o.word_boxes_json, '')
                 FROM files_inventory f
                 LEFT JOIN ocr_cache o ON o.blake3_hash = f.blake3 AND o.page_index = 0
                 WHERE f.rel_path = ?1",
                params![norm],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()?;
        let Some((content_hash, boxes_json)) = row else {
            return Ok(None);
        };
        let mut chunk_stmt =
            conn.prepare("SELECT text FROM chunks WHERE doc_id = ?1 ORDER BY chunk_index ASC")?;
        let parts: Vec<String> = chunk_stmt
            .query_map(params![norm], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        let text = parts.join("\n");
        let ocr_boxes: Vec<OcrWordBox> = if boxes_json.is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(&boxes_json).unwrap_or_default()
        };
        Ok(Some(IndexedDocumentText {
            rel_path: norm,
            content_hash,
            text,
            ocr_boxes,
        }))
    }

    pub fn load_dedup_items(&self, subpath: &str) -> Result<Vec<DedupItem>, IndexError> {
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let conn = self.open_read_connection()?;
        let mut items = Vec::new();

        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<DedupItem> {
            let rel_path: String = r.get(0)?;
            let size_bytes = r.get::<_, i64>(1)? as u64;
            let sha256: String = r.get(2)?;
            let content_hash: String = r.get(3)?;
            let mh_opt: Option<Vec<u8>> = r.get(6)?;
            let sketch = if let Some(minhash_u32) = mh_opt {
                Some(dedup::CachedSketch {
                    content_hash: content_hash.clone(),
                    normalized_hash: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                    word_count: r.get::<_, Option<i64>>(5)?.unwrap_or(0) as usize,
                    minhash_u32,
                    anchors: dedup::deserialize_anchors(
                        &r.get::<_, Option<String>>(7)?.unwrap_or_default(),
                    ),
                    normalized_text: r.get::<_, Option<String>>(8)?.unwrap_or_default(),
                })
            } else {
                None
            };
            Ok(DedupItem {
                rel_path,
                size_bytes,
                sha256,
                content_hash,
                sketch,
            })
        };

        let is_system_metadata_file = |rel: &str| -> bool {
            let base = Path::new(rel)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            base.is_empty()
                || base == "desktop.ini"
                || base == "thumbs.db"
                || base == ".ds_store"
                || base.starts_with("~$")
                || base.ends_with(".lnk")
        };

        if norm_sub == "." {
            let mut stmt = conn.prepare(
                "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash,
                        s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text
                 FROM files_inventory f
                 LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash
                 WHERE f.is_excluded = 0 AND f.sha256 != ''
                 ORDER BY f.rel_path",
            )?;
            for row in stmt.query_map([], map_row)? {
                let it = row?;
                if !is_system_metadata_file(&it.rel_path) {
                    items.push(it);
                }
            }
        } else {
            let prefix = format!("{norm_sub}/%");
            let mut stmt = conn.prepare(
                "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash,
                        s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text
                 FROM files_inventory f
                 LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash
                 WHERE f.is_excluded = 0 AND f.sha256 != '' AND (f.rel_path = ?1 OR f.rel_path LIKE ?2)
                 ORDER BY f.rel_path",
            )?;
            for row in stmt.query_map(params![norm_sub, prefix], map_row)? {
                let it = row?;
                if !is_system_metadata_file(&it.rel_path) {
                    items.push(it);
                }
            }
        }
        drop(conn);
        Ok(items)
    }

    pub fn find_duplicates(&self, subpath: &str) -> Result<DedupReport, IndexError> {
        let items = self.load_dedup_items(subpath)?;
        Ok(dedup::detect_duplicates(&items, &self.dedup_rules))
    }

    pub fn list_inventory_paths(&self, subpath: &str) -> Result<Vec<String>, IndexError> {
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let conn = self.open_read_connection()?;
        let paths = if norm_sub == "." {
            let mut stmt =
                conn.prepare("SELECT rel_path FROM files_inventory ORDER BY rel_path")?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        } else {
            let prefix = format!("{norm_sub}/%");
            let mut stmt = conn.prepare(
                "SELECT rel_path FROM files_inventory
                 WHERE rel_path = ?1 OR rel_path LIKE ?2 ORDER BY rel_path",
            )?;
            let rows = stmt
                .query_map(params![norm_sub, prefix], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        };
        drop(conn);
        Ok(paths)
    }

    pub fn list_active_inventory_entries(
        &self,
        subpath: &str,
    ) -> Result<Vec<InventoryEntry>, IndexError> {
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let conn = self.open_read_connection()?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<InventoryEntry> {
            Ok(InventoryEntry {
                rel_path: r.get(0)?,
                ext: r.get(1)?,
                size_bytes: r.get::<_, i64>(2)?.max(0) as u64,
                mtime_ns: r.get(3)?,
                content_hash: r.get(4)?,
            })
        };
        let mut out = Vec::new();
        if norm_sub == "." {
            let mut stmt = conn.prepare(
                "SELECT rel_path, ext, size_bytes, mtime_ns, content_hash
                 FROM files_inventory
                 WHERE is_excluded = 0
                 ORDER BY rel_path ASC",
            )?;
            for row in stmt.query_map([], map_row)? {
                out.push(row?);
            }
        } else {
            let prefix = format!("{norm_sub}/%");
            let mut stmt = conn.prepare(
                "SELECT rel_path, ext, size_bytes, mtime_ns, content_hash
                 FROM files_inventory
                 WHERE is_excluded = 0 AND (rel_path = ?1 OR rel_path LIKE ?2)
                 ORDER BY rel_path ASC",
            )?;
            for row in stmt.query_map(params![norm_sub, prefix], map_row)? {
                out.push(row?);
            }
        }
        drop(conn);
        Ok(out)
    }

    pub fn list_scanned_files(
        &self,
        subpath: &str,
        filter: Option<&str>,
        offset: usize,
        limit: usize,
    ) -> Result<(usize, Vec<ScannedFileItemView>), IndexError> {
        let (norm_sub, _) = safe_resolve_under_root(
            &self.root,
            subpath,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let cap = limit.clamp(1, 10_000);
        let filter_norm = filter
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let prefix = if norm_sub == "." {
            None
        } else {
            Some(format!("{norm_sub}/"))
        };
        let conn = self.open_read_connection()?;
        let mut total = 0usize;
        let mut page = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT rel_path, ext, size_bytes, mtime_ns, is_text_indexed, ocr_applied, is_excluded
                 FROM files_inventory
                 ORDER BY is_text_indexed DESC, mtime_ns DESC, rel_path ASC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(ScannedFileItemView {
                    rel_path: r.get(0)?,
                    ext: r.get(1)?,
                    size_bytes: r.get::<_, i64>(2)?.max(0) as u64,
                    mtime_ns: r.get(3)?,
                    is_text_indexed: r.get::<_, i64>(4)? != 0,
                    ocr_applied: r.get::<_, i64>(5)? != 0,
                    is_excluded: r.get::<_, i64>(6)? != 0,
                })
            })?;
            for row in rows {
                let item = row?;
                if let Some(ref pfx) = prefix {
                    if item.rel_path != norm_sub && !item.rel_path.starts_with(pfx) {
                        continue;
                    }
                }
                if let Some(ref needle) = filter_norm {
                    if !item.rel_path.to_ascii_lowercase().contains(needle)
                        && !item.ext.to_ascii_lowercase().contains(needle)
                    {
                        continue;
                    }
                }
                if total >= offset && page.len() < cap {
                    page.push(item);
                }
                total += 1;
            }
        }
        drop(conn);
        Ok((total, page))
    }

    pub fn list_folder_children(
        &self,
        parent_rel_path: &str,
        include_excluded: bool,
    ) -> Result<(Vec<FolderChildDirView>, Vec<ScannedFileItemView>, usize), IndexError> {
        let (norm_parent, _) = safe_resolve_under_root(
            &self.root,
            parent_rel_path,
            ResolveOptions {
                allow_dot: true,
                allow_internal: false,
                allow_quarantine: false,
            },
        )?;
        let prefix = if norm_parent == "." {
            String::new()
        } else {
            format!("{norm_parent}/")
        };
        let upper = if prefix.is_empty() {
            String::new()
        } else {
            let mut u = prefix.clone();
            u.pop();
            u.push('0');
            u
        };

        let conn = self.open_read_connection()?;
        let mut dir_map: BTreeMap<String, (usize, u64, bool)> = BTreeMap::new();
        let mut direct_files: Vec<ScannedFileItemView> = Vec::new();
        let mut total_direct = 0usize;
        const DIRECT_FILE_CAP: usize = 600;

        {
            let sql = if prefix.is_empty() {
                "SELECT rel_path, ext, size_bytes, mtime_ns, is_text_indexed, ocr_applied, is_excluded
                 FROM files_inventory"
            } else {
                "SELECT rel_path, ext, size_bytes, mtime_ns, is_text_indexed, ocr_applied, is_excluded
                 FROM files_inventory
                 WHERE rel_path >= ?1 AND rel_path < ?2"
            };
            let mut stmt = conn.prepare(sql)?;
            let mut handle_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<()> {
                let is_excluded = r.get::<_, i64>(6)? != 0;
                if !include_excluded && is_excluded {
                    return Ok(());
                }
                let rel_path: String = r.get(0)?;
                let rest = if prefix.is_empty() {
                    rel_path.as_str()
                } else if let Some(stripped) = rel_path.strip_prefix(&prefix) {
                    stripped
                } else {
                    return Ok(());
                };
                if rest.is_empty() {
                    return Ok(());
                }
                let size_bytes = r.get::<_, i64>(2)?.max(0) as u64;
                if let Some((child_dir, _)) = rest.split_once('/') {
                    let child_rel = if prefix.is_empty() {
                        child_dir.to_string()
                    } else {
                        format!("{prefix}{child_dir}")
                    };
                    let entry = dir_map.entry(child_rel).or_insert((0, 0, true));
                    entry.0 += 1;
                    entry.1 = entry.1.saturating_add(size_bytes);
                    if !is_excluded {
                        entry.2 = false;
                    }
                } else {
                    total_direct += 1;
                    if direct_files.len() < DIRECT_FILE_CAP {
                        direct_files.push(ScannedFileItemView {
                            rel_path,
                            ext: r.get(1)?,
                            size_bytes,
                            mtime_ns: r.get(3)?,
                            is_text_indexed: r.get::<_, i64>(4)? != 0,
                            ocr_applied: r.get::<_, i64>(5)? != 0,
                            is_excluded,
                        });
                    }
                }
                Ok(())
            };

            if prefix.is_empty() {
                let mut rows = stmt.query([])?;
                while let Some(row) = rows.next()? {
                    handle_row(row)?;
                }
            } else {
                let mut rows = stmt.query(params![prefix, upper])?;
                while let Some(row) = rows.next()? {
                    handle_row(row)?;
                }
            }
        }
        drop(conn);

        let mut folders: Vec<FolderChildDirView> = dir_map
            .into_iter()
            .map(|(rel_path, (file_count, total_bytes, is_excluded))| {
                let name = rel_path
                    .rsplit_once('/')
                    .map(|(_, n)| n)
                    .unwrap_or(&rel_path)
                    .to_string();
                FolderChildDirView {
                    rel_path,
                    name,
                    file_count,
                    total_bytes,
                    is_excluded,
                }
            })
            .collect();
        folders.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        direct_files.sort_by(|a, b| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()));
        Ok((folders, direct_files, total_direct))
    }

    pub fn get_file_inventory_meta(
        &self,
        rel_path: &str,
    ) -> Result<Option<(u64, i64, bool, bool)>, IndexError> {
        let (norm, _) = safe_resolve_under_root(&self.root, rel_path, ResolveOptions::default())?;
        let conn = self.open_read_connection()?;
        let row = conn
            .query_row(
                "SELECT size_bytes, mtime_ns, is_text_indexed, ocr_applied
                 FROM files_inventory
                 WHERE rel_path = ?1",
                params![norm],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?.max(0) as u64,
                        r.get::<_, i64>(1)?,
                        r.get::<_, i64>(2)? != 0,
                        r.get::<_, i64>(3)? != 0,
                    ))
                },
            )
            .optional()?;
        drop(conn);
        Ok(row)
    }

    pub fn load_or_extract_media_headers(
        &self,
        entries: &[InventoryEntry],
        photo_album_dirs: &HashSet<String>,
        max_year: i32,
    ) -> Result<Vec<MediaHeaderMeta>, IndexError> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.open_connection()?;
        let mut cached_map: HashMap<String, MediaHeaderMeta> = HashMap::new();
        {
            let mut stmt = conn.prepare(
                "SELECT rel_path, size_bytes, mtime_ns, capture_epoch_sec, iso_date, date_source,
                        camera_make, camera_model, width, height, media_kind
                 FROM media_metadata",
            )?;
            let rows = stmt.query_map([], |r| {
                let rel_path: String = r.get(0)?;
                let ext = Path::new(&rel_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(normalize_ext)
                    .unwrap_or_default();
                Ok(MediaHeaderMeta {
                    rel_path,
                    ext,
                    size_bytes: r.get::<_, i64>(1)?.max(0) as u64,
                    mtime_ns: r.get(2)?,
                    capture_epoch_sec: r.get(3)?,
                    iso_date: r.get(4)?,
                    date_source: r.get(5)?,
                    camera_make: r.get(6)?,
                    camera_model: r.get(7)?,
                    width: r.get::<_, i64>(8)?.max(0) as u32,
                    height: r.get::<_, i64>(9)?.max(0) as u32,
                    media_kind: r.get(10)?,
                })
            })?;
            for row in rows {
                let m = row?;
                cached_map.insert(m.rel_path.clone(), m);
            }
        }

        let mut reader = MediaHeaderReader::new();
        let mut out = Vec::with_capacity(entries.len());
        let mut fresh: Vec<MediaHeaderMeta> = Vec::new();
        for e in entries {
            let in_album = e
                .rel_path
                .rsplit_once('/')
                .map(|(p, _)| photo_album_dirs.contains(&p.to_ascii_lowercase()))
                .unwrap_or(false);
            if let Some(hit) = cached_map.get(&e.rel_path) {
                let stale_date = hit
                    .iso_date
                    .as_deref()
                    .map(|iso| is_bogus_media_date(iso, &hit.date_source))
                    .unwrap_or(false);
                if hit.size_bytes == e.size_bytes && hit.mtime_ns == e.mtime_ns && !stale_date {
                    let mut cloned = hit.clone();
                    let updated_kind = classify_media_kind(
                        &cloned.rel_path,
                        &cloned.ext,
                        &cloned.camera_make,
                        &cloned.camera_model,
                        cloned.width,
                        cloned.height,
                        in_album,
                    );
                    if updated_kind != cloned.media_kind {
                        cloned.media_kind = updated_kind;
                        fresh.push(cloned.clone());
                    }
                    out.push(cloned);
                    continue;
                }
            }
            let abs = self.root.join(e.rel_path.replace('/', std::path::MAIN_SEPARATOR_STR));
            let meta = reader.read_header(&abs, &e.rel_path, e.size_bytes, e.mtime_ns, in_album, max_year);
            fresh.push(meta.clone());
            out.push(meta);
        }

        if !fresh.is_empty() {
            let now_iso = now_utc_iso();
            let tx = conn.transaction()?;
            for m in &fresh {
                tx.execute(
                    "INSERT OR REPLACE INTO media_metadata(
                        rel_path, size_bytes, mtime_ns, capture_epoch_sec, iso_date, date_source,
                        camera_make, camera_model, width, height, media_kind, updated_at
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                    params![
                        m.rel_path,
                        m.size_bytes as i64,
                        m.mtime_ns,
                        m.capture_epoch_sec,
                        m.iso_date,
                        m.date_source,
                        m.camera_make,
                        m.camera_model,
                        m.width as i64,
                        m.height as i64,
                        m.media_kind,
                        now_iso,
                    ],
                )?;
            }
            tx.commit()?;
        }
        Ok(out)
    }

    pub fn retrieve_command_candidates(
        &self,
        command: &str,
        max_files: usize,
        max_folders: usize,
    ) -> Result<CandidateSlots, IndexError> {
        let all_paths = self.list_inventory_paths(".")?;
        let protected_bundles = detect_protected_bundles(&all_paths);
        let cmd_lower = command.to_lowercase();
        let cmd_tokens: HashSet<String> = fts_token_re()
            .find_iter(command)
            .map(|m| m.as_str().to_lowercase())
            .filter(|t| {
                t.chars().count() >= 2
                    && !FTS_STOPWORDS.contains(&t.as_str())
                    && !CMD_EXTRA_STOPWORDS.contains(&t.as_str())
            })
            .collect();

        let mut folder_set: HashSet<String> = HashSet::new();
        let mut basename_to_paths: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for rel in &all_paths {
            if find_enclosing_bundle(rel, &protected_bundles).is_some() {
                continue;
            }
            let parts: Vec<&str> = rel.split('/').collect();
            for depth in 1..parts.len() {
                let fld = parts[..depth].join("/");
                if find_enclosing_bundle(&fld, &protected_bundles).is_none() {
                    folder_set.insert(fld);
                }
            }
            if let Some(base) = parts.last() {
                basename_to_paths
                    .entry(base.to_lowercase())
                    .or_default()
                    .push(rel.clone());
            }
        }
        if let Ok(walk) = safe_walk_files(&self.root, ".") {
            for f in walk.folders {
                if find_enclosing_bundle(&f, &protected_bundles).is_none() {
                    folder_set.insert(f);
                }
            }
        }

        let mut scored_folders: Vec<(i32, usize, String)> = folder_set
            .into_iter()
            .map(|fld| {
                let fl = fld.to_lowercase();
                let f_toks: HashSet<String> = fts_token_re()
                    .find_iter(&fl)
                    .map(|m| m.as_str().to_string())
                    .collect();
                let mut score = 0i32;
                if contains_word_boundary(&cmd_lower, &fl) {
                    score += 10;
                }
                let last_seg = fl.rsplit('/').next().unwrap_or(&fl);
                if contains_word_boundary(&cmd_lower, last_seg) {
                    score += 6;
                }
                score += (cmd_tokens.intersection(&f_toks).count() as i32) * 2;
                (-score, fld.matches('/').count(), fld)
            })
            .collect();
        scored_folders.sort();
        let folder_slots: Vec<(String, String)> = scored_folders
            .into_iter()
            .take(max_folders.min(8))
            .enumerate()
            .map(|(i, (_, _, fld))| (format!("D{i}"), fld))
            .collect();

        let mut scored_files: Vec<(i32, usize, String)> = all_paths
            .iter()
            .filter(|rel| {
                if find_enclosing_bundle(rel, &protected_bundles).is_some() {
                    return false;
                }
                let b = rel.rsplit('/').next().unwrap_or(rel).to_ascii_lowercase();
                !matches!(b.as_str(), "desktop.ini" | "thumbs.db" | ".ds_store")
            })
            .map(|rel| {
                let rl = rel.to_lowercase();
                let base = rl.rsplit('/').next().unwrap_or(&rl);
                let r_toks: HashSet<String> = fts_token_re()
                    .find_iter(&rl)
                    .map(|m| m.as_str().to_string())
                    .collect();
                let mut score = 0i32;
                if contains_word_boundary(&cmd_lower, &rl) {
                    score += 20;
                }
                if contains_word_boundary(&cmd_lower, base) {
                    score += 14;
                }
                score += (cmd_tokens.intersection(&r_toks).count() as i32) * 3;
                let prefix_hits = cmd_tokens
                    .iter()
                    .filter(|ct| {
                        ct.len() >= 4
                            && !r_toks.contains(*ct)
                            && r_toks
                                .iter()
                                .any(|rt| rt.len() >= 4 && (rt.starts_with(ct.as_str()) || ct.starts_with(rt.as_str())))
                    })
                    .count() as i32;
                score += prefix_hits * 2;
                (-score, rel.matches('/').count(), rel.clone())
            })
            .collect();
        scored_files.sort();
        let top_scored: Vec<(i32, String, String)> = scored_files
            .into_iter()
            .take(max_files.min(12))
            .enumerate()
            .map(|(i, (neg_score, _, rel))| (-neg_score, format!("F{i}"), rel))
            .collect();
        let top_score = top_scored.first().map(|(sc, _, _)| *sc).unwrap_or(0);
        let file_slots: Vec<(String, String)> = top_scored
            .iter()
            .map(|(_, id, rel)| (id.clone(), rel.clone()))
            .collect();

        let batch_or_search = is_batch_or_search_command(&cmd_lower);
        let ambiguous_slots: Vec<String> = if batch_or_search {
            Vec::new()
        } else {
            top_scored
                .iter()
                .filter_map(|(sc, id, rel)| {
                    if *sc <= 0 || *sc < top_score {
                        return None;
                    }
                    let rl = rel.to_lowercase();
                    let (parent, base) = match rl.rsplit_once('/') {
                        Some((p, b)) => (p, b),
                        None => ("", rl.as_str()),
                    };
                    let dup_count = basename_to_paths
                        .get(base)
                        .map(|v| v.len())
                        .unwrap_or(0);
                    let parent_mentioned = !parent.is_empty()
                        && (contains_word_boundary(&cmd_lower, parent)
                            || parent
                                .rsplit('/')
                                .next()
                                .map(|seg| seg.len() >= 3 && contains_word_boundary(&cmd_lower, seg))
                                .unwrap_or(false));
                    if dup_count > 1 && !parent_mentioned {
                        Some(id.clone())
                    } else {
                        None
                    }
                })
                .collect()
        };

        Ok(CandidateSlots {
            file_slots,
            folder_slots,
            basename_to_paths,
            ambiguous_slots,
            all_file_count: all_paths.len(),
        })
    }

    pub fn search_inventory_metadata(
        &self,
        query: &str,
        ext: Option<&str>,
        date_from: Option<&str>,
        date_to: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>, IndexError> {
        let conn = self.open_read_connection()?;
        let mut stmt = conn.prepare(
            "SELECT rel_path, ext, size_bytes, mtime_ns, content_hash
             FROM files_inventory
             ORDER BY rel_path ASC",
        )?;
        let entries: Vec<InventoryEntry> = stmt
            .query_map([], |r| {
                Ok(InventoryEntry {
                    rel_path: r.get(0)?,
                    ext: r.get(1)?,
                    size_bytes: r.get::<_, i64>(2)?.max(0) as u64,
                    mtime_ns: r.get(3)?,
                    content_hash: r.get(4)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);
        drop(conn);
        let ext_filter = ext
            .map(|e| normalize_ext(e))
            .filter(|e| !e.is_empty());
        let from_ns = date_from.and_then(|d| iso_date_to_epoch_ns(d, false));
        let to_ns = date_to.and_then(|d| iso_date_to_epoch_ns(d, true));
        let q_tokens: Vec<String> = fts_token_re()
            .find_iter(query)
            .map(|m| m.as_str().to_lowercase())
            .filter(|t| {
                t.chars().count() >= 2
                    && !FTS_STOPWORDS.contains(&t.as_str())
                    && !CMD_EXTRA_STOPWORDS.contains(&t.as_str())
            })
            .collect();
        let ext_words: &[&str] = &[
            "pdf", "pdfs", "docx", "doc", "docs", "xlsx", "pptx", "txt", "md", "csv", "jpg",
            "jpgs", "jpeg", "png", "pngs", "mp4", "mov", "mp3", "zip", "zips", "exe", "msi",
            "arw", "cr2", "cr3", "nef", "dng",
        ];
        let name_tokens: Vec<&String> = q_tokens
            .iter()
            .filter(|t| !ext_words.contains(&t.as_str()))
            .collect();

        let mut scored: Vec<(i32, String)> = Vec::new();
        for e in entries {
            let skip_dir = e.rel_path.split('/').any(|seg| {
                matches!(
                    seg.to_ascii_lowercase().as_str(),
                    ".git" | "node_modules" | "target" | ".venv" | "__pycache__" | ".sbup" | ".sbup_quarantine"
                )
            });
            if skip_dir {
                continue;
            }
            let clean_ext = normalize_ext(&e.ext);
            if let Some(ref want_ext) = ext_filter {
                let matches_ext = clean_ext == *want_ext
                    || (want_ext == "jpg" && clean_ext == "jpeg")
                    || (want_ext == "jpeg" && clean_ext == "jpg");
                if !matches_ext {
                    continue;
                }
            }
            if let Some(lo) = from_ns {
                if e.mtime_ns < lo {
                    continue;
                }
            }
            if let Some(hi) = to_ns {
                if e.mtime_ns > hi {
                    continue;
                }
            }
            if name_tokens.is_empty() {
                if ext_filter.is_some() || from_ns.is_some() || to_ns.is_some() {
                    scored.push((-1, e.rel_path));
                }
                continue;
            }
            let rl = e.rel_path.to_lowercase();
            let hits = name_tokens
                .iter()
                .filter(|tok| {
                    let s = tok.as_str();
                    rl.contains(s)
                        || (s.len() >= 4 && s.ends_with('s') && rl.contains(&s[..s.len() - 1]))
                })
                .count() as i32;
            if hits > 0 {
                scored.push((-hits, e.rel_path));
            }
        }
        scored.sort();
        Ok(scored
            .into_iter()
            .take(limit.max(1))
            .map(|(_, rel)| rel)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_scan_oov_search_and_template_invoice_dedup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        fs::create_dir_all(root.join("Finance")).expect("finance");
        fs::create_dir_all(root.join("Inbox_Messy")).expect("inbox");

        fs::write(
            root.join("Finance/roster.txt"),
            "Officer Roster\nPresident: Lance Rivera\nTreasurer: Maya Santos\n",
        )
        .expect("roster");

        let inv_a = "COMMERCIAL INVOICE STATEMENT\n\
                     Vendor: Northstar Paper Co\n\
                     Invoice Number: INV-1041\n\
                     Invoice Date: 2025-02-11\n\
                     Bill To: Regional Operations Procurement Office\n\
                     Line Item: Quarterly office supply replenishment and pallet delivery service\n\
                     Amount Due: $1,245.00\n\
                     Remit payment within thirty calendar days to the accounts receivable desk.\n";
        let inv_b = "COMMERCIAL INVOICE STATEMENT\n\
                     Vendor: Helios Supply Group\n\
                     Invoice Number: INV-2089\n\
                     Invoice Date: 2025-06-27\n\
                     Bill To: Regional Operations Procurement Office\n\
                     Line Item: Quarterly office supply replenishment and pallet delivery service\n\
                     Amount Due: $8,910.00\n\
                     Remit payment within thirty calendar days to the accounts receivable desk.\n";
        fs::write(root.join("Finance/Invoice_Northstar_1041.txt"), inv_a).expect("inv_a");
        fs::write(root.join("Finance/Invoice_Helios_2089.txt"), inv_b).expect("inv_b");

        let contract = "MASTER VENDOR SERVICE AGREEMENT\n\
                        Effective Date: 2024-11-05\n\
                        Party A: Meridian Office Systems Corp\n\
                        Party B: Pacific Regional Warehouse Group\n\
                        Clause 1: Monthly equipment calibration and preventative maintenance shall be completed within five business days of each scheduled audit milestone across facility zones A and B.\n\
                        Clause 2: Invoice disputes must be logged in writing within fourteen calendar days with supporting inspection tickets and signed dock manifests.\n\
                        Clause 3: Annual renewal requires written confirmation from procurement leadership.\n";
        fs::write(root.join("Finance/Vendor_Contract.txt"), contract).expect("contract");
        fs::write(
            root.join("Inbox_Messy/Vendor_Contract_fwd.txt"),
            format!(
                "Message-ID: <abc-99@corp.local>\nMIME-Version: 1.0\n-----Original Message-----\nFrom: Procurement Desk\nSubject: Fwd: Contract\n\n{contract}"
            ),
        )
        .expect("fwd");

        let store = IndexStore::open(root, IndexLocation::InsideRoot, None).expect("open");
        let cold = store.refresh_index(".").expect("cold");
        assert_eq!(cold.total_files, 5);
        assert_eq!(cold.indexed_new_or_changed, 5);

        let warm = store.refresh_index(".").expect("warm");
        assert_eq!(warm.indexed_new_or_changed, 0);
        assert_eq!(warm.unchanged_skipped, 5);

        let hit = store
            .search_files(&SearchQuery {
                query: "lance".to_string(),
                date_from: None,
                date_to: None,
                ext: None,
                top_k: 5,
            })
            .expect("search lance");
        assert_eq!(hit.hits.len(), 1);
        assert_eq!(hit.hits[0].rel_path, "Finance/roster.txt");
        assert!(hit.hits[0].snippet.contains("Lance"));

        let miss = store
            .search_files(&SearchQuery {
                query: "zxqvnonexistentperson".to_string(),
                date_from: None,
                date_to: None,
                ext: None,
                top_k: 5,
            })
            .expect("search miss");
        assert!(miss.hits.is_empty());

        let dedup = store.find_duplicates(".").expect("dedup");
        assert!(dedup.template_siblings_blocked >= 1);
        assert_eq!(dedup.clusters.len(), 1);
        assert_eq!(dedup.clusters[0].primary_path, "Finance/Vendor_Contract.txt");
        assert_eq!(
            dedup.clusters[0].duplicate_paths,
            vec!["Inbox_Messy/Vendor_Contract_fwd.txt".to_string()]
        );
    }
}
