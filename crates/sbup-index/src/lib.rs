pub mod dedup;
pub mod embedder;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use sbup_api::{SearchHitView, SearchQuery};
use sbup_contracts::{
    DedupRules, EMBEDDED_DEDUP_RULES_JSON, EMBEDDED_RRF_CONFIG_JSON, EMBEDDED_SCHEMA_SQL,
    RrfConfig,
};
use sbup_extract::{chunk_document, extract_document, is_extractable_extension};
use sbup_ntfs::{
    INTERNAL_STATE_DIR, NtfsGuardError, ResolveOptions, canonicalize_root, compute_file_hashes,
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
    "inside", "rename", "tag", "open", "summarize", "undo",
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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexLocation {
    InsideRoot,
    CustomDb(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanMetrics {
    pub total_files: usize,
    pub indexed_new_or_changed: usize,
    pub unchanged_skipped: usize,
    pub removed_files: usize,
    pub skipped_lock_files: usize,
    pub skipped_reparse_points: usize,
    pub skipped_unsafe_names: usize,
    pub elapsed_ms: f64,
    pub db_size_kb: f64,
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
    pub all_file_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedDocumentText {
    pub rel_path: String,
    pub content_hash: String,
    pub text: String,
}

fn fts_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]+").expect("fts_token_re"))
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
    embedder: CompactVectorEmbedder,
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
        register_sqlite_vec();
        let canon_root = canonicalize_root(root)?;
        let db_path = match location {
            IndexLocation::InsideRoot => canon_root.join(INTERNAL_STATE_DIR).join("sbup_state.db"),
            IndexLocation::CustomDb(p) => p,
        };
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let embedder = CompactVectorEmbedder::from_svd_dir(svd_dir);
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

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn embedder_mode(&self) -> &str {
        self.embedder.mode()
    }

    pub fn open_connection(&self) -> Result<Connection, IndexError> {
        register_sqlite_vec();
        let conn = Connection::open(&self.db_path)?;
        conn.busy_timeout(Duration::from_secs(15))?;
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA temp_store = MEMORY;")?;
        Ok(conn)
    }

    pub fn open_read_connection(&self) -> Result<Connection, IndexError> {
        register_sqlite_vec();
        let conn = Connection::open_with_flags(
            &self.db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(Duration::from_secs(15))?;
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

    pub fn refresh_index(&self, subpath: &str) -> Result<ScanMetrics, IndexError> {
        let t0 = Instant::now();
        self.close_read_connection();
        let walk = safe_walk_files(&self.root, subpath)?;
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
        let mut existing: HashMap<String, (u64, i64)> = HashMap::new();
        {
            if norm_sub == "." {
                let mut stmt = conn
                    .prepare("SELECT rel_path, size_bytes, mtime_ns FROM files_inventory")?;
                let rows = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u64,
                        r.get::<_, i64>(2)?,
                    ))
                })?;
                for row in rows {
                    let (rel, sz, mt) = row?;
                    existing.insert(rel, (sz, mt));
                }
            } else {
                let prefix = format!("{norm_sub}/%");
                let mut stmt = conn.prepare(
                    "SELECT rel_path, size_bytes, mtime_ns FROM files_inventory
                     WHERE rel_path = ?1 OR rel_path LIKE ?2",
                )?;
                let rows = stmt.query_map(params![norm_sub, prefix], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)? as u64,
                        r.get::<_, i64>(2)?,
                    ))
                })?;
                for row in rows {
                    let (rel, sz, mt) = row?;
                    existing.insert(rel, (sz, mt));
                }
            }
        }

        let mut existing_sketches: HashSet<String> = {
            let mut stmt = conn.prepare("SELECT content_hash FROM dedup_sketches")?;
            let set = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<Result<HashSet<_>, _>>()?;
            set
        };

        let tx = conn.transaction()?;
        let mut seen_paths: HashSet<String> = HashSet::with_capacity(walk.entries.len());
        let mut unchanged = 0usize;
        let mut changed = 0usize;

        for entry in &walk.entries {
            seen_paths.insert(entry.rel_path.clone());
            if let Some(&(prev_size, prev_mtime)) = existing.get(&entry.rel_path) {
                if prev_size == entry.size_bytes && prev_mtime == entry.mtime_ns {
                    unchanged += 1;
                    continue;
                }
            }
            changed += 1;
            let hashes = compute_file_hashes(&entry.abs_path)?;
            let mut is_text = 0i64;
            let mut content_hash = hashes.blake3[..32].to_string();
            Self::delete_document_rows(&tx, &entry.rel_path)?;

            if is_extractable_extension(&entry.ext) {
                if let Ok(doc) = extract_document(&entry.abs_path, &entry.rel_path) {
                    content_hash = doc.content_hash.clone();
                    if !doc.cleaned_text.is_empty() {
                        is_text = 1;
                        tx.execute(
                            "INSERT OR REPLACE INTO documents(
                                doc_id, source_path, source_type, title, raw_bytes, clean_bytes, content_hash, updated_at
                             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                            params![
                                entry.rel_path,
                                entry.rel_path,
                                doc.source_type,
                                doc.title,
                                doc.raw_bytes as i64,
                                doc.clean_bytes as i64,
                                doc.content_hash,
                                now_iso,
                            ],
                        )?;
                        let chunks = chunk_document(&entry.rel_path, &doc.title, &doc.cleaned_text);
                        for ch in chunks {
                            let passage = format!("{}\n{}\n{}", ch.title, ch.heading_path, ch.text);
                            let vec = self.embedder.encode_int8(&passage);
                            tx.execute(
                                "INSERT INTO chunks(doc_id, chunk_index, title, heading_path, text, char_count, token_count)
                                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                                params![
                                    ch.doc_id,
                                    ch.chunk_index as i64,
                                    ch.title,
                                    ch.heading_path,
                                    ch.text,
                                    ch.char_count as i64,
                                    (ch.char_count / 4).max(1) as i64,
                                ],
                            )?;
                            let chunk_id = tx.last_insert_rowid();
                            tx.execute(
                                "INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?1, vec_int8(?2))",
                                params![chunk_id, int8_to_bytes(&vec)],
                            )?;
                        }
                        if !existing_sketches.contains(&doc.content_hash) {
                            let sketch =
                                dedup::build_cached_sketch(&doc.content_hash, &doc.cleaned_text);
                            tx.execute(
                                "INSERT OR REPLACE INTO dedup_sketches(
                                    content_hash, normalized_hash, word_count, minhash_u32, anchors_json, normalized_text
                                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                                params![
                                    sketch.content_hash,
                                    sketch.normalized_hash,
                                    sketch.word_count as i64,
                                    sketch.minhash_u32,
                                    dedup::serialize_anchors(&sketch.anchors),
                                    sketch.normalized_text,
                                ],
                            )?;
                            existing_sketches.insert(doc.content_hash);
                        }
                    }
                }
            }

            tx.execute(
                "INSERT OR REPLACE INTO files_inventory(
                    volume_serial, mft_file_id, parent_file_id, rel_path, size_bytes, mtime_ns,
                    blake3, sha256, content_hash, ext, is_reparse_point, is_excluded,
                    is_text_indexed, ocr_applied, indexed_at
                 ) VALUES (0, 0, 0, ?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, 0, ?8, 0, ?9)",
                params![
                    entry.rel_path,
                    entry.size_bytes as i64,
                    entry.mtime_ns,
                    hashes.blake3,
                    hashes.sha256,
                    content_hash,
                    entry.ext,
                    is_text,
                    now_iso,
                ],
            )?;
        }

        let mut removed = 0usize;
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
        drop(conn);

        let db_size_kb = fs::metadata(&self.db_path)
            .map(|m| (m.len() as f64) / 1024.0)
            .unwrap_or(0.0);

        Ok(ScanMetrics {
            total_files: walk.entries.len(),
            indexed_new_or_changed: changed,
            unchanged_skipped: unchanged,
            removed_files: removed,
            skipped_lock_files: walk.skipped_lock_files,
            skipped_reparse_points: walk.skipped_reparse_points,
            skipped_unsafe_names: walk.skipped_unsafe_names,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            db_size_kb,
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
        let min_mtime = query
            .date_from
            .as_deref()
            .and_then(|d| iso_date_to_epoch_ns(d, false));
        let max_mtime = query
            .date_to
            .as_deref()
            .and_then(|d| iso_date_to_epoch_ns(d, true));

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
            let q_vec = self.embedder.encode_int8(&query.query);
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
                for row in rows {
                    let (dist_opt, doc_id, title, heading_path, text, ext, mtime_ns) = row?;
                    let Some(dist) = dist_opt else {
                        continue;
                    };
                    if dist > 0.85 || !matches_meta(&ext, mtime_ns) {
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
            "SELECT rel_path, content_hash FROM files_inventory ORDER BY rel_path ASC",
        )?;
        let inv_rows: Vec<(String, String)> = inv_stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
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
        for (rel, content_hash) in inv_rows {
            if !prefix.is_empty() && rel != norm && !rel.starts_with(&prefix) {
                continue;
            }
            let text = text_by_doc
                .remove(&rel)
                .map(|parts| parts.join("\n"))
                .unwrap_or_default();
            out.push(IndexedDocumentText {
                rel_path: rel,
                content_hash,
                text,
            });
        }
        Ok(out)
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

        if norm_sub == "." {
            let mut stmt = conn.prepare(
                "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash,
                        s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text
                 FROM files_inventory f
                 LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash
                 ORDER BY f.rel_path",
            )?;
            for row in stmt.query_map([], map_row)? {
                items.push(row?);
            }
        } else {
            let prefix = format!("{norm_sub}/%");
            let mut stmt = conn.prepare(
                "SELECT f.rel_path, f.size_bytes, f.sha256, f.content_hash,
                        s.normalized_hash, s.word_count, s.minhash_u32, s.anchors_json, s.normalized_text
                 FROM files_inventory f
                 LEFT JOIN dedup_sketches s ON s.content_hash = f.content_hash
                 WHERE f.rel_path = ?1 OR f.rel_path LIKE ?2
                 ORDER BY f.rel_path",
            )?;
            for row in stmt.query_map(params![norm_sub, prefix], map_row)? {
                items.push(row?);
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

    pub fn retrieve_command_candidates(
        &self,
        command: &str,
        max_files: usize,
        max_folders: usize,
    ) -> Result<CandidateSlots, IndexError> {
        let all_paths = self.list_inventory_paths(".")?;
        let cmd_lower = command.to_lowercase();
        let cmd_tokens: HashSet<String> = fts_token_re()
            .find_iter(command)
            .map(|m| m.as_str().to_ascii_lowercase())
            .filter(|t| {
                t.len() >= 2
                    && !FTS_STOPWORDS.contains(&t.as_str())
                    && !CMD_EXTRA_STOPWORDS.contains(&t.as_str())
            })
            .collect();

        let mut folder_set: HashSet<String> = HashSet::new();
        let mut basename_to_paths: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for rel in &all_paths {
            let parts: Vec<&str> = rel.split('/').collect();
            for depth in 1..parts.len() {
                folder_set.insert(parts[..depth].join("/"));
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
                folder_set.insert(f);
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
                if cmd_lower.contains(&fl) {
                    score += 10;
                }
                let last_seg = fl.rsplit('/').next().unwrap_or(&fl);
                if cmd_lower.contains(last_seg) {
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
            .map(|rel| {
                let rl = rel.to_lowercase();
                let base = rl.rsplit('/').next().unwrap_or(&rl);
                let r_toks: HashSet<String> = fts_token_re()
                    .find_iter(&rl)
                    .map(|m| m.as_str().to_string())
                    .collect();
                let mut score = 0i32;
                if cmd_lower.contains(&rl) {
                    score += 20;
                }
                if cmd_lower.contains(base) {
                    score += 14;
                }
                score += (cmd_tokens.intersection(&r_toks).count() as i32) * 3;
                (-score, rel.matches('/').count(), rel.clone())
            })
            .collect();
        scored_files.sort();
        let file_slots: Vec<(String, String)> = scored_files
            .into_iter()
            .take(max_files.min(12))
            .enumerate()
            .map(|(i, (_, _, rel))| (format!("F{i}"), rel))
            .collect();

        Ok(CandidateSlots {
            file_slots,
            folder_slots,
            basename_to_paths,
            all_file_count: all_paths.len(),
        })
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
