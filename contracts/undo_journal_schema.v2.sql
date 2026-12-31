PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drive_volumes (
    volume_serial INTEGER PRIMARY KEY,
    root_path TEXT NOT NULL,
    usn_journal_id INTEGER NOT NULL DEFAULT 0,
    last_usn INTEGER NOT NULL DEFAULT 0,
    scan_mode TEXT NOT NULL CHECK(scan_mode IN ('win32_parallel', 'ntfs_mft_usn')),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files_inventory (
    volume_serial INTEGER NOT NULL DEFAULT 0,
    mft_file_id INTEGER NOT NULL DEFAULT 0,
    parent_file_id INTEGER NOT NULL DEFAULT 0,
    rel_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    blake3 TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    ext TEXT NOT NULL,
    is_reparse_point INTEGER NOT NULL DEFAULT 0,
    is_excluded INTEGER NOT NULL DEFAULT 0,
    is_text_indexed INTEGER NOT NULL DEFAULT 0,
    ocr_applied INTEGER NOT NULL DEFAULT 0,
    indexed_at TEXT NOT NULL,
    PRIMARY KEY (volume_serial, mft_file_id, rel_path)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_files_rel_path ON files_inventory(rel_path);
CREATE INDEX IF NOT EXISTS idx_files_parent ON files_inventory(volume_serial, parent_file_id);
CREATE INDEX IF NOT EXISTS idx_files_size ON files_inventory(size_bytes);
CREATE INDEX IF NOT EXISTS idx_files_blake3 ON files_inventory(blake3);
CREATE INDEX IF NOT EXISTS idx_files_content_hash ON files_inventory(content_hash);
CREATE INDEX IF NOT EXISTS idx_files_ext_mtime ON files_inventory(ext, mtime_ns);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    source_type TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_bytes INTEGER NOT NULL,
    clean_bytes INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    summary_cache TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    title,
    heading_path,
    text,
    content='chunks',
    content_rowid='chunk_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, title, heading_path, text)
    VALUES (new.chunk_id, new.title, new.heading_path, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, heading_path, text)
    VALUES ('delete', old.chunk_id, old.title, old.heading_path, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, title, heading_path, text)
    VALUES ('delete', old.chunk_id, old.title, old.heading_path, old.text);
    INSERT INTO chunks_fts(rowid, title, heading_path, text)
    VALUES (new.chunk_id, new.title, new.heading_path, new.text);
END;

CREATE TABLE IF NOT EXISTS dedup_sketches (
    content_hash TEXT PRIMARY KEY,
    normalized_hash TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    minhash_u32 BLOB NOT NULL,
    anchors_json TEXT NOT NULL,
    normalized_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ocr_cache (
    blake3_hash TEXT NOT NULL,
    page_index INTEGER NOT NULL,
    ocr_text TEXT NOT NULL,
    word_boxes_json TEXT NOT NULL,
    lang TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (blake3_hash, page_index)
);

CREATE TABLE IF NOT EXISTS media_metadata (
    rel_path TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    capture_epoch_sec INTEGER,
    iso_date TEXT,
    date_source TEXT NOT NULL,
    camera_make TEXT NOT NULL DEFAULT '',
    camera_model TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    media_kind TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS file_tags (
    rel_path TEXT NOT NULL,
    tag TEXT NOT NULL,
    tx_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (rel_path, tag)
);

CREATE INDEX IF NOT EXISTS idx_file_tags_tag ON file_tags(tag);

CREATE TABLE IF NOT EXISTS routing_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    predicted_folder TEXT NOT NULL,
    chosen_folder TEXT NOT NULL,
    source TEXT NOT NULL CHECK(source IN ('review_queue', 'manual_override', 'undo_revert', 'teach_onboarding')),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_feedback_hash ON routing_feedback(content_hash);

CREATE TABLE IF NOT EXISTS manifests (
    manifest_id TEXT PRIMARY KEY,
    manifest_sha256 TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('command_move', 'find_and_move', 'batch_sort', 'dedup_quarantine', 'command_rename', 'command_tag')),
    root_canonical TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('PENDING', 'APPLIED', 'CANCELLED', 'FAILED', 'EXPIRED')),
    operations_json TEXT NOT NULL,
    op_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    applied_at TEXT,
    tx_id TEXT
);

CREATE TABLE IF NOT EXISTS undo_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_id TEXT NOT NULL,
    manifest_id TEXT NOT NULL,
    seq_no INTEGER NOT NULL,
    op TEXT NOT NULL CHECK(op IN ('MOVE', 'RENAME', 'QUARANTINE', 'TAG')),
    old_rel_path TEXT NOT NULL,
    new_rel_path TEXT NOT NULL,
    tag_value TEXT,
    sha256_before TEXT NOT NULL,
    sha256_after TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('COMMITTED', 'ROLLED_BACK')),
    timestamp TEXT NOT NULL,
    rolled_back_at TEXT
);

CREATE TABLE IF NOT EXISTS tx_created_dirs (
    tx_id TEXT NOT NULL,
    dir_rel_path TEXT NOT NULL,
    PRIMARY KEY (tx_id, dir_rel_path)
);

CREATE TABLE IF NOT EXISTS manifest_locks (
    manifest_id TEXT PRIMARY KEY,
    claimed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_undo_tx ON undo_journal(tx_id, seq_no);
