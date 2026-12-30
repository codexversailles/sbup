use std::path::Path;

use sbup_contracts::{ActionPlanV2, DryRunManifestV2, RoutePlanV2};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("scanner error: {0}")]
    Scanner(String),
    #[error("ocr error: {0}")]
    Ocr(String),
    #[error("extractor error: {0}")]
    Extractor(String),
    #[error("engine error: {0}")]
    Engine(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiPrefs {
    pub turbo_ntfs_enabled: bool,
    pub ocr_enabled: bool,
    pub max_worker_threads: usize,
    pub max_ram_mb: u32,
    pub review_confidence_threshold_pct: u8,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            turbo_ntfs_enabled: false,
            ocr_enabled: true,
            max_worker_threads: 4,
            max_ram_mb: 600,
            review_confidence_threshold_pct: 70,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileMetaEntry {
    pub volume_serial: u64,
    pub mft_file_id: u64,
    pub parent_file_id: u64,
    pub rel_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub is_reparse_point: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrWordBox {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrPageResult {
    pub text: String,
    pub boxes: Vec<OcrWordBox>,
    pub lang: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchQuery {
    pub query: String,
    pub date_from: Option<String>,
    pub date_to: Option<String>,
    pub ext: Option<String>,
    pub top_k: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHitView {
    pub rel_path: String,
    pub title: String,
    pub heading_path: String,
    pub snippet: String,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EngineCommand {
    ScanRoot { root: String, use_turbo_ntfs: bool },
    Search(SearchQuery),
    ParseCommand { text: String },
    ProposeSort { subpath: String },
    ProposeDedup { subpath: String },
    SummarizeFile { rel_path: String },
    TrainPersonalFolders { root: String },
    RecordFeedback { rel_path: String, chosen_folder: String },
    ApplyManifest { manifest_id: String, expected_sha256: String },
    UndoTransaction { tx_id: String },
    UpdatePrefs(UiPrefs),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EngineEvent {
    ScanProgress { files_seen: usize, mode: String, elapsed_ms: f64 },
    SearchResults { query: String, hits: Vec<SearchHitView>, elapsed_ms: f64 },
    CommandParsed {
        plan: ActionPlanV2,
        confidence: f32,
        #[serde(default)]
        resolved_path: Option<String>,
        manifest: Option<DryRunManifestV2>,
    },
    SortPreview { decisions: Vec<RoutePlanV2>, manifest: Option<DryRunManifestV2> },
    FileSummary { rel_path: String, sentences: Vec<String> },
    ManifestApplied { tx_id: String, op_count: usize, elapsed_ms: f64 },
    TransactionUndone { tx_id: String, restored_count: usize, elapsed_ms: f64 },
    PersonalTrainerReady { folder_count: usize, file_count: usize, elapsed_ms: f64 },
    Error(String),
}

pub trait DriveScanner: Send + Sync {
    fn mode_name(&self) -> &'static str;
    fn scan_metadata(&self, root: &Path) -> Result<Vec<FileMetaEntry>, ApiError>;
}

pub trait OcrProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;
    fn recognize_rgba8(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<OcrPageResult, ApiError>;
}

pub trait DocumentExtractor: Send + Sync {
    fn supports_extension(&self, ext: &str) -> bool;
    fn extract_text(&self, path: &Path) -> Result<String, ApiError>;
}

#[cfg(test)]
mod tests {
    use super::UiPrefs;

    #[test]
    fn default_prefs_start_in_no_admin_mode() {
        let prefs = UiPrefs::default();
        assert!(!prefs.turbo_ntfs_enabled);
        assert!(prefs.ocr_enabled);
        assert_eq!(prefs.max_worker_threads, 4);
        assert_eq!(prefs.max_ram_mb, 600);
    }
}
