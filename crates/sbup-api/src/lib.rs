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
            turbo_ntfs_enabled: true,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortModeDto {
    DocsOnly,
    Photos,
    NonDocs,
    All,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveFolderView {
    pub rel_path: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub excluded_files: usize,
    pub is_bundle: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortRowView {
    pub old_path: String,
    pub proposed_path: String,
    pub confidence: f32,
    pub source_label: String,
    pub needs_review: bool,
    pub review_reason: String,
    pub iso_date: Option<String>,
    pub base_category: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DedupClusterView {
    pub keep_path: String,
    pub duplicate_paths: Vec<String>,
    pub reason: String,
    pub similarity: f32,
    pub reclaimable_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalTxView {
    pub tx_id: String,
    pub manifest_id: String,
    pub timestamp: String,
    pub status: String,
    pub op_count: usize,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceStatusView {
    pub root: Option<String>,
    pub indexed_files: usize,
    pub db_size_bytes: u64,
    pub has_brain: bool,
    pub has_base_router: bool,
    #[serde(default)]
    pub embedder_mode: String,
    pub personal_folder_count: usize,
    pub turbo_helper_available: bool,
    pub use_app_data_db: bool,
    pub prefs: UiPrefs,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderChildDirView {
    pub rel_path: String,
    pub name: String,
    pub file_count: usize,
    pub total_bytes: u64,
    pub is_excluded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScannedFileItemView {
    pub rel_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub is_text_indexed: bool,
    pub ocr_applied: bool,
    pub is_excluded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilePreviewView {
    pub rel_path: String,
    pub abs_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub preview_kind: String,
    pub content: String,
    pub image_data_url: Option<String>,
    pub summary_sentences: Vec<String>,
    pub truncated: bool,
    pub total_chars: usize,
    pub ocr_applied: bool,
    pub is_text_indexed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaughtFolderView {
    pub rel_path: String,
    pub description: String,
    pub files_learned: usize,
    pub extensions: Vec<String>,
    pub sample_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FolderAccuracyView {
    pub folder: String,
    pub description: String,
    pub taught: bool,
    pub total_files: usize,
    pub correct_files: usize,
    pub accuracy_pct: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortAccuracyMismatchView {
    pub rel_path: String,
    pub actual_folder: String,
    pub predicted_folder: String,
    pub confidence: f32,
    pub source_label: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortAccuracyReportView {
    pub evaluated_files: usize,
    pub correct_files: usize,
    pub confident_files: usize,
    pub confident_correct: usize,
    pub review_files: usize,
    pub overall_accuracy_pct: f32,
    pub confident_accuracy_pct: f32,
    pub coverage_pct: f32,
    pub avg_confidence_pct: f32,
    pub per_folder: Vec<FolderAccuracyView>,
    pub mismatches: Vec<SortAccuracyMismatchView>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResetMemoryScope {
    LearnedFoldersOnly,
    AllMemory,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EngineCommand {
    OpenWorkspace {
        root: String,
        use_app_data_db: bool,
        use_turbo_ntfs: bool,
    },
    GetWorkspaceStatus,
    FastScanRoot { root: String, use_turbo_ntfs: bool },
    ScanRoot { root: String, use_turbo_ntfs: bool },
    GetDriveMap { subpath: String, use_turbo_ntfs: bool },
    ListScannedFiles {
        subpath: String,
        filter: Option<String>,
        offset: usize,
        limit: usize,
    },
    ListFolderChildren {
        parent_rel_path: String,
        include_excluded: bool,
    },
    PreviewFile { rel_path: String, max_chars: usize },
    Search(SearchQuery),
    ParseCommand { text: String },
    ExecuteCommandPreview { text: String },
    ProposeSort { subpath: String },
    RunExtendedSort {
        subpath: String,
        mode: SortModeDto,
        keep_original_names: bool,
        top_level_only: bool,
        group_events: bool,
        event_gap_hours: u32,
        split_raw: bool,
        by_camera: bool,
    },
    ProposeDedup { subpath: String },
    ScanDuplicates { subpath: String },
    SummarizeFile { rel_path: String },
    TrainPersonalFolders { root: String },
    TeachFolder { folder_rel_path: String, description: String },
    ForgetFolder { folder_rel_path: String },
    ListTaughtFolders,
    CheckSortAccuracy { subpath: String },
    ResetMemory { scope: ResetMemoryScope },
    RecordFeedback { rel_path: String, chosen_folder: String },
    ApplyManifest { manifest_id: String, expected_sha256: String },
    UndoTransaction { tx_id: String },
    ListJournal { limit: usize },
    OpenFile { rel_path: String },
    RevealInExplorer { rel_path: String },
    UpdatePrefs(UiPrefs),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EngineEvent {
    WorkspaceStatus(WorkspaceStatusView),
    ScanProgress { files_seen: usize, mode: String, elapsed_ms: f64 },
    DriveMapReady {
        scan_mode: String,
        total_files: usize,
        total_bytes: u64,
        excluded_files: usize,
        excluded_bytes: u64,
        doc_files: usize,
        folders: Vec<DriveFolderView>,
        elapsed_ms: f64,
        fallback_note: Option<String>,
    },
    SearchResults { query: String, hits: Vec<SearchHitView>, elapsed_ms: f64 },
    CommandParsed {
        plan: ActionPlanV2,
        confidence: f32,
        #[serde(default)]
        resolved_path: Option<String>,
        manifest: Option<DryRunManifestV2>,
    },
    CommandPreviewReady {
        plan: ActionPlanV2,
        confidence: f32,
        backend: String,
        parse_ms: f64,
        resolved_path: Option<String>,
        manifest: Option<DryRunManifestV2>,
        search_hits: Vec<SearchHitView>,
        summary_sentences: Vec<String>,
        dedup_clusters: Option<usize>,
        undo_tx_id: Option<String>,
        note: Option<String>,
        disambiguation_files: Vec<String>,
        disambiguation_folders: Vec<String>,
    },
    SortPreview { decisions: Vec<RoutePlanV2>, manifest: Option<DryRunManifestV2> },
    ExtendedSortPreview {
        rows: Vec<SortRowView>,
        manifest: Option<DryRunManifestV2>,
        auto_routed_count: usize,
        personal_routed_count: usize,
        review_count: usize,
        unchanged_in_place_count: usize,
        protected_bundle_count: usize,
        protected_bundle_files: usize,
    },
    DedupPreviewReady {
        clusters: Vec<DedupClusterView>,
        template_siblings_blocked: usize,
        reclaimable_bytes: u64,
        manifest: Option<DryRunManifestV2>,
    },
    FileSummary { rel_path: String, sentences: Vec<String> },
    ScannedFilesList {
        subpath: String,
        total_count: usize,
        files: Vec<ScannedFileItemView>,
    },
    FolderChildrenReady {
        parent_rel_path: String,
        folders: Vec<FolderChildDirView>,
        files: Vec<ScannedFileItemView>,
        total_files_in_dir: usize,
    },
    FilePreviewReady(FilePreviewView),
    ManifestApplied { tx_id: String, op_count: usize, elapsed_ms: f64 },
    TransactionUndone { tx_id: String, restored_count: usize, elapsed_ms: f64 },
    PersonalTrainerReady { folder_count: usize, file_count: usize, elapsed_ms: f64 },
    FolderTaught { folder: TaughtFolderView, total_taught: usize, elapsed_ms: f64 },
    TaughtFoldersList { folders: Vec<TaughtFolderView> },
    SortAccuracyReady(SortAccuracyReportView),
    MemoryReset { scope: ResetMemoryScope, cleared_folders: usize, cleared_files: usize },
    JournalHistory { entries: Vec<JournalTxView> },
    FileOpened { rel_path: String, revealed: bool },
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
    fn default_prefs_start_in_turbo_ntfs_mode() {
        let prefs = UiPrefs::default();
        assert!(prefs.turbo_ntfs_enabled);
        assert!(prefs.ocr_enabled);
        assert_eq!(prefs.max_worker_threads, 4);
        assert_eq!(prefs.max_ram_mb, 600);
    }
}
