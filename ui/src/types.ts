export type SortModeDto = 'docs_only' | 'photos' | 'non_docs' | 'all';

export type ResetMemoryScope = 'learned_folders_only' | 'all_memory';

export interface UiPrefs {
  turbo_ntfs_enabled: boolean;
  ocr_enabled: boolean;
  max_worker_threads: number;
  max_ram_mb: number;
  review_confidence_threshold_pct: number;
}

export interface WorkspaceStatusView {
  root: string | null;
  indexed_files: number;
  db_size_bytes: number;
  has_brain: boolean;
  has_base_router: boolean;
  embedder_mode?: string;
  personal_folder_count: number;
  turbo_helper_available: boolean;
  use_app_data_db: boolean;
  prefs: UiPrefs;
}

export interface SearchHitView {
  rel_path: string;
  title: string;
  heading_path: string;
  snippet: string;
  score: number;
}

export interface PlannedOperationV2 {
  op: 'MOVE' | 'RENAME' | 'QUARANTINE' | 'TAG';
  old_rel_path: string;
  new_rel_path: string;
  tag_value?: string | null;
  size_bytes: number;
  reason: string;
  confidence: number;
}

export interface DryRunManifestV2 {
  schema_version: string;
  manifest_id: string;
  manifest_sha256: string;
  kind: string;
  status: string;
  created_at: string;
  operations: PlannedOperationV2[];
}

export interface DriveFolderView {
  rel_path: string;
  file_count: number;
  total_bytes: number;
  excluded_files: number;
  is_bundle: boolean;
}

export interface SortRowView {
  old_path: string;
  proposed_path: string;
  confidence: number;
  source_label: string;
  needs_review: boolean;
  review_reason: string;
  iso_date?: string | null;
  base_category: string;
}

export interface DedupClusterView {
  keep_path: string;
  duplicate_paths: string[];
  reason: string;
  similarity: number;
  reclaimable_bytes: number;
}

export interface JournalTxView {
  tx_id: string;
  manifest_id: string;
  timestamp: string;
  status: string;
  op_count: number;
  summary: string;
}

export interface CommandPreviewState {
  plan: Record<string, unknown>;
  confidence: number;
  backend: string;
  parse_ms: number;
  resolved_path: string | null;
  manifest: DryRunManifestV2 | null;
  search_hits: SearchHitView[];
  summary_sentences: string[];
  dedup_clusters: number | null;
  undo_tx_id: string | null;
  note: string | null;
  disambiguation_files: string[];
  disambiguation_folders: string[];
}

export interface ExtendedSortState {
  rows: SortRowView[];
  manifest: DryRunManifestV2 | null;
  auto_routed_count: number;
  personal_routed_count: number;
  review_count: number;
  unchanged_in_place_count: number;
  protected_bundle_count: number;
  protected_bundle_files: number;
}

export interface DedupPreviewState {
  clusters: DedupClusterView[];
  template_siblings_blocked: number;
  reclaimable_bytes: number;
  manifest: DryRunManifestV2 | null;
}

export interface DriveMapState {
  scan_mode: string;
  total_files: number;
  total_bytes: number;
  excluded_files: number;
  excluded_bytes: number;
  doc_files: number;
  folders: DriveFolderView[];
  elapsed_ms: number;
  fallback_note: string | null;
}

export interface FolderChildDirView {
  rel_path: string;
  name: string;
  file_count: number;
  total_bytes: number;
  is_excluded: boolean;
}

export interface ScannedFileItemView {
  rel_path: string;
  ext: string;
  size_bytes: number;
  mtime_ns: number;
  is_text_indexed: boolean;
  ocr_applied: boolean;
  is_excluded: boolean;
}

export interface FilePreviewView {
  rel_path: string;
  abs_path: string;
  ext: string;
  size_bytes: number;
  mtime_ns: number;
  preview_kind: 'text' | 'document' | 'ocr' | 'image' | 'binary' | string;
  content: string;
  image_data_url: string | null;
  summary_sentences: string[];
  truncated: boolean;
  total_chars: number;
  ocr_applied: boolean;
  is_text_indexed: boolean;
}

export interface TaughtFolderView {
  rel_path: string;
  description: string;
  files_learned: number;
  extensions: string[];
  sample_files: string[];
}

export interface FolderAccuracyView {
  folder: string;
  description: string;
  taught: boolean;
  total_files: number;
  correct_files: number;
  accuracy_pct: number;
}

export interface SortAccuracyMismatchView {
  rel_path: string;
  actual_folder: string;
  predicted_folder: string;
  confidence: number;
  source_label: string;
}

export interface SortAccuracyReportView {
  evaluated_files: number;
  correct_files: number;
  confident_files: number;
  confident_correct: number;
  review_files: number;
  overall_accuracy_pct: number;
  confident_accuracy_pct: number;
  coverage_pct: number;
  avg_confidence_pct: number;
  per_folder: FolderAccuracyView[];
  mismatches: SortAccuracyMismatchView[];
  elapsed_ms: number;
}

export interface RustErrorLogEntry {
  id: number;
  timestamp_ms: number;
  source: string;
  command: string;
  message: string;
}

export type EngineCommand =
  | { OpenWorkspace: { root: string; use_app_data_db: boolean; use_turbo_ntfs: boolean } }
  | 'GetWorkspaceStatus'
  | { FastScanRoot: { root: string; use_turbo_ntfs: boolean } }
  | { ScanRoot: { root: string; use_turbo_ntfs: boolean } }
  | { GetDriveMap: { subpath: string; use_turbo_ntfs: boolean } }
  | { ListScannedFiles: { subpath: string; filter: string | null; offset: number; limit: number } }
  | { ListFolderChildren: { parent_rel_path: string; include_excluded: boolean } }
  | { PreviewFile: { rel_path: string; max_chars: number } }
  | { Search: { query: string; date_from: string | null; date_to: string | null; ext: string | null; top_k: number } }
  | { ExecuteCommandPreview: { text: string } }
  | {
      RunExtendedSort: {
        subpath: string;
        mode: SortModeDto;
        keep_original_names: boolean;
        top_level_only: boolean;
        group_events: boolean;
        event_gap_hours: number;
        split_raw: boolean;
        by_camera: boolean;
      };
    }
  | { ScanDuplicates: { subpath: string } }
  | { SummarizeFile: { rel_path: string } }
  | { TrainPersonalFolders: { root: string } }
  | { TeachFolder: { folder_rel_path: string; description: string } }
  | { ForgetFolder: { folder_rel_path: string } }
  | 'ListTaughtFolders'
  | { CheckSortAccuracy: { subpath: string } }
  | { ResetMemory: { scope: ResetMemoryScope } }
  | { RecordFeedback: { rel_path: string; chosen_folder: string } }
  | { ApplyManifest: { manifest_id: string; expected_sha256: string } }
  | { UndoTransaction: { tx_id: string } }
  | { ListJournal: { limit: number } }
  | { OpenFile: { rel_path: string } }
  | { RevealInExplorer: { rel_path: string } }
  | { UpdatePrefs: UiPrefs };

export type EngineEvent = Record<string, unknown>;
