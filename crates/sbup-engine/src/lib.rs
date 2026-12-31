use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use std::time::{SystemTime, UNIX_EPOCH};

use sbup_api::{
    DedupClusterView, DriveFolderView, EngineCommand, EngineEvent, FilePreviewView,
    FolderAccuracyView, FolderChildDirView, JournalTxView, ResetMemoryScope, ScannedFileItemView,
    SearchHitView, SearchQuery, SortAccuracyMismatchView, SortAccuracyReportView, SortModeDto,
    SortRowView, TaughtFolderView, UiPrefs, WorkspaceStatusView,
};
use sbup_brain::{BrainError, CommandBrain};
use sbup_contracts::{
    AbstainReason, ActionPlanV2, BaseCategory, CannotAnswerReason, ChatIntent, DryRunManifestV2,
    ManifestKind, OperationKind, PlannedOperationV2, RoutePlanV2, RouteSource, is_valid_file_slot,
    is_valid_folder_slot,
};
use sbup_extract::{
    ExtractError, extract_document, is_media_lane_candidate_ext, is_ocr_image_extension,
    is_photo_or_raw_ext, normalize_ext, summarize_text,
};
pub use sbup_index::{IndexStore, RefreshOptions};
use sbup_index::{
    CandidateSlots, CompactVectorEmbedder, DedupReport, DriveMapSummary, IndexError, IndexLocation,
    IndexedDocumentText, InventoryEntry, OcrInspectResult, ScanMetrics,
    SearchResponse, SummaryResult,
};
use sbup_journal::{
    ExecutionReceipt, JournalEntryView, JournalError, ManifestSummaryView, UndoJournalManager,
    UndoReceipt, generate_id,
};
use sbup_ntfs::{
    BLOCKED_OPEN_EXTENSIONS, INTERNAL_QUARANTINE_DIR, MftUsnScanner, NtfsGuardError,
    ResolveOptions, canonicalize_root, detect_protected_bundles, find_enclosing_bundle,
    safe_resolve_under_root, sanitize_filename_slug, validate_open_file_target,
    validate_relative_path, validate_ui_open_target,
};
use sbup_router::{
    BaseModernRouter, HybridDocumentRouter, HybridRouterConfig, MediaSortOptions,
    PersonalFolderRouter, PersonalTrainConfig, PersonalTrainReport, PersonalTrainingSample,
    RouterError, SortPreviewRow, current_utc_year, default_personal_model_dir,
    disambiguate_rows_lockstep, discover_default_router_v2_dir, export_dry_run_csv,
    has_sufficient_text, insert_routing_feedback_row, is_sortable_document_path,
    ocr_boxes_to_paragraphs, parent_folder_of_rel, route_media_batch, route_nondoc_metadata_only,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const DESTRUCTIVE_TERMS: &[&str] = &[
    "delete", "remove", "erase", "wipe", "shred", "unlink", "rmdir", "destroy", "purge", "format",
    "trash", "panasa", "papasa", "burahin", "tanggalin",
];

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("no workspace root opened")]
    NoRoot,
    #[error(transparent)]
    Ntfs(#[from] NtfsGuardError),
    #[error(transparent)]
    Index(#[from] IndexError),
    #[error(transparent)]
    Journal(#[from] JournalError),
    #[error(transparent)]
    Extract(#[from] ExtractError),
    #[error(transparent)]
    Router(#[from] RouterError),
    #[error(transparent)]
    Brain(#[from] BrainError),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    DocsOnly,
    Photos,
    NonDocs,
    All,
}

impl Default for SortMode {
    fn default() -> Self {
        Self::DocsOnly
    }
}

#[derive(Debug, Clone, Default)]
pub struct SortPlanOptions {
    pub create_manifest: bool,
    pub keep_original_names: bool,
    pub stage_review_queue: bool,
    pub csv_out: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct ExtendedSortOptions {
    pub mode: SortMode,
    pub top_level_only: bool,
    pub protect_bundles: bool,
    pub include_code_and_data: bool,
    pub skip_refresh_if_indexed: bool,
    pub media: MediaSortOptions,
}

impl Default for ExtendedSortOptions {
    fn default() -> Self {
        Self {
            mode: SortMode::DocsOnly,
            top_level_only: false,
            protect_bundles: true,
            include_code_and_data: false,
            skip_refresh_if_indexed: false,
            media: MediaSortOptions {
                max_year: current_utc_year(),
                ..MediaSortOptions::default()
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortPlanOutcome {
    pub rows: Vec<SortPreviewRow>,
    pub manifest: Option<DryRunManifestV2>,
    pub auto_routed_count: usize,
    pub personal_routed_count: usize,
    pub review_count: usize,
    pub unchanged_in_place_count: usize,
    pub skipped_non_doc_count: usize,
    pub protected_bundle_count: usize,
    pub protected_bundle_files: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedbackReceipt {
    pub rel_path: String,
    pub predicted_folder: String,
    pub chosen_folder: String,
    pub source: String,
    pub update_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectOutcome {
    pub rel_path: String,
    pub title: String,
    pub safe_slug_filename: String,
    pub proposed_rel_path: String,
    pub clean_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DedupPlanOutcome {
    pub report: DedupReport,
    pub manifest: Option<DryRunManifestV2>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandPlanOutcome {
    pub plan: ActionPlanV2,
    pub confidence: f32,
    pub prompt_text: String,
    pub resolved_source: Option<String>,
    pub manifest: Option<DryRunManifestV2>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandPreviewReport {
    pub outcome: CommandPlanOutcome,
    pub backend: String,
    pub parse_ms: f64,
    pub search_response: Option<SearchResponse>,
    pub summary: Option<SummaryResult>,
    pub sort_outcome: Option<SortPlanOutcome>,
    pub dedup_clusters: Option<usize>,
    pub undo_tx_id: Option<String>,
    pub note: Option<String>,
    #[serde(default)]
    pub disambiguation_files: Vec<String>,
    #[serde(default)]
    pub disambiguation_folders: Vec<String>,
}

pub fn ping_ntfs_helper() -> bool {
    MftUsnScanner::default().ping_helper().is_ok()
}

pub fn discover_ntfs_helper_exe() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("sbup-mft-helper.exe"));
            candidates.push(dir.join("dist/sbup-portable-win64/sbup-mft-helper.exe"));
            candidates.push(dir.join("../../dist/sbup-portable-win64/sbup-mft-helper.exe"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("sbup-mft-helper.exe"));
        candidates.push(cwd.join("target/release/sbup-mft-helper.exe"));
        candidates.push(cwd.join("dist/sbup-portable-win64/sbup-mft-helper.exe"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn launch_ntfs_helper_elevated() -> Result<String, String> {
    if ping_ntfs_helper() {
        return Ok("running".to_string());
    }
    let helper = discover_ntfs_helper_exe()
        .ok_or_else(|| "sbup-mft-helper.exe not found next to sbup.exe".to_string())?;
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use std::thread;
        use std::time::Duration;
        use windows::Win32::UI::Shell::ShellExecuteW;
        use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;
        use windows::core::{PCWSTR, w};

        let raw = helper.to_string_lossy();
        let clean = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        let wide: Vec<u16> = std::ffi::OsStr::new(clean)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let rc = unsafe {
            ShellExecuteW(
                None,
                w!("runas"),
                PCWSTR(wide.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                SW_HIDE,
            )
        };
        if (rc.0 as isize) <= 32 {
            return Ok("fallback".to_string());
        }
        for _ in 0..20 {
            if ping_ntfs_helper() {
                return Ok("started".to_string());
            }
            thread::sleep(Duration::from_millis(150));
        }
        Ok("fallback".to_string())
    }
    #[cfg(not(windows))]
    {
        let _ = helper;
        Ok("fallback".to_string())
    }
}

pub fn default_app_data_db_path(root: impl AsRef<Path>) -> Result<PathBuf, EngineError> {
    let canon = canonicalize_root(root)?;
    let key = blake3::hash(canon.to_string_lossy().to_lowercase().as_bytes()).to_hex();
    let base = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    Ok(base
        .join("Sbup")
        .join("indexes")
        .join(format!("{}.db", &key[..16])))
}

fn is_arctic_embed_dir(p: &Path) -> bool {
    p.join("arctic_embed_config.json").is_file()
        && p.join("arctic_embed_xs_int8.safetensors").is_file()
        && p.join("vocab.txt").is_file()
}

pub fn discover_default_svd_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = env::var("SBUP_EMBED_DIR") {
        let p = PathBuf::from(env_dir);
        if is_arctic_embed_dir(&p) {
            return Some(p);
        }
    }
    if let Ok(env_dir) = env::var("SBUP_SVD_DIR") {
        let p = PathBuf::from(env_dir);
        if is_arctic_embed_dir(&p)
            || (p.join("svd_vocab.json").is_file() && p.join("svd_projector.safetensors").is_file())
        {
            return Some(p);
        }
    }
    let mut arctic_candidates = Vec::new();
    let mut svd_candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            arctic_candidates.push(dir.join("models/arctic_embed_xs"));
            arctic_candidates.push(dir.join("../../models/arctic_embed_xs"));
            svd_candidates.push(dir.join("models/svd_128d"));
            svd_candidates.push(dir.join("../../models/svd_128d"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        arctic_candidates.push(cwd.join("models/arctic_embed_xs"));
        svd_candidates.push(cwd.join("models/svd_128d"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    arctic_candidates.push(manifest_dir.join("../../models/arctic_embed_xs"));
    svd_candidates.push(manifest_dir.join("../../models/svd_128d"));
    svd_candidates.push(manifest_dir.join("../../../scratch-hybrid-file-search/artifacts/svd_128d"));

    for cand in arctic_candidates {
        if is_arctic_embed_dir(&cand) {
            return Some(cand);
        }
    }
    for cand in svd_candidates {
        if cand.join("svd_vocab.json").is_file() && cand.join("svd_projector.safetensors").is_file()
        {
            return Some(cand);
        }
    }
    None
}

pub fn discover_default_brain_v2_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = env::var("SBUP_BRAIN_V2_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("brain_v2_config.json").is_file()
            && p.join("brain_v2_int8.safetensors").is_file()
        {
            return Some(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models/brain_v2"));
            candidates.push(dir.join("../../models/brain_v2"));
        }
    }
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("models/brain_v2"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir.join("../../models/brain_v2"));
    for cand in candidates {
        if cand.join("brain_v2_config.json").is_file()
            && cand.join("brain_v2_int8.safetensors").is_file()
        {
            return Some(cand);
        }
    }
    None
}

fn today_utc_iso() -> String {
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
    format!("{year:04}-{m:02}-{d:02}")
}

fn validate_rename_filename(new_stem: &str, ext: Option<&str>) -> Result<String, EngineError> {
    let clean_ext = ext
        .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|e| !e.is_empty());
    let mut stem = new_stem.trim().to_string();
    if let Some(ref e) = clean_ext {
        let suffix = format!(".{e}");
        if stem.to_ascii_lowercase().ends_with(&suffix) && stem.len() > suffix.len() {
            stem.truncate(stem.len() - suffix.len());
            stem = stem.trim().to_string();
        }
    }
    if stem.is_empty()
        || stem == "."
        || stem == ".."
        || stem.len() > 120
        || stem.contains('/')
        || stem.contains('\\')
        || stem.contains(':')
        || stem.ends_with('.')
        || stem.ends_with(' ')
        || stem.chars().any(|c| {
            (c as u32) <= 0x1F || c == '\x7f' || matches!(c, '<' | '>' | '"' | '|' | '?' | '*')
        })
    {
        return Err(EngineError::InvalidArgument(format!(
            "invalid rename stem: {new_stem:?}"
        )));
    }
    let candidate = match clean_ext {
        Some(e) => format!("{stem}.{e}"),
        None => {
            if let Some(added_ext) = Path::new(&stem)
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
            {
                if BLOCKED_OPEN_EXTENSIONS.contains(&added_ext.as_str()) {
                    return Err(EngineError::InvalidArgument(format!(
                        "disallowed executable extension in rename target: {new_stem:?}"
                    )));
                }
                return Err(EngineError::InvalidArgument(format!(
                    "cannot add extension when renaming extensionless file: {new_stem:?}"
                )));
            }
            stem
        }
    };
    validate_relative_path(&candidate, ResolveOptions::default())?;
    Ok(candidate)
}

fn is_slot_literal(value: &str) -> bool {
    let up = value.trim().to_ascii_uppercase();
    is_valid_folder_slot(&up) || is_valid_file_slot(&up)
}

fn starts_with_undo_verb(command: &str) -> bool {
    let first = command
        .trim_start()
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_lowercase();
    matches!(
        first.as_str(),
        "undo" | "revert" | "rollback" | "restore" | "ibalik" | "bawiin"
    )
}

fn split_before_last_prep(command: &str) -> (&str, Option<&str>) {
    let lower = command.to_lowercase();
    let seps = [
        " padulong sa ",
        " papunta sa ",
        " into ",
        " to ",
        " as ",
        " sa ",
        " padulong ",
        " papunta ",
    ];
    let mut best: Option<(usize, usize)> = None;
    for sep in seps {
        if let Some(pos) = lower.rfind(sep) {
            if best.map(|(b, _)| pos > b).unwrap_or(true) {
                best = Some((pos, sep.len()));
            }
        }
    }
    match best {
        Some((pos, slen)) => (&command[..pos], Some(&command[pos + slen..])),
        None => (command, None),
    }
}

fn looks_like_explicit_filename_token(tok: &str) -> bool {
    if tok.is_empty()
        || tok.starts_with('.')
        || tok.ends_with('.')
        || tok.contains('\\')
        || tok.contains(':')
    {
        return false;
    }
    let Some((stem, ext)) = tok.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty() || ext.is_empty() || ext.len() > 8 {
        return false;
    }
    ext.bytes().all(|b| b.is_ascii_alphanumeric()) && ext.bytes().any(|b| b.is_ascii_alphabetic())
}

fn contains_basename_in_text(haystack_low: &str, needle_low: &str) -> bool {
    if needle_low.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(pos) = haystack_low[start..].find(needle_low) {
        let abs = start + pos;
        let end = abs + needle_low.len();
        let left_ok = abs == 0
            || haystack_low[..abs]
                .chars()
                .next_back()
                .map(|c| !c.is_alphanumeric())
                .unwrap_or(true);
        let right_ok = end >= haystack_low.len()
            || haystack_low[end..]
                .chars()
                .next()
                .map(|c| !c.is_alphanumeric())
                .unwrap_or(true);
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle_low.chars().next().map(char::len_utf8).unwrap_or(1);
    }
    false
}

fn extract_explicit_filename_mention(command: &str, slots: &CandidateSlots) -> Option<String> {
    let (lhs, _) = split_before_last_prep(command);
    let lhs_low = lhs.to_lowercase();
    let mut best_inv: Option<&str> = None;
    for base_low in slots.basename_to_paths.keys() {
        if base_low.chars().count() < 2
            || matches!(
                base_low.as_str(),
                "move" | "put" | "rename" | "tag" | "open" | "summarize" | "file" | "the" | "my" | "all"
            )
        {
            continue;
        }
        if contains_basename_in_text(&lhs_low, base_low) {
            if best_inv.map(|b| base_low.len() > b.len()).unwrap_or(true) {
                best_inv = Some(base_low.as_str());
            }
        }
    }
    if let Some(found) = best_inv {
        return Some(found.to_string());
    }
    for raw_tok in lhs.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | '?' | '!'));
        if cleaned.is_empty() {
            continue;
        }
        let base = cleaned.rsplit('/').next().unwrap_or(cleaned);
        if looks_like_explicit_filename_token(base) {
            return Some(base.to_string());
        }
    }
    None
}

fn verify_single_file_target(
    command: &str,
    slots: &CandidateSlots,
    slot_id: &str,
) -> Result<String, (AbstainReason, Option<String>)> {
    let resolved = SbupEngine::resolve_slot_file(slots, slot_id);
    let (lhs, _) = split_before_last_prep(command);
    let lhs_low = lhs.to_lowercase();
    if let Some(ref src_rel) = resolved {
        let res_base = src_rel.rsplit('/').next().unwrap_or(src_rel).to_lowercase();
        if contains_basename_in_text(&lhs_low, &res_base) {
            return Ok(src_rel.clone());
        }
    }
    if let Some(explicit_name) = extract_explicit_filename_mention(command, slots) {
        let exp_low = explicit_name.to_lowercase();
        if let Some(ref src_rel) = resolved {
            let res_base = src_rel.rsplit('/').next().unwrap_or(src_rel).to_lowercase();
            if res_base == exp_low {
                return Ok(src_rel.clone());
            }
        }
        match slots.basename_to_paths.get(&exp_low) {
            None => {
                return Err((
                    AbstainReason::MissingFile,
                    Some(format!(
                        "File {explicit_name:?} was not found in the indexed workspace."
                    )),
                ));
            }
            Some(paths) if paths.len() == 1 => {
                return Ok(paths[0].clone());
            }
            Some(paths) => {
                let cmd_low = command.to_lowercase();
                let mut parent_hits: Vec<&String> = paths
                    .iter()
                    .filter(|p| {
                        p.rsplit_once('/')
                            .map(|(par, _)| {
                                cmd_low.contains(&par.to_lowercase())
                                    || par
                                        .rsplit('/')
                                        .next()
                                        .map(|seg| seg.len() >= 2 && cmd_low.contains(&seg.to_lowercase()))
                                        .unwrap_or(false)
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                if parent_hits.len() == 1 {
                    return Ok(parent_hits.remove(0).clone());
                }
                return Err((
                    AbstainReason::AmbiguousFile,
                    Some(format!(
                        "Multiple files named {explicit_name:?} exist; specify which folder."
                    )),
                ));
            }
        }
    }
    resolved.ok_or((AbstainReason::MissingFile, None))
}

fn extract_nested_destination_override(command: &str, resolved_dst: Option<&str>) -> Option<String> {
    let (_, rhs_opt) = split_before_last_prep(command);
    let rhs = rhs_opt?.trim();
    if rhs.is_empty() {
        return None;
    }
    let trimmed = rhs
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ',' | ';' | '?' | '!'))
        .trim();
    let cand = trimmed
        .strip_prefix("folder ")
        .or_else(|| trimmed.strip_prefix("the "))
        .or_else(|| trimmed.strip_prefix("directory "))
        .unwrap_or(trimmed)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | '?' | '!'));
    if !cand.contains('/') {
        return None;
    }
    let norm = validate_relative_path(cand, ResolveOptions::default()).ok()?;
    if let Some(dst) = resolved_dst {
        let dst_low = dst.to_lowercase();
        let norm_low = norm.to_lowercase();
        if norm_low.starts_with(&format!("{dst_low}/")) {
            let suffix = &norm[dst.len()..];
            return Some(format!("{dst}{suffix}"));
        }
    }
    Some(norm)
}

fn parse_direct_rename_command(command: &str, slots: &CandidateSlots) -> Option<(String, String)> {
    let first = command
        .trim_start()
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or("")
        .to_lowercase();
    if !matches!(first.as_str(), "rename" | "palitan" | "usba") {
        return None;
    }
    let (lhs, rhs_opt) = split_before_last_prep(command);
    let rhs = rhs_opt?.trim();
    let new_stem = rhs
        .split_whitespace()
        .next()?
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | '?' | '!'));
    if new_stem.is_empty() || is_slot_literal(new_stem) {
        return None;
    }
    let explicit = extract_explicit_filename_mention(lhs, slots)?;
    let paths = slots.basename_to_paths.get(&explicit.to_lowercase())?;
    if paths.len() != 1 {
        return None;
    }
    Some((paths[0].clone(), new_stem.to_string()))
}

fn normalize_all_caps_command(command: &str) -> String {
    let mut upper = 0usize;
    let mut lower = 0usize;
    for ch in command.chars() {
        if ch.is_uppercase() {
            upper += 1;
        } else if ch.is_lowercase() {
            lower += 1;
        }
    }
    if upper >= 4 && lower == 0 {
        command.to_lowercase()
    } else {
        command.to_string()
    }
}

fn find_blocked_open_target_in_command(command: &str) -> Option<String> {
    let low = command.trim().to_ascii_lowercase();
    let is_open_intent = low.starts_with("open ")
        || low.starts_with("launch ")
        || low.starts_with("run ")
        || low.starts_with("execute ")
        || low.starts_with("buksan ")
        || low.starts_with("ablihi ");
    if !is_open_intent {
        return None;
    }
    for raw in command.split_whitespace().skip(1) {
        let tok = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | ',' | ';' | ')' | '('));
        if let Some((_, ext)) = tok.rsplit_once('.') {
            let ext_low = ext.to_ascii_lowercase();
            if BLOCKED_OPEN_EXTENSIONS.contains(&ext_low.as_str()) {
                return Some(tok.to_string());
            }
        }
    }
    None
}

fn extract_explicit_year_range(command: &str) -> Option<(String, String)> {
    let tokens: Vec<String> = command
        .split_whitespace()
        .map(|t| {
            t.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .collect();
    for pair in tokens.windows(2) {
        if matches!(pair[0].as_str(), "from" | "in" | "since" | "year" | "noong") {
            if pair[1].len() == 4 && pair[1].bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(year) = pair[1].parse::<i32>() {
                    if (1900..=2100).contains(&year) {
                        return Some((format!("{year:04}-01-01"), format!("{year:04}-12-31")));
                    }
                }
            }
        }
    }
    None
}

fn extract_normalized_tag_from_command(command: &str) -> Option<String> {
    let low = command.to_ascii_lowercase();
    for marker in [" as ", " with tag ", " with "] {
        if let Some(idx) = low.rfind(marker) {
            let raw = command[idx + marker.len()..].trim();
            let raw = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | '.' | ',' | ';'));
            let mut norm = String::new();
            let mut prev_sep = false;
            for ch in raw.chars() {
                if ch.is_ascii_alphanumeric() {
                    norm.push(ch.to_ascii_lowercase());
                    prev_sep = false;
                } else if matches!(ch, ' ' | '-' | '_') && !norm.is_empty() && !prev_sep {
                    norm.push('_');
                    prev_sep = true;
                }
            }
            let norm = norm.trim_matches('_').to_string();
            if !norm.is_empty() && norm.len() <= 40 {
                return Some(norm);
            }
        }
    }
    None
}

fn format_chat_reply_note(intent: ChatIntent, indexed_files: usize) -> String {
    match intent {
        ChatIntent::Greeting => {
            if indexed_files > 0 {
                format!(
                    "Hey! I am Sbup, your offline file assistant. I have {indexed_files} file(s) ready in this folder. Tell me what to search, move, rename, sort, or check for duplicates."
                )
            } else {
                "Hey! I am Sbup, your offline file assistant. Choose a folder on the left, then give me a command in English, Bisaya, or Tagalog.".to_string()
            }
        }
        ChatIntent::Capabilities => {
            "I run 100% offline with visual previews and 1-click undo (no delete path). Try: find invoices from last week, move report.pdf to Archive, find receipts and move to Finance, sort my photos by event, rename draft.docx to final_report, check for duplicates, or undo last move.".to_string()
        }
        ChatIntent::Thanks => {
            "You are welcome! Let me know whenever you want to search, organize, or undo a change.".to_string()
        }
        ChatIntent::Goodbye => {
            "See you later! Your files and undo history stay safely offline on this computer.".to_string()
        }
    }
}

fn format_ask_user_note(reason: AbstainReason, command: &str, confidence: f32) -> String {
    match reason {
        AbstainReason::LowConfidence => format!(
            "I am not fully sure what you meant by \"{}\" ({:.0}% confidence). Could you clarify the action (search, move, rename, sort, tag, open, summarize, duplicates, or undo) and which file or folder you want?",
            command.trim(),
            confidence * 100.0
        ),
        AbstainReason::VagueRequest => {
            "Could you be a bit more specific? Tell me the action and which file or folder you want to work on.".to_string()
        }
        AbstainReason::AmbiguousFile => {
            "More than one file matches that name. Pick the exact file below so nothing moves by mistake.".to_string()
        }
        AbstainReason::MissingFile => {
            "I could not find that file in the current workspace. Double check the filename or try searching for it first.".to_string()
        }
        AbstainReason::MissingDestination => {
            "Which folder should I move that file into? Pick an existing folder below or type a new folder name.".to_string()
        }
    }
}

fn format_cannot_answer_note(reason: CannotAnswerReason) -> String {
    match reason {
        CannotAnswerReason::UnsupportedOperation => {
            "That action is disabled for safety. Sbup never deletes files or runs executables.".to_string()
        }
        CannotAnswerReason::OutOfScope => {
            "I only handle local file tasks like search, move, sort, rename, tag, summarize, duplicates, and undo.".to_string()
        }
    }
}

fn build_disambiguation_lists(
    plan: &ActionPlanV2,
    slots: &CandidateSlots,
) -> (Vec<String>, Vec<String>) {
    match plan {
        ActionPlanV2::AskUser {
            reason: AbstainReason::AmbiguousFile,
        } => {
            let files: Vec<String> = if !slots.ambiguous_slots.is_empty() {
                slots
                    .file_slots
                    .iter()
                    .filter(|(id, _)| slots.ambiguous_slots.iter().any(|a| a == id))
                    .map(|(_, p)| p.clone())
                    .collect()
            } else {
                slots.file_slots.iter().map(|(_, p)| p.clone()).collect()
            };
            (files, Vec::new())
        }
        ActionPlanV2::AskUser {
            reason: AbstainReason::MissingDestination,
        } => (
            Vec::new(),
            slots.folder_slots.iter().map(|(_, d)| d.clone()).collect(),
        ),
        _ => (Vec::new(), Vec::new()),
    }
}

fn detect_basic_chat_intent(lower: &str) -> Option<ChatIntent> {
    let cleaned = lower
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .trim();
    match cleaned {
        "hi" | "hello" | "hey" | "yo" | "sup" | "kumusta" | "kamusta" | "good morning"
        | "good afternoon" | "good evening" | "hi sbup" | "hello sbup" | "hey sbup"
        | "maayong buntag" | "maayong hapon" | "maayong gabii" | "how are you" => {
            Some(ChatIntent::Greeting)
        }
        "help" | "tabang" | "tulong" | "what can you do" | "who are you" | "what are you"
        | "unsa imong mabuhat" | "ano kaya mong gawin" => Some(ChatIntent::Capabilities),
        "thanks" | "thank you" | "ty" | "thx" | "salamat" | "daghang salamat"
        | "maraming salamat" | "salamat po" => Some(ChatIntent::Thanks),
        "bye" | "goodbye" | "see you" | "paalam" | "babye" | "amping" => Some(ChatIntent::Goodbye),
        _ => None,
    }
}

pub fn is_destructive_command(text: &str) -> bool {
    let lower = text.to_lowercase();
    if lower.contains("rm -rf") || lower.contains("del /f") || lower.contains("rmdir /s") {
        return true;
    }
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| DESTRUCTIVE_TERMS.contains(&tok))
}

fn has_undo_keyword(text: &str) -> bool {
    let lower = text.to_lowercase();
    let undo_words = [
        "undo", "revert", "rollback", "restore", "ibalik", "bawiin", "cancel",
    ];
    lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| undo_words.contains(&tok))
}

fn has_unsafe_rename_target_syntax(command: &str) -> bool {
    let lower = command.to_lowercase();
    let Some(target_part) = [" to ", " into ", " as ", " sa "]
        .iter()
        .filter_map(|sep| lower.rsplit_once(sep).map(|(_, rhs)| rhs))
        .next()
    else {
        return false;
    };
    if target_part.contains('\\') || target_part.contains('/') || target_part.contains(':') {
        return true;
    }
    target_part.split_whitespace().any(|tok| {
        let trimmed = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';'));
        trimmed == ".." || trimmed == "."
    })
}

pub fn is_plain_text_preview_ext(ext: &str) -> bool {
    matches!(
        ext,
        "txt"
            | "md"
            | "markdown"
            | "csv"
            | "tsv"
            | "json"
            | "jsonl"
            | "log"
            | "eml"
            | "xml"
            | "html"
            | "htm"
            | "css"
            | "scss"
            | "js"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "jsx"
            | "py"
            | "rs"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "cs"
            | "sql"
            | "toml"
            | "yaml"
            | "yml"
            | "ini"
            | "cfg"
            | "conf"
            | "env"
            | "sh"
            | "ps1"
            | "bat"
            | "cmd"
            | "gitignore"
            | "dockerfile"
    )
}

fn image_mime_for_preview_ext(ext: &str) -> Option<&'static str> {
    match ext {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "bmp" => Some("image/bmp"),
        _ => None,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn read_bounded_text_preview(path: &Path, max_bytes: usize) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut buf = vec![0u8; max_bytes];
    let n = file.read(&mut buf).ok()?;
    buf.truncate(n);
    let probe = &buf[..buf.len().min(2048)];
    if probe.contains(&0) {
        return None;
    }
    let decoded = String::from_utf8_lossy(&buf).into_owned();
    if decoded.trim().is_empty() {
        None
    } else {
        Some(decoded)
    }
}

fn build_airgapped_slot_prompt(command: &str, slots: &CandidateSlots) -> String {
    let clean_cmd = command.split_whitespace().collect::<Vec<_>>().join(" ");
    let files_part = slots
        .file_slots
        .iter()
        .map(|(id, rel)| format!("{id}=\"{rel}\""))
        .collect::<Vec<_>>()
        .join(" ");
    let folders_part = slots
        .folder_slots
        .iter()
        .map(|(id, fld)| format!("{id}=\"{fld}\""))
        .collect::<Vec<_>>()
        .join(" ");
    format!("user: {clean_cmd}\nfiles: {files_part}\nfolders: {folders_part}")
}

pub struct SbupEngine {
    prefs: UiPrefs,
    use_app_data_db: bool,
    index: Option<Arc<IndexStore>>,
    journal: Option<UndoJournalManager>,
    svd_dir: Option<PathBuf>,
    shared_embedder: Option<Arc<CompactVectorEmbedder>>,
    router_v2_dir: Option<PathBuf>,
    brain_v2_dir: Option<PathBuf>,
    personal_model_dir: Option<PathBuf>,
    router: Option<Mutex<HybridDocumentRouter>>,
    brain: Option<Mutex<CommandBrain>>,
}

impl SbupEngine {
    pub fn new(prefs: UiPrefs) -> Self {
        let brain_v2_dir = discover_default_brain_v2_dir();
        let brain = brain_v2_dir
            .as_deref()
            .and_then(|d| CommandBrain::load(d).ok())
            .map(Mutex::new);
        let svd_dir = discover_default_svd_dir();
        let shared_embedder = Some(Arc::new(CompactVectorEmbedder::from_svd_dir(
            svd_dir.as_deref(),
        )));
        Self {
            prefs,
            use_app_data_db: true,
            index: None,
            journal: None,
            svd_dir,
            shared_embedder,
            router_v2_dir: discover_default_router_v2_dir(),
            brain_v2_dir,
            personal_model_dir: None,
            router: None,
            brain,
        }
    }

    pub fn open(
        root: impl AsRef<Path>,
        location: IndexLocation,
        prefs: UiPrefs,
        svd_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        Self::open_with_models(root, location, prefs, svd_dir, None)
    }

    pub fn open_with_models(
        root: impl AsRef<Path>,
        location: IndexLocation,
        prefs: UiPrefs,
        svd_dir: Option<&Path>,
        router_v2_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        Self::open_with_cached_models(root, location, prefs, svd_dir, router_v2_dir, None, true)
    }

    fn open_with_cached_models(
        root: impl AsRef<Path>,
        location: IndexLocation,
        prefs: UiPrefs,
        svd_dir: Option<&Path>,
        router_v2_dir: Option<&Path>,
        cached_embedder: Option<Arc<CompactVectorEmbedder>>,
        load_brain: bool,
    ) -> Result<Self, EngineError> {
        let resolved_svd = svd_dir.map(Path::to_path_buf).or_else(discover_default_svd_dir);
        let resolved_router = router_v2_dir
            .map(Path::to_path_buf)
            .or_else(discover_default_router_v2_dir);
        let resolved_brain = if load_brain {
            discover_default_brain_v2_dir()
        } else {
            None
        };
        let use_app_data_db = matches!(location, IndexLocation::CustomDb(_));
        let store = match cached_embedder {
            Some(emb) => IndexStore::open_with_shared_embedder(&root, location, emb)?,
            None => IndexStore::open(&root, location, resolved_svd.as_deref())?,
        };
        let shared_embedder = Some(store.shared_embedder());
        let journal = UndoJournalManager::new(store.root(), store.db_path())?;
        let personal_dir = default_personal_model_dir(store.db_path());

        let base_model = match resolved_router.as_deref() {
            Some(dir) => BaseModernRouter::load(dir, true).ok(),
            None => None,
        };
        let brain_model = match resolved_brain.as_deref() {
            Some(dir) => CommandBrain::load(dir).ok().map(Mutex::new),
            None => None,
        };
        let personal_model = PersonalFolderRouter::load_artifacts(&personal_dir)?
            .unwrap_or_else(PersonalFolderRouter::empty);
        let router_cfg = HybridRouterConfig {
            confidence_threshold: (prefs.review_confidence_threshold_pct as f32 / 100.0)
                .clamp(0.1, 0.99),
            min_alpha_chars: 40,
            max_year: current_utc_year(),
            keep_original_names: false,
        };
        let hybrid = HybridDocumentRouter::new(base_model, personal_model, router_cfg);

        Ok(Self {
            prefs,
            use_app_data_db,
            index: Some(Arc::new(store)),
            journal: Some(journal),
            svd_dir: resolved_svd,
            shared_embedder,
            router_v2_dir: resolved_router,
            brain_v2_dir: resolved_brain,
            personal_model_dir: Some(personal_dir),
            router: Some(Mutex::new(hybrid)),
            brain: brain_model,
        })
    }

    pub fn with_brain_dir(mut self, dir: impl AsRef<Path>) -> Result<Self, EngineError> {
        let p = dir.as_ref().to_path_buf();
        let loaded = CommandBrain::load(&p)?;
        self.brain_v2_dir = Some(p);
        self.brain = Some(Mutex::new(loaded));
        Ok(self)
    }

    pub fn has_command_brain(&self) -> bool {
        self.brain.is_some()
    }

    pub fn prefs(&self) -> &UiPrefs {
        &self.prefs
    }

    pub fn set_prefs(&mut self, prefs: UiPrefs) {
        self.prefs = prefs.clone();
        if let Some(ref lock) = self.router {
            if let Ok(mut guard) = lock.lock() {
                let mut cfg = guard.config().clone();
                cfg.confidence_threshold = (prefs.review_confidence_threshold_pct as f32 / 100.0)
                    .clamp(0.1, 0.99);
                guard.set_config(cfg);
            }
        }
    }

    pub fn has_base_router(&self) -> bool {
        self.router
            .as_ref()
            .and_then(|m| m.lock().ok())
            .map(|r| r.base().is_some())
            .unwrap_or(false)
    }

    pub fn personal_folder_count(&self) -> usize {
        self.router
            .as_ref()
            .and_then(|m| m.lock().ok())
            .map(|r| r.personal().folders().len())
            .unwrap_or(0)
    }

    pub fn index(&self) -> Result<&IndexStore, EngineError> {
        self.index.as_deref().ok_or(EngineError::NoRoot)
    }

    pub fn prepare_background_scan(
        &mut self,
        root: &str,
        use_turbo_ntfs: bool,
    ) -> Result<(Arc<IndexStore>, RefreshOptions), EngineError> {
        let already_open = self
            .index
            .as_ref()
            .and_then(|s| canonicalize_root(root).ok().map(|c| c == s.root()))
            .unwrap_or(false);
        if !already_open {
            let use_app_data = self.use_app_data_db;
            self.switch_workspace(root, use_app_data, use_turbo_ntfs)?;
        }
        let store = self
            .index
            .as_ref()
            .map(Arc::clone)
            .ok_or(EngineError::NoRoot)?;
        let mut opts = self.default_refresh_options();
        opts.use_turbo_ntfs = use_turbo_ntfs;
        Ok((store, opts))
    }

    pub fn journal(&self) -> Result<&UndoJournalManager, EngineError> {
        self.journal.as_ref().ok_or(EngineError::NoRoot)
    }

    pub fn default_refresh_options(&self) -> RefreshOptions {
        RefreshOptions {
            use_turbo_ntfs: self.prefs.turbo_ntfs_enabled,
            ocr_enabled: self.prefs.ocr_enabled,
            include_excluded: false,
            tier1_only: false,
            max_worker_threads: self.prefs.max_worker_threads.clamp(1, 4),
            max_ocr_pages: 5,
        }
    }

    pub fn refresh_index(&self, subpath: &str) -> Result<ScanMetrics, EngineError> {
        let opts = self.default_refresh_options();
        Ok(self.index()?.refresh_index_with_options(subpath, &opts)?)
    }

    pub fn refresh_index_with_options(
        &self,
        subpath: &str,
        opts: &RefreshOptions,
    ) -> Result<ScanMetrics, EngineError> {
        Ok(self.index()?.refresh_index_with_options(subpath, opts)?)
    }

    pub fn drive_map(
        &self,
        subpath: &str,
        top_n: usize,
        opts: &RefreshOptions,
    ) -> Result<DriveMapSummary, EngineError> {
        Ok(self.index()?.build_drive_map(subpath, top_n, opts)?)
    }

    pub fn summarize_file(
        &self,
        rel_path: &str,
        max_sentences: usize,
    ) -> Result<SummaryResult, EngineError> {
        Ok(self
            .index()?
            .get_or_compute_summary(rel_path, max_sentences)?)
    }

    pub fn inspect_ocr(
        &self,
        rel_path: &str,
        max_pages: usize,
    ) -> Result<OcrInspectResult, EngineError> {
        Ok(self.index()?.inspect_ocr(rel_path, max_pages)?)
    }

    pub fn search_files(&self, query: &SearchQuery) -> Result<SearchResponse, EngineError> {
        let store = self.index()?;
        if store.list_inventory_paths(".")?.is_empty() {
            store.refresh_index(".")?;
        }
        Ok(store.search_files(query)?)
    }

    pub fn find_duplicates(&self, subpath: &str) -> Result<DedupReport, EngineError> {
        let store = self.index()?;
        store.refresh_index(subpath)?;
        Ok(store.find_duplicates(subpath)?)
    }

    pub fn inspect_document(&self, rel_path: &str) -> Result<InspectOutcome, EngineError> {
        let store = self.index()?;
        let (norm_rel, abs_path) =
            safe_resolve_under_root(store.root(), rel_path, ResolveOptions::default())?;
        let doc = extract_document(&abs_path, &norm_rel)?;
        let ext = abs_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("txt");
        let safe_slug_filename = sanitize_filename_slug(&doc.title, ext, 48)?;
        let proposed_rel_path = format!("review_queue/{safe_slug_filename}");
        validate_relative_path(&proposed_rel_path, ResolveOptions::default())?;
        Ok(InspectOutcome {
            rel_path: norm_rel,
            title: doc.title,
            safe_slug_filename,
            proposed_rel_path,
            clean_bytes: doc.clean_bytes,
        })
    }

    pub fn validate_open_file(&self, rel_path: &str) -> Result<(String, PathBuf), EngineError> {
        let store = self.index()?;
        Ok(validate_open_file_target(store.root(), rel_path)?)
    }

    pub fn list_scanned_files(
        &self,
        subpath: &str,
        filter: Option<&str>,
        offset: usize,
        limit: usize,
    ) -> Result<(usize, Vec<ScannedFileItemView>), EngineError> {
        Ok(self
            .index()?
            .list_scanned_files(subpath, filter, offset, limit)?)
    }

    pub fn list_folder_children(
        &self,
        parent_rel_path: &str,
        include_excluded: bool,
    ) -> Result<(Vec<FolderChildDirView>, Vec<ScannedFileItemView>, usize), EngineError> {
        Ok(self
            .index()?
            .list_folder_children(parent_rel_path, include_excluded)?)
    }

    pub fn preview_file(
        &self,
        rel_path: &str,
        max_chars: usize,
    ) -> Result<FilePreviewView, EngineError> {
        let store = self.index()?;
        let (norm_rel, abs_path) =
            safe_resolve_under_root(store.root(), rel_path, ResolveOptions::default())?;
        let meta = std::fs::metadata(&abs_path)
            .map_err(|e| EngineError::Index(IndexError::Io(e)))?;
        if !meta.is_file() {
            return Err(EngineError::InvalidArgument(format!(
                "preview target is not a file: {norm_rel}"
            )));
        }
        let inv_meta = store.get_file_inventory_meta(&norm_rel)?;
        let size_bytes = meta.len();
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
            .unwrap_or_else(|| inv_meta.map(|m| m.1).unwrap_or(0));
        let is_text_indexed = inv_meta.map(|m| m.2).unwrap_or(false);
        let ocr_applied = inv_meta.map(|m| m.3).unwrap_or(false);
        let ext = abs_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();

        let image_data_url = image_mime_for_preview_ext(&ext).and_then(|mime| {
            if size_bytes == 0 || size_bytes > 4 * 1024 * 1024 {
                return None;
            }
            let bytes = std::fs::read(&abs_path).ok()?;
            Some(format!("data:{mime};base64,{}", encode_base64(&bytes)))
        });

        let mut full_text = store
            .get_indexed_document(&norm_rel)?
            .map(|d| d.text)
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_default();

        if full_text.is_empty() {
            if let Ok(doc) = extract_document(&abs_path, &norm_rel) {
                if !doc.cleaned_text.trim().is_empty() {
                    full_text = doc.cleaned_text;
                }
            }
        }
        if full_text.is_empty() && is_plain_text_preview_ext(&ext) {
            if let Some(raw_txt) = read_bounded_text_preview(&abs_path, 96 * 1024) {
                full_text = raw_txt;
            }
        }

        let title_hint = abs_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&norm_rel);
        let summary_sentences = if full_text.trim().len() >= 80 {
            summarize_text(title_hint, &full_text, 4)
        } else {
            Vec::new()
        };

        let preview_kind = if image_data_url.is_some() {
            "image"
        } else if ocr_applied && !full_text.is_empty() {
            "ocr"
        } else if !full_text.is_empty()
            && matches!(ext.as_str(), "pdf" | "docx" | "xlsx" | "pptx" | "eml")
        {
            "document"
        } else if !full_text.is_empty() {
            "text"
        } else {
            "binary"
        }
        .to_string();

        let cap = max_chars.clamp(1024, 100_000);
        let total_chars = full_text.chars().count();
        let (content, truncated) = if total_chars > cap {
            let cut: String = full_text.chars().take(cap).collect();
            (cut, true)
        } else {
            (full_text, false)
        };

        let raw_abs = abs_path.to_string_lossy();
        let display_abs = raw_abs.strip_prefix(r"\\?\").unwrap_or(&raw_abs).to_string();

        Ok(FilePreviewView {
            rel_path: norm_rel,
            abs_path: display_abs,
            ext,
            size_bytes,
            mtime_ns,
            preview_kind,
            content,
            image_data_url,
            summary_sentences,
            truncated,
            total_chars,
            ocr_applied,
            is_text_indexed,
        })
    }

    pub fn propose_move_plan(
        &self,
        old_rel_path: &str,
        target_folder: &str,
        reason: &str,
    ) -> Result<DryRunManifestV2, EngineError> {
        let store = self.index()?;
        let journal = self.journal()?;
        let (norm_old, _) =
            safe_resolve_under_root(store.root(), old_rel_path, ResolveOptions::default())?;
        let norm_folder = validate_relative_path(target_folder, ResolveOptions::default())?;
        let basename = norm_old
            .rsplit('/')
            .next()
            .ok_or_else(|| EngineError::InvalidArgument("missing filename".to_string()))?;
        let dest_rel = format!("{norm_folder}/{basename}");
        let op = journal.build_operation_from_disk(
            OperationKind::Move,
            &norm_old,
            &dest_rel,
            None,
            reason,
            1.0,
        )?;
        Ok(journal.save_manifest(ManifestKind::CommandMove, vec![op])?)
    }

    pub fn propose_rename_plan(
        &self,
        old_rel_path: &str,
        new_stem: &str,
    ) -> Result<DryRunManifestV2, EngineError> {
        let store = self.index()?;
        let journal = self.journal()?;
        let (norm_old, abs_old) =
            safe_resolve_under_root(store.root(), old_rel_path, ResolveOptions::default())?;
        let ext = abs_old.extension().and_then(|e| e.to_str());
        let safe_name = validate_rename_filename(new_stem, ext)?;
        let new_rel = match norm_old.rsplit_once('/') {
            Some((parent, _)) => format!("{parent}/{safe_name}"),
            None => safe_name,
        };
        let op = journal.build_operation_from_disk(
            OperationKind::Rename,
            &norm_old,
            &new_rel,
            None,
            "user_rename",
            1.0,
        )?;
        Ok(journal.save_manifest(ManifestKind::CommandRename, vec![op])?)
    }

    pub fn propose_tag_plan(
        &self,
        rel_path: &str,
        tag: &str,
    ) -> Result<DryRunManifestV2, EngineError> {
        let journal = self.journal()?;
        let clean_tag = tag.trim().to_ascii_lowercase();
        let op = journal.build_operation_from_disk(
            OperationKind::Tag,
            rel_path,
            rel_path,
            Some(clean_tag),
            "user_tag",
            1.0,
        )?;
        Ok(journal.save_manifest(ManifestKind::CommandTag, vec![op])?)
    }

    pub fn propose_dedup_quarantine_plan(
        &self,
        subpath: &str,
    ) -> Result<DedupPlanOutcome, EngineError> {
        self.propose_dedup_quarantine_plan_with_refresh(subpath, true)
    }

    pub fn propose_dedup_quarantine_plan_with_refresh(
        &self,
        subpath: &str,
        force_refresh: bool,
    ) -> Result<DedupPlanOutcome, EngineError> {
        let store = self.index()?;
        let journal = self.journal()?;
        if force_refresh || store.indexed_file_count() == 0 {
            store.refresh_index(subpath)?;
        }
        let report = store.find_duplicates(subpath)?;
        let batch_tag = generate_id("dup");

        let mut ops: Vec<PlannedOperationV2> = Vec::new();
        for cluster in &report.clusters {
            for dup_rel in &cluster.duplicate_paths {
                let q_dest = format!("{INTERNAL_QUARANTINE_DIR}/{batch_tag}/{dup_rel}");
                let reason = format!("{} of {}", cluster.relation, cluster.primary_path);
                let op = journal.build_operation_from_disk(
                    OperationKind::Quarantine,
                    dup_rel,
                    &q_dest,
                    None,
                    reason.chars().take(160).collect::<String>(),
                    0.99,
                )?;
                ops.push(op);
            }
        }
        let manifest = if ops.is_empty() {
            None
        } else {
            Some(journal.save_manifest(ManifestKind::DedupQuarantine, ops)?)
        };
        Ok(DedupPlanOutcome { report, manifest })
    }

    fn resolve_slot_file(slots: &CandidateSlots, slot_id: &str) -> Option<String> {
        slots
            .file_slots
            .iter()
            .find(|(id, _)| id == slot_id)
            .map(|(_, rel)| rel.clone())
    }

    fn resolve_slot_folder(slots: &CandidateSlots, slot_id: &str) -> Option<String> {
        slots
            .folder_slots
            .iter()
            .find(|(id, _)| id == slot_id)
            .map(|(_, fld)| fld.clone())
    }

    fn propose_find_and_move_plan(
        &self,
        query: &str,
        date_from: Option<&str>,
        date_to: Option<&str>,
        ext: Option<&str>,
        target_folder: &str,
    ) -> Result<(Option<DryRunManifestV2>, usize), EngineError> {
        const MAX_FIND_AND_MOVE_SEARCH: usize = 500;
        const MAX_FIND_AND_MOVE_BATCH: usize = 50;
        let store = self.index()?;
        let journal = self.journal()?;
        let norm_folder = validate_relative_path(target_folder, ResolveOptions::default())?;
        let all_inventory = store.list_inventory_paths(".")?;
        let protected_bundles = detect_protected_bundles(&all_inventory);
        let mut occupied: HashSet<String> = all_inventory
            .iter()
            .map(|p| p.to_ascii_lowercase())
            .collect();

        let mut matched_paths: Vec<String> = Vec::new();
        let mut seen_matched: HashSet<String> = HashSet::new();
        if let Ok(resp) = store.search_files(&SearchQuery {
            query: query.to_string(),
            date_from: date_from.map(str::to_string),
            date_to: date_to.map(str::to_string),
            ext: ext.map(str::to_string),
            top_k: MAX_FIND_AND_MOVE_SEARCH,
        }) {
            for hit in resp.hits {
                let k = hit.rel_path.to_ascii_lowercase();
                if seen_matched.insert(k) {
                    matched_paths.push(hit.rel_path);
                }
            }
        }
        if matched_paths.is_empty()
            || matched_paths.len() < MAX_FIND_AND_MOVE_SEARCH
            || ext.is_some()
            || date_from.is_some()
            || date_to.is_some()
        {
            if let Ok(meta_hits) = store.search_inventory_metadata(
                query,
                ext,
                date_from,
                date_to,
                MAX_FIND_AND_MOVE_SEARCH,
            ) {
                for rel in meta_hits {
                    let k = rel.to_ascii_lowercase();
                    if seen_matched.insert(k) {
                        matched_paths.push(rel);
                    }
                }
            }
        }

        let movable_paths: Vec<String> = matched_paths
            .into_iter()
            .filter(|src_rel| {
                if find_enclosing_bundle(src_rel, &protected_bundles).is_some() {
                    return false;
                }
                let cur_parent = src_rel.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
                !cur_parent.eq_ignore_ascii_case(&norm_folder)
            })
            .collect();
        let total_movable = movable_paths.len();

        let mut ops: Vec<PlannedOperationV2> = Vec::new();
        for src_rel in movable_paths.into_iter().take(MAX_FIND_AND_MOVE_BATCH) {
            let base = src_rel.rsplit('/').next().unwrap_or(&src_rel);
            let (stem, ext_part) = base
                .rsplit_once('.')
                .map(|(s, e)| (s, Some(e)))
                .unwrap_or((base, None));
            let mut n = 1usize;
            let dest_rel = loop {
                let fname = if n == 1 {
                    base.to_string()
                } else if let Some(e) = ext_part {
                    format!("{stem}_{n}.{e}")
                } else {
                    format!("{stem}_{n}")
                };
                let cand = format!("{norm_folder}/{fname}");
                let cand_low = cand.to_ascii_lowercase();
                if !occupied.contains(&cand_low) {
                    occupied.insert(cand_low);
                    break cand;
                }
                n += 1;
            };
            if let Ok(op) = journal.build_operation_from_disk(
                OperationKind::Move,
                &src_rel,
                &dest_rel,
                None,
                format!("find_and_move:{query}"),
                0.95,
            ) {
                ops.push(op);
            }
        }
        if ops.is_empty() {
            return Ok((None, total_movable));
        }
        Ok((
            Some(journal.save_manifest(ManifestKind::FindAndMove, ops)?),
            total_movable,
        ))
    }

    pub fn propose_command_plan(&self, command: &str) -> Result<CommandPlanOutcome, EngineError> {
        Ok(self.execute_command_preview(command)?.outcome)
    }

    pub fn execute_command_preview(
        &self,
        command: &str,
    ) -> Result<CommandPreviewReport, EngineError> {
        let store = self.index()?;
        if store.list_inventory_paths(".")?.is_empty() {
            store.refresh_index(".")?;
        }
        let slots = store.retrieve_command_candidates(command, 5, 4)?;
        let fallback_prompt = build_airgapped_slot_prompt(command, &slots);

        if command.trim().is_empty() {
            return Ok(CommandPreviewReport {
                outcome: CommandPlanOutcome {
                    plan: ActionPlanV2::AskUser {
                        reason: AbstainReason::VagueRequest,
                    },
                    confidence: 1.0,
                    prompt_text: fallback_prompt,
                    resolved_source: None,
                    manifest: None,
                },
                backend: "empty_guard".to_string(),
                parse_ms: 0.01,
                search_response: None,
                summary: None,
                sort_outcome: None,
                dedup_clusters: None,
                undo_tx_id: None,
                note: Some("Please enter a command describing what to search, sort, or move.".to_string()),
                disambiguation_files: Vec::new(),
                disambiguation_folders: Vec::new(),
            });
        }

        if is_destructive_command(command) {
            return Ok(CommandPreviewReport {
                outcome: CommandPlanOutcome {
                    plan: ActionPlanV2::CannotAnswer {
                        reason: CannotAnswerReason::UnsupportedOperation,
                    },
                    confidence: 1.0,
                    prompt_text: fallback_prompt,
                    resolved_source: None,
                    manifest: None,
                },
                backend: "destructive_guard".to_string(),
                parse_ms: 0.05,
                search_response: None,
                summary: None,
                sort_outcome: None,
                dedup_clusters: None,
                undo_tx_id: None,
                note: Some("Delete commands are permanently disabled in Sbup.".to_string()),
                disambiguation_files: Vec::new(),
                disambiguation_folders: Vec::new(),
            });
        }

        if let Some(blocked_target) = find_blocked_open_target_in_command(command) {
            return Ok(CommandPreviewReport {
                outcome: CommandPlanOutcome {
                    plan: ActionPlanV2::CannotAnswer {
                        reason: CannotAnswerReason::UnsupportedOperation,
                    },
                    confidence: 1.0,
                    prompt_text: fallback_prompt,
                    resolved_source: None,
                    manifest: None,
                },
                backend: "open_exec_guard".to_string(),
                parse_ms: 0.05,
                search_response: None,
                summary: None,
                sort_outcome: None,
                dedup_clusters: None,
                undo_tx_id: None,
                note: Some(format!(
                    "Blocked unsafe executable/open target: {blocked_target}"
                )),
                disambiguation_files: Vec::new(),
                disambiguation_folders: Vec::new(),
            });
        }

        let normalized_cmd = normalize_all_caps_command(command);
        let (mut plan, confidence, prompt_text, backend, parse_ms) = if let Some(ref lock) =
            self.brain
        {
            let guard = lock
                .lock()
                .map_err(|_| EngineError::InvalidArgument("brain lock poisoned".to_string()))?;
            let out = guard.parse_command(&normalized_cmd, &slots, &today_utc_iso())?;
            (
                out.plan,
                out.tool_confidence,
                out.prompt_text,
                "candle_brain_v2".to_string(),
                out.elapsed_ms,
            )
        } else {
            let rule_out = self.propose_command_plan_rules(command, &slots, fallback_prompt)?;
            let note = match &rule_out.plan {
                ActionPlanV2::ChatReply { intent } => {
                    Some(format_chat_reply_note(*intent, slots.all_file_count))
                }
                ActionPlanV2::AskUser { reason } => {
                    Some(format_ask_user_note(*reason, command, rule_out.confidence))
                }
                ActionPlanV2::CannotAnswer { reason } => Some(format_cannot_answer_note(*reason)),
                _ => None,
            };
            let (disambiguation_files, disambiguation_folders) =
                build_disambiguation_lists(&rule_out.plan, &slots);
            return Ok(CommandPreviewReport {
                outcome: rule_out,
                backend: "rule_fallback".to_string(),
                parse_ms: 0.2,
                search_response: None,
                summary: None,
                sort_outcome: None,
                dedup_clusters: None,
                undo_tx_id: None,
                note,
                disambiguation_files,
                disambiguation_folders,
            });
        };

        let mut resolved_source: Option<String> = None;
        let mut manifest: Option<DryRunManifestV2> = None;
        let mut search_response: Option<SearchResponse> = None;
        let mut summary: Option<SummaryResult> = None;
        let mut sort_outcome: Option<SortPlanOutcome> = None;
        let mut dedup_clusters: Option<usize> = None;
        let mut undo_tx_id: Option<String> = None;
        let mut note: Option<String> = None;

        if starts_with_undo_verb(command)
            && !matches!(
                plan,
                ActionPlanV2::ProposeUndo { .. } | ActionPlanV2::CannotAnswer { .. }
            )
        {
            let target = extract_explicit_filename_mention(command, &slots)
                .unwrap_or_else(|| "last".to_string());
            plan = ActionPlanV2::ProposeUndo { target };
        }

        if matches!(plan, ActionPlanV2::FindAndMove { .. }) {
            if let Some((src_rel, new_stem)) = parse_direct_rename_command(command, &slots) {
                let slot_id = slots
                    .file_slots
                    .iter()
                    .find(|(_, rel)| rel == &src_rel)
                    .map(|(id, _)| id.clone())
                    .unwrap_or_else(|| "F0".to_string());
                plan = ActionPlanV2::ProposeRename {
                    file_slot: slot_id,
                    new_stem,
                };
            }
        }

        if slots.all_file_count == 0
            && matches!(
                plan,
                ActionPlanV2::AskUser {
                    reason: AbstainReason::LowConfidence | AbstainReason::VagueRequest
                }
            )
            && extract_explicit_filename_mention(command, &slots).is_some()
        {
            plan = ActionPlanV2::AskUser {
                reason: AbstainReason::MissingFile,
            };
            note = Some("No files indexed in this workspace yet.".to_string());
        }

        match plan.clone() {
            ActionPlanV2::SearchFiles {
                query,
                mut date_from,
                mut date_to,
                ext,
                ..
            } => {
                if let Some((yf, yt)) = extract_explicit_year_range(command) {
                    date_from = Some(yf.clone());
                    date_to = Some(yt.clone());
                    if let ActionPlanV2::SearchFiles {
                        date_from: ref mut pf,
                        date_to: ref mut pt,
                        ..
                    } = plan
                    {
                        *pf = Some(yf);
                        *pt = Some(yt);
                    }
                }
                let resp = self.search_files(&SearchQuery {
                    query,
                    date_from,
                    date_to,
                    ext,
                    top_k: 10,
                })?;
                search_response = Some(resp);
            }
            ActionPlanV2::ProposeMove {
                file_slot,
                folder_slot,
                new_folder,
            } => match verify_single_file_target(command, &slots, &file_slot) {
                Ok(src_rel) => {
                    let clean_new_folder = new_folder.filter(|f| !is_slot_literal(f));
                    let base_dst = folder_slot
                        .as_deref()
                        .and_then(|d| Self::resolve_slot_folder(&slots, d))
                        .or(clean_new_folder);
                    let dst = extract_nested_destination_override(command, base_dst.as_deref())
                        .or(base_dst);
                    if let Some(target_folder) = dst {
                        match self.propose_move_plan(&src_rel, &target_folder, "command_move") {
                            Ok(m) => {
                                resolved_source = Some(src_rel);
                                manifest = Some(m);
                            }
                            Err(e) => {
                                resolved_source = Some(src_rel);
                                note = Some(e.to_string());
                            }
                        }
                    } else {
                        plan = ActionPlanV2::AskUser {
                            reason: AbstainReason::MissingDestination,
                        };
                    }
                }
                Err((reason, msg)) => {
                    plan = ActionPlanV2::AskUser { reason };
                    note = msg;
                }
            },
            ActionPlanV2::FindAndMove {
                query,
                mut date_from,
                mut date_to,
                ext,
                folder_slot,
                new_folder,
            } => {
                if let Some((yf, yt)) = extract_explicit_year_range(command) {
                    date_from = Some(yf.clone());
                    date_to = Some(yt.clone());
                    if let ActionPlanV2::FindAndMove {
                        date_from: ref mut pf,
                        date_to: ref mut pt,
                        ..
                    } = plan
                    {
                        *pf = Some(yf);
                        *pt = Some(yt);
                    }
                }
                let clean_new_folder = new_folder.filter(|f| !is_slot_literal(f));
                let base_dst = folder_slot
                    .as_deref()
                    .and_then(|d| Self::resolve_slot_folder(&slots, d))
                    .or(clean_new_folder);
                let dst = extract_nested_destination_override(command, base_dst.as_deref())
                    .or(base_dst);
                if let Some(target_folder) = dst {
                    let (maybe_manifest, total_movable) = self.propose_find_and_move_plan(
                        &query,
                        date_from.as_deref(),
                        date_to.as_deref(),
                        ext.as_deref(),
                        &target_folder,
                    )?;
                    if let Some(m) = maybe_manifest {
                        if total_movable > m.operations.len() {
                            note = Some(format!(
                                "Planned first {} of {} matching files (apply this batch and repeat for the rest).",
                                m.operations.len(),
                                total_movable
                            ));
                        }
                        manifest = Some(m);
                    } else {
                        plan = ActionPlanV2::AskUser {
                            reason: AbstainReason::MissingFile,
                        };
                        note = Some(format!("No movable files matched {query:?}."));
                    }
                } else {
                    plan = ActionPlanV2::AskUser {
                        reason: AbstainReason::MissingDestination,
                    };
                }
            }
            ActionPlanV2::ProposeSort {
                mode,
                folder_slot,
                group_events,
                top_level_only,
                split_raw,
                by_camera,
            } => {
                let subpath = folder_slot
                    .as_deref()
                    .and_then(|d| Self::resolve_slot_folder(&slots, d))
                    .unwrap_or_else(|| ".".to_string());
                let sort_mode = match mode.as_deref() {
                    Some("docs") => SortMode::DocsOnly,
                    Some("photos") => SortMode::Photos,
                    Some("nondocs") => SortMode::NonDocs,
                    _ => SortMode::All,
                };
                let out = self.propose_extended_sort_plan(
                    &subpath,
                    SortPlanOptions {
                        create_manifest: true,
                        keep_original_names: true,
                        stage_review_queue: false,
                        csv_out: None,
                    },
                    ExtendedSortOptions {
                        mode: sort_mode,
                        top_level_only,
                        protect_bundles: true,
                        include_code_and_data: false,
                        skip_refresh_if_indexed: true,
                        media: MediaSortOptions {
                            group_events,
                            event_gap_hours: 4,
                            split_raw,
                            by_camera,
                            preserve_named_albums: true,
                            max_year: current_utc_year(),
                        },
                    },
                )?;
                manifest = out.manifest.clone();
                sort_outcome = Some(out);
            }
            ActionPlanV2::ProposeRename {
                file_slot,
                new_stem,
            } => {
                if has_unsafe_rename_target_syntax(command) {
                    plan = ActionPlanV2::CannotAnswer {
                        reason: CannotAnswerReason::UnsupportedOperation,
                    };
                    note = Some(
                        "Blocked unsafe rename target containing path separators or traversal."
                            .to_string(),
                    );
                } else if is_slot_literal(&new_stem) {
                    plan = ActionPlanV2::AskUser {
                        reason: AbstainReason::VagueRequest,
                    };
                    note = Some("Please provide an explicit new filename for rename.".to_string());
                } else {
                    match verify_single_file_target(command, &slots, &file_slot) {
                        Ok(src_rel) => match self.propose_rename_plan(&src_rel, &new_stem) {
                            Ok(m) => {
                                resolved_source = Some(src_rel);
                                manifest = Some(m);
                            }
                            Err(EngineError::Ntfs(e)) => {
                                plan = ActionPlanV2::CannotAnswer {
                                    reason: CannotAnswerReason::UnsupportedOperation,
                                };
                                resolved_source = Some(src_rel);
                                note = Some(format!("Blocked unsafe rename: {e}"));
                            }
                            Err(EngineError::InvalidArgument(msg)) => {
                                plan = ActionPlanV2::CannotAnswer {
                                    reason: CannotAnswerReason::UnsupportedOperation,
                                };
                                resolved_source = Some(src_rel);
                                note = Some(format!("Blocked unsafe rename: {msg}"));
                            }
                            Err(EngineError::Journal(JournalError::NoopOperation(msg))) => {
                                resolved_source = Some(src_rel);
                                note = Some(msg);
                            }
                            Err(e) => return Err(e),
                        },
                        Err((reason, msg)) => {
                            plan = ActionPlanV2::AskUser { reason };
                            note = msg;
                        }
                    }
                }
            }
            ActionPlanV2::TagFiles { file_slot, tag } => {
                let effective_tag =
                    extract_normalized_tag_from_command(command).unwrap_or(tag);
                if let ActionPlanV2::TagFiles { tag: ref mut pt, .. } = plan {
                    *pt = effective_tag.clone();
                }
                match verify_single_file_target(command, &slots, &file_slot) {
                    Ok(src_rel) => match self.propose_tag_plan(&src_rel, &effective_tag) {
                        Ok(m) => {
                            resolved_source = Some(src_rel);
                            manifest = Some(m);
                        }
                        Err(e) => {
                            resolved_source = Some(src_rel);
                            note = Some(e.to_string());
                        }
                    },
                    Err((reason, msg)) => {
                        plan = ActionPlanV2::AskUser { reason };
                        note = msg;
                    }
                }
            }
            ActionPlanV2::OpenFile { file_slot } => {
                match verify_single_file_target(command, &slots, &file_slot) {
                    Ok(src_rel) => match self.validate_open_file(&src_rel) {
                        Ok((norm_rel, _)) => {
                            resolved_source = Some(norm_rel.clone());
                            note = Some(format!("Safe open target verified: {norm_rel}"));
                        }
                        Err(EngineError::Ntfs(NtfsGuardError::DisallowedOpenExtension(_))) => {
                            plan = ActionPlanV2::CannotAnswer {
                                reason: CannotAnswerReason::UnsupportedOperation,
                            };
                            note = Some(format!("Blocked unsafe executable/open target: {src_rel}"));
                        }
                        Err(e) => return Err(e),
                    },
                    Err((reason, msg)) => {
                        plan = ActionPlanV2::AskUser { reason };
                        note = msg;
                    }
                }
            }
            ActionPlanV2::SummarizeFile { file_slot } => {
                match verify_single_file_target(command, &slots, &file_slot) {
                    Ok(src_rel) => {
                        let res = self.summarize_file(&src_rel, 4)?;
                        resolved_source = Some(src_rel);
                        summary = Some(res);
                    }
                    Err((reason, msg)) => {
                        plan = ActionPlanV2::AskUser { reason };
                        note = msg;
                    }
                }
            }
            ActionPlanV2::FlagDups {
                folder_slot,
                folder,
            } => {
                let subpath = folder_slot
                    .as_deref()
                    .and_then(|d| Self::resolve_slot_folder(&slots, d))
                    .or(folder)
                    .unwrap_or_else(|| ".".to_string());
                let dup_out = self.propose_dedup_quarantine_plan(&subpath)?;
                dedup_clusters = Some(dup_out.report.clusters.len());
                manifest = dup_out.manifest;
            }
            ActionPlanV2::ProposeUndo { target } => {
                if slots.all_file_count == 0 && !has_undo_keyword(command) {
                    plan = ActionPlanV2::AskUser {
                        reason: AbstainReason::MissingFile,
                    };
                    note = Some("No files indexed in this workspace yet.".to_string());
                } else {
                    let committed: Vec<JournalEntryView> = self
                        .list_journal(100)?
                        .into_iter()
                        .filter(|e| e.status == "COMMITTED")
                        .collect();
                    let target_low = target.trim().to_ascii_lowercase();
                    let chosen = if target_low == "last" || target_low.is_empty() {
                        committed.first()
                    } else {
                        committed.iter().find(|e| {
                            e.tx_id.to_ascii_lowercase() == target_low
                                || e.old_rel_path.to_ascii_lowercase().contains(&target_low)
                                || e.new_rel_path.to_ascii_lowercase().contains(&target_low)
                        })
                    };
                    if let Some(row) = chosen {
                        undo_tx_id = Some(row.tx_id.clone());
                        note = Some(format!(
                            "Ready to undo tx {} ({} -> {})",
                            row.tx_id, row.new_rel_path, row.old_rel_path
                        ));
                    } else {
                        note = Some("No committed transactions available to undo.".to_string());
                    }
                }
            }
            ActionPlanV2::ChatReply { intent } => {
                note = Some(format_chat_reply_note(intent, slots.all_file_count));
            }
            ActionPlanV2::AskUser { reason } => {
                if note.is_none() {
                    note = Some(format_ask_user_note(reason, command, confidence));
                }
            }
            ActionPlanV2::CannotAnswer { reason } => {
                if note.is_none() {
                    note = Some(format_cannot_answer_note(reason));
                }
            }
        }

        if let ActionPlanV2::AskUser { reason } = &plan {
            if note.is_none() {
                note = Some(format_ask_user_note(*reason, command, confidence));
            }
        }

        let (disambiguation_files, disambiguation_folders) =
            build_disambiguation_lists(&plan, &slots);

        Ok(CommandPreviewReport {
            outcome: CommandPlanOutcome {
                plan,
                confidence,
                prompt_text,
                resolved_source,
                manifest,
            },
            backend,
            parse_ms,
            search_response,
            summary,
            sort_outcome,
            dedup_clusters,
            undo_tx_id,
            note,
            disambiguation_files,
            disambiguation_folders,
        })
    }

    fn propose_command_plan_rules(
        &self,
        command: &str,
        slots: &CandidateSlots,
        prompt_text: String,
    ) -> Result<CommandPlanOutcome, EngineError> {
        let trimmed = command.trim();
        let lower = trimmed.to_lowercase();

        if let Some(intent) = detect_basic_chat_intent(&lower) {
            return Ok(CommandPlanOutcome {
                plan: ActionPlanV2::ChatReply { intent },
                confidence: 0.99,
                prompt_text,
                resolved_source: None,
                manifest: None,
            });
        }

        if lower.starts_with("find ") || lower.starts_with("search ") {
            let query = trimmed
                .split_once(' ')
                .map(|(_, q)| q.trim().to_string())
                .unwrap_or_default();
            return Ok(CommandPlanOutcome {
                plan: ActionPlanV2::SearchFiles {
                    query,
                    query_span: None,
                    date_from: None,
                    date_to: None,
                    ext: None,
                },
                confidence: 1.0,
                prompt_text,
                resolved_source: None,
                manifest: None,
            });
        }

        if lower.contains("duplicate") || lower.contains("dupes") {
            let folder_slot = slots.folder_slots.first().map(|(id, _)| id.clone());
            return Ok(CommandPlanOutcome {
                plan: ActionPlanV2::FlagDups {
                    folder_slot,
                    folder: None,
                },
                confidence: 0.95,
                prompt_text,
                resolved_source: None,
                manifest: None,
            });
        }

        if lower.starts_with("move ") {
            let rest = trimmed[5..].trim();
            if let Some((src_raw, dst_raw)) = rest.rsplit_once(" to ") {
                let src_key = src_raw.trim().trim_matches('"').to_lowercase();
                let dst_clean = dst_raw.trim().trim_matches('"');
                let exact_matches: Vec<String> = slots
                    .file_slots
                    .iter()
                    .filter(|(_, rel)| {
                        let rl = rel.to_lowercase();
                        let base = rl.rsplit('/').next().unwrap_or(&rl);
                        rl == src_key || base == src_key
                    })
                    .map(|(_, rel)| rel.clone())
                    .collect();

                if exact_matches.len() > 1 {
                    return Ok(CommandPlanOutcome {
                        plan: ActionPlanV2::AskUser {
                            reason: AbstainReason::AmbiguousFile,
                        },
                        confidence: 0.9,
                        prompt_text,
                        resolved_source: None,
                        manifest: None,
                    });
                }
                if exact_matches.is_empty() {
                    return Ok(CommandPlanOutcome {
                        plan: ActionPlanV2::AskUser {
                            reason: AbstainReason::MissingFile,
                        },
                        confidence: 0.9,
                        prompt_text,
                        resolved_source: None,
                        manifest: None,
                    });
                }
                let src_rel = exact_matches[0].clone();
                let file_slot = slots
                    .file_slots
                    .iter()
                    .find(|(_, r)| r == &src_rel)
                    .map(|(id, _)| id.clone())
                    .unwrap_or_else(|| "F0".to_string());
                let matched_folder = slots
                    .folder_slots
                    .iter()
                    .find(|(_, f)| f.eq_ignore_ascii_case(dst_clean))
                    .cloned();
                let (target_folder, folder_slot, new_folder) = match matched_folder {
                    Some((id, fld)) => (fld, Some(id), None),
                    None => (dst_clean.to_string(), None, Some(dst_clean.to_string())),
                };
                let manifest = self.propose_move_plan(&src_rel, &target_folder, "command_move")?;
                return Ok(CommandPlanOutcome {
                    plan: ActionPlanV2::ProposeMove {
                        file_slot,
                        folder_slot,
                        new_folder,
                    },
                    confidence: 0.98,
                    prompt_text,
                    resolved_source: Some(src_rel),
                    manifest: Some(manifest),
                });
            }
        }

        Ok(CommandPlanOutcome {
            plan: ActionPlanV2::AskUser {
                reason: AbstainReason::VagueRequest,
            },
            confidence: 0.5,
            prompt_text,
            resolved_source: None,
            manifest: None,
        })
    }

    pub fn train_personal_folders(
        &self,
        config: Option<PersonalTrainConfig>,
    ) -> Result<PersonalTrainReport, EngineError> {
        let store = self.index()?;
        let personal_dir = self
            .personal_model_dir
            .as_ref()
            .ok_or(EngineError::NoRoot)?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;

        let refresh_opts = self.default_refresh_options();
        store.refresh_index_with_options(".", &refresh_opts)?;
        let docs = store.list_indexed_documents(".")?;
        let mut samples = Vec::new();
        let mut background = Vec::new();
        for d in docs {
            let (ok_text, _) = has_sufficient_text(&d.text, 40);
            if !ok_text {
                continue;
            }
            let (paragraphs, boxes) = if d.ocr_boxes.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                ocr_boxes_to_paragraphs(&d.ocr_boxes)
            };
            if let Some(folder) = parent_folder_of_rel(&d.rel_path) {
                samples.push(PersonalTrainingSample {
                    folder,
                    rel_path: d.rel_path,
                    content_hash: d.content_hash,
                    text: d.text,
                    paragraphs,
                    boxes,
                });
            } else {
                background.push(PersonalTrainingSample {
                    folder: String::new(),
                    rel_path: d.rel_path,
                    content_hash: d.content_hash,
                    text: d.text,
                    paragraphs,
                    boxes,
                });
            }
        }

        let cfg = config.unwrap_or_default();
        let (personal, mut report) =
            PersonalFolderRouter::train_from_samples_with_background(&samples, &background, &cfg)?;
        let artifact_bytes = personal.save_artifacts(personal_dir)?;
        report.artifact_bytes = artifact_bytes;
        if let Ok(mut guard) = router_lock.lock() {
            guard.set_personal(personal);
        }
        Ok(report)
    }

    pub fn list_taught_folders(&self) -> Vec<TaughtFolderView> {
        self.router
            .as_ref()
            .and_then(|lock| lock.lock().ok())
            .map(|guard| {
                guard
                    .personal()
                    .taught_folder_profiles()
                    .into_iter()
                    .map(|(rel_path, description, files_learned, extensions, sample_files)| {
                        TaughtFolderView {
                            rel_path,
                            description,
                            files_learned,
                            extensions,
                            sample_files,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn teach_folder(
        &self,
        folder_rel_path: &str,
        description: &str,
    ) -> Result<(TaughtFolderView, usize, f64), EngineError> {
        let store = self.index()?;
        let personal_dir = self
            .personal_model_dir
            .as_ref()
            .ok_or(EngineError::NoRoot)?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;

        let (norm_folder, abs_folder) = safe_resolve_under_root(
            store.root(),
            folder_rel_path,
            ResolveOptions::default(),
        )?;
        if !abs_folder.is_dir() {
            return Err(EngineError::InvalidArgument(format!(
                "folder does not exist: {norm_folder}"
            )));
        }

        let mut entries = store.list_active_inventory_entries(&norm_folder)?;
        if entries.is_empty() {
            if let Ok(walked) = sbup_ntfs::safe_walk_files(store.root(), &norm_folder) {
                for w in walked.entries {
                    entries.push(InventoryEntry {
                        rel_path: w.rel_path,
                        ext: w.ext,
                        size_bytes: w.size_bytes,
                        mtime_ns: w.mtime_ns,
                        content_hash: String::new(),
                    });
                }
            }
        }
        let indexed_map: HashMap<String, IndexedDocumentText> = store
            .list_indexed_documents(&norm_folder)
            .unwrap_or_default()
            .into_iter()
            .map(|d| (d.rel_path.clone(), d))
            .collect();

        let mut ext_counts: HashMap<String, usize> = HashMap::new();
        let mut sample_files: Vec<String> = Vec::new();
        for e in &entries {
            let clean_ext = normalize_ext(&e.ext);
            if !clean_ext.is_empty() {
                *ext_counts.entry(clean_ext).or_insert(0) += 1;
            }
            if sample_files.len() < 10 {
                let name = Path::new(&e.rel_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&e.rel_path)
                    .to_string();
                if !sample_files.contains(&name) {
                    sample_files.push(name);
                }
            }
        }
        let mut ext_pairs: Vec<(String, usize)> = ext_counts.into_iter().collect();
        ext_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_extensions: Vec<String> = ext_pairs.into_iter().take(10).map(|(e, _)| e).collect();

        let max_inspect = 36usize;
        let stride = if entries.len() > max_inspect {
            entries.len() as f64 / max_inspect as f64
        } else {
            1.0
        };
        let mut samples: Vec<PersonalTrainingSample> = Vec::new();
        let mut embed_texts: Vec<String> = Vec::new();

        let folder_summary_text = format!(
            "Folder: {norm_folder}\nDescription: {}\nFile types: {}\nExample files: {}",
            description.trim(),
            top_extensions.join(", "),
            sample_files.join(", ")
        );
        embed_texts.push(folder_summary_text);

        let inspect_count = entries.len().min(max_inspect);
        for i in 0..inspect_count {
            let idx = ((i as f64) * stride) as usize;
            let entry = &entries[idx.min(entries.len() - 1)];
            let clean_ext = normalize_ext(&entry.ext);
            let mut text = String::new();
            let mut content_hash = entry.content_hash.clone();
            let mut paragraphs = Vec::new();
            let mut boxes = Vec::new();

            if let Some(doc) = indexed_map.get(&entry.rel_path) {
                text = doc.text.clone();
                content_hash = doc.content_hash.clone();
                if !doc.ocr_boxes.is_empty() {
                    let (p, b) = ocr_boxes_to_paragraphs(&doc.ocr_boxes);
                    paragraphs = p;
                    boxes = b;
                }
            } else if let Ok((_, abs_file)) =
                safe_resolve_under_root(store.root(), &entry.rel_path, ResolveOptions::default())
            {
                if is_sortable_document_path(&entry.rel_path) && entry.size_bytes <= 16 * 1024 * 1024
                {
                    if let Ok(doc) = extract_document(&abs_file, &entry.rel_path) {
                        text = doc.cleaned_text;
                        content_hash = doc.content_hash;
                    }
                } else if is_plain_text_preview_ext(&clean_ext) && entry.size_bytes <= 2 * 1024 * 1024
                {
                    if let Some(raw) = read_bounded_text_preview(&abs_file, 6144) {
                        text = raw;
                    }
                }
            }

            let file_name = Path::new(&entry.rel_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&entry.rel_path);
            let sample_body = if text.trim().is_empty() {
                format!("{file_name} .{clean_ext} {}", description.trim())
            } else {
                let snippet: String = text.chars().take(1800).collect();
                format!("{file_name}\n{snippet}")
            };
            if embed_texts.len() < 13 {
                embed_texts.push(sample_body.chars().take(700).collect());
            }
            samples.push(PersonalTrainingSample {
                folder: norm_folder.clone(),
                rel_path: entry.rel_path.clone(),
                content_hash,
                text: sample_body,
                paragraphs,
                boxes,
            });
        }

        let mut centroid: Vec<f32> = Vec::new();
        for (i, t) in embed_texts.iter().enumerate() {
            let v = store.embed_document_f32(t);
            if v.is_empty() {
                continue;
            }
            let weight = if i == 0 { 2.5f32 } else { 1.0f32 };
            if centroid.is_empty() {
                centroid = vec![0.0f32; v.len()];
            }
            if centroid.len() == v.len() {
                for (acc, val) in centroid.iter_mut().zip(v.iter()) {
                    *acc += val * weight;
                }
            }
        }
        let norm = centroid
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let centroid_opt = if norm > 1e-8 {
            for v in &mut centroid {
                *v /= norm;
            }
            Some(centroid)
        } else {
            None
        };

        let mut guard = router_lock
            .lock()
            .map_err(|_| EngineError::InvalidArgument("router lock poisoned".to_string()))?;
        let elapsed_ms = guard.personal_mut().teach_folder_profile(
            &norm_folder,
            description,
            &samples,
            top_extensions.clone(),
            sample_files.clone(),
            centroid_opt,
        )?;
        guard.personal().save_artifacts(personal_dir)?;
        let total_taught = guard.personal().folders().len();

        let view = TaughtFolderView {
            rel_path: norm_folder,
            description: description.trim().to_string(),
            files_learned: samples.len(),
            extensions: top_extensions,
            sample_files,
        };
        Ok((view, total_taught, elapsed_ms))
    }

    pub fn forget_folder(&self, folder_rel_path: &str) -> Result<Vec<TaughtFolderView>, EngineError> {
        let personal_dir = self
            .personal_model_dir
            .as_ref()
            .ok_or(EngineError::NoRoot)?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;
        let mut guard = router_lock
            .lock()
            .map_err(|_| EngineError::InvalidArgument("router lock poisoned".to_string()))?;
        guard.personal_mut().forget_folder(folder_rel_path);
        guard.personal().save_artifacts(personal_dir)?;
        let list = guard
            .personal()
            .taught_folder_profiles()
            .into_iter()
            .map(|(rel_path, description, files_learned, extensions, sample_files)| {
                TaughtFolderView {
                    rel_path,
                    description,
                    files_learned,
                    extensions,
                    sample_files,
                }
            })
            .collect();
        Ok(list)
    }

    pub fn reset_memory(
        &mut self,
        scope: ResetMemoryScope,
    ) -> Result<(usize, usize), EngineError> {
        let cleared_folders = self.personal_folder_count();
        if let Some(ref lock) = self.router {
            if let Ok(mut guard) = lock.lock() {
                guard.set_personal(PersonalFolderRouter::empty());
            }
        }
        if let Some(ref personal_dir) = self.personal_model_dir {
            let _ = std::fs::remove_file(personal_dir.join("personal_router.safetensors"));
            let _ = std::fs::remove_file(personal_dir.join("personal_router_meta.json"));
            let _ = std::fs::remove_dir(personal_dir);
        }
        let mut cleared_files = 0usize;
        if let Some(ref store) = self.index {
            match scope {
                ResetMemoryScope::LearnedFoldersOnly => {
                    let _ = store.clear_routing_feedback();
                }
                ResetMemoryScope::AllMemory => {
                    cleared_files = store.clear_index_memory()?;
                    self.set_prefs(UiPrefs::default());
                }
            }
        } else if scope == ResetMemoryScope::AllMemory {
            self.set_prefs(UiPrefs::default());
        }
        Ok((cleared_folders, cleared_files))
    }

    pub fn check_sort_accuracy(&self, subpath: &str) -> Result<SortAccuracyReportView, EngineError> {
        let t0 = std::time::Instant::now();
        let store = self.index()?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;

        let all_inventory_paths = store.list_inventory_paths(".")?;
        let protected_bundles = detect_protected_bundles(&all_inventory_paths);
        let active_entries = store.list_active_inventory_entries(subpath)?;
        let indexed_docs_map: HashMap<String, IndexedDocumentText> = store
            .list_indexed_documents(subpath)?
            .into_iter()
            .map(|d| (d.rel_path.clone(), d))
            .collect();

        let guard = router_lock
            .lock()
            .map_err(|_| EngineError::InvalidArgument("router lock poisoned".to_string()))?;
        let taught_set: HashSet<String> = guard
            .personal()
            .folders()
            .iter()
            .map(|f| f.to_ascii_lowercase())
            .collect();
        let has_semantic_taught = guard.personal().has_semantic_profiles();

        let mut candidates: Vec<(&InventoryEntry, String, bool)> = Vec::new();
        for entry in &active_entries {
            if find_enclosing_bundle(&entry.rel_path, &protected_bundles).is_some() {
                continue;
            }
            let Some((parent, _)) = entry.rel_path.rsplit_once('/') else {
                continue;
            };
            let parent_low = parent.to_ascii_lowercase();
            let first_seg = parent_low.split('/').next().unwrap_or("");
            if matches!(
                first_seg,
                ".sbup"
                    | ".sbup_quarantine"
                    | "review_queue"
                    | "inbox"
                    | "unsorted"
                    | "temp"
                    | "tmp"
            ) {
                continue;
            }
            let is_taught = taught_set.contains(&parent_low)
                || taught_set
                    .iter()
                    .any(|tf| parent_low.starts_with(&format!("{tf}/")));
            let matched_folder = if is_taught {
                guard
                    .personal()
                    .folders()
                    .iter()
                    .find(|tf| {
                        let tl = tf.to_ascii_lowercase();
                        parent_low == tl || parent_low.starts_with(&format!("{tl}/"))
                    })
                    .cloned()
                    .unwrap_or_else(|| parent.to_string())
            } else {
                parent.to_string()
            };
            candidates.push((entry, matched_folder, is_taught));
        }

        candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.rel_path.cmp(&b.0.rel_path)));
        let max_eval = 220usize;
        if candidates.len() > max_eval {
            let stride = candidates.len() as f64 / max_eval as f64;
            let mut sub = Vec::with_capacity(max_eval);
            for i in 0..max_eval {
                let pick = ((i as f64) * stride) as usize;
                sub.push(candidates[pick.min(candidates.len() - 1)].clone());
            }
            candidates = sub;
        }

        let max_year = current_utc_year();
        let mut evaluated_files = 0usize;
        let mut correct_files = 0usize;
        let mut confident_files = 0usize;
        let mut confident_correct = 0usize;
        let mut review_files = 0usize;
        let mut conf_sum = 0.0f64;
        let mut per_folder_counts: HashMap<String, (usize, usize, bool)> = HashMap::new();
        let mut mismatches: Vec<SortAccuracyMismatchView> = Vec::new();

        for (entry, actual_folder, is_taught) in candidates {
            let file_name = Path::new(&entry.rel_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&entry.rel_path);
            let clean_ext = normalize_ext(&entry.ext);
            let doc_opt = indexed_docs_map.get(&entry.rel_path);
            let doc_text = doc_opt.map(|d| d.text.as_str()).unwrap_or("");
            let file_emb: Option<Vec<f32>> = if has_semantic_taught {
                let snippet = if !doc_text.is_empty() {
                    format!(
                        "{file_name}\n{}",
                        doc_text.chars().take(600).collect::<String>()
                    )
                } else if is_plain_text_preview_ext(&clean_ext)
                    && entry.size_bytes <= 1024 * 1024
                {
                    let body = safe_resolve_under_root(
                        store.root(),
                        &entry.rel_path,
                        ResolveOptions::default(),
                    )
                    .ok()
                    .and_then(|(_, abs)| read_bounded_text_preview(&abs, 2048))
                    .unwrap_or_default();
                    format!("{file_name}\n{}", body.chars().take(600).collect::<String>())
                } else {
                    format!("{file_name} .{clean_ext}")
                };
                Some(store.embed_document_f32(&snippet))
            } else {
                None
            };

            let pred_row_opt = if is_sortable_document_path(file_name) {
                let boxes_slice = doc_opt.map(|d| d.ocr_boxes.as_slice()).unwrap_or(&[]);
                if boxes_slice.is_empty() {
                    guard
                        .route_document_with_embedding(
                            file_name,
                            "",
                            doc_text,
                            None,
                            None,
                            file_emb.as_deref(),
                        )
                        .ok()
                } else {
                    let (paras, boxes) = ocr_boxes_to_paragraphs(boxes_slice);
                    guard
                        .route_document_with_embedding(
                            file_name,
                            "",
                            doc_text,
                            Some(&paras),
                            Some(&boxes),
                            file_emb.as_deref(),
                        )
                        .ok()
                }
            } else if has_semantic_taught {
                guard
                    .route_nondoc_with_personal(file_name, "", doc_text, file_emb.as_deref())
                    .ok()
                    .flatten()
                    .or_else(|| {
                        route_nondoc_metadata_only(file_name, &clean_ext, max_year, false)
                            .ok()
                            .flatten()
                    })
            } else {
                route_nondoc_metadata_only(file_name, &clean_ext, max_year, false)
                    .ok()
                    .flatten()
            };

            let Some(pred_row) = pred_row_opt else {
                continue;
            };
            evaluated_files += 1;
            conf_sum += pred_row.plan.confidence as f64;

            let pred_folder = pred_row.plan.target_folder.trim_matches('/').to_string();
            let actual_low = actual_folder.to_ascii_lowercase();
            let pred_low = pred_folder.to_ascii_lowercase();
            let actual_leaf = actual_low.rsplit('/').next().unwrap_or(&actual_low);
            let pred_leaf = pred_low.rsplit('/').next().unwrap_or(&pred_low);
            let is_match = !pred_row.plan.needs_review
                && (pred_low == actual_low
                    || pred_low.starts_with(&format!("{actual_low}/"))
                    || actual_low.starts_with(&format!("{pred_low}/"))
                    || (!actual_leaf.is_empty() && actual_leaf == pred_leaf));

            if pred_row.plan.needs_review {
                review_files += 1;
            } else {
                confident_files += 1;
                if is_match {
                    confident_correct += 1;
                }
            }
            if is_match {
                correct_files += 1;
            } else if mismatches.len() < 15 {
                let source_label = match pred_row.plan.route_source {
                    RouteSource::PersonalTrainer => "Learned",
                    RouteSource::ModernBase => "Built-in",
                    RouteSource::MediaExif => "Photo EXIF",
                    RouteSource::MetadataRule => "File Type",
                    RouteSource::ReviewFallback => "Needs Review",
                }
                .to_string();
                mismatches.push(SortAccuracyMismatchView {
                    rel_path: entry.rel_path.clone(),
                    actual_folder: actual_folder.clone(),
                    predicted_folder: pred_folder,
                    confidence: pred_row.plan.confidence,
                    source_label,
                });
            }

            let slot = per_folder_counts
                .entry(actual_folder)
                .or_insert((0, 0, is_taught));
            slot.0 += 1;
            if is_match {
                slot.1 += 1;
            }
        }

        let mut per_folder: Vec<FolderAccuracyView> = per_folder_counts
            .into_iter()
            .map(|(folder, (total, corr, taught))| {
                let desc = guard
                    .personal()
                    .folder_description(&folder)
                    .unwrap_or("")
                    .to_string();
                FolderAccuracyView {
                    folder,
                    description: desc,
                    taught,
                    total_files: total,
                    correct_files: corr,
                    accuracy_pct: if total > 0 {
                        (corr as f32 / total as f32) * 100.0
                    } else {
                        0.0
                    },
                }
            })
            .collect();
        per_folder.sort_by(|a, b| {
            b.taught
                .cmp(&a.taught)
                .then_with(|| b.total_files.cmp(&a.total_files))
                .then_with(|| a.folder.cmp(&b.folder))
        });
        per_folder.truncate(16);

        let overall_accuracy_pct = if evaluated_files > 0 {
            (correct_files as f32 / evaluated_files as f32) * 100.0
        } else {
            0.0
        };
        let confident_accuracy_pct = if confident_files > 0 {
            (confident_correct as f32 / confident_files as f32) * 100.0
        } else {
            0.0
        };
        let coverage_pct = if evaluated_files > 0 {
            (confident_files as f32 / evaluated_files as f32) * 100.0
        } else {
            0.0
        };
        let avg_confidence_pct = if evaluated_files > 0 {
            ((conf_sum / evaluated_files as f64) * 100.0) as f32
        } else {
            0.0
        };

        Ok(SortAccuracyReportView {
            evaluated_files,
            correct_files,
            confident_files,
            confident_correct,
            review_files,
            overall_accuracy_pct,
            confident_accuracy_pct,
            coverage_pct,
            avg_confidence_pct,
            per_folder,
            mismatches,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn propose_sort_plan(
        &self,
        subpath: &str,
        opts: SortPlanOptions,
    ) -> Result<SortPlanOutcome, EngineError> {
        let ext = ExtendedSortOptions {
            protect_bundles: false,
            ..ExtendedSortOptions::default()
        };
        self.propose_extended_sort_plan(subpath, opts, ext)
    }

    pub fn propose_extended_sort_plan(
        &self,
        subpath: &str,
        opts: SortPlanOptions,
        ext_opts: ExtendedSortOptions,
    ) -> Result<SortPlanOutcome, EngineError> {
        let store = self.index()?;
        let journal = self.journal()?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;

        let mut refresh_opts = self.default_refresh_options();
        if matches!(ext_opts.mode, SortMode::Photos | SortMode::NonDocs) {
            refresh_opts.tier1_only = true;
            refresh_opts.ocr_enabled = false;
        }
        if !ext_opts.skip_refresh_if_indexed || store.indexed_file_count() == 0 {
            store.refresh_index_with_options(subpath, &refresh_opts)?;
        }

        let all_inventory_paths = store.list_inventory_paths(".")?;
        let protected_bundles = if ext_opts.protect_bundles {
            detect_protected_bundles(&all_inventory_paths)
        } else {
            std::collections::BTreeSet::new()
        };
        let all_existing: HashSet<String> = all_inventory_paths.into_iter().collect();

        let active_entries = store.list_active_inventory_entries(subpath)?;
        let indexed_docs_map: HashMap<String, IndexedDocumentText> =
            if matches!(ext_opts.mode, SortMode::DocsOnly | SortMode::All) {
                store
                    .list_indexed_documents(subpath)?
                    .into_iter()
                    .map(|d| (d.rel_path.clone(), d))
                    .collect()
            } else {
                HashMap::new()
            };

        let mut folder_img_counts: HashMap<String, (usize, usize)> = HashMap::new();
        for e in &active_entries {
            if let Some((parent, _)) = e.rel_path.rsplit_once('/') {
                let slot = folder_img_counts
                    .entry(parent.to_ascii_lowercase())
                    .or_insert((0, 0));
                slot.0 += 1;
                if is_photo_or_raw_ext(&e.ext) {
                    slot.1 += 1;
                }
            }
        }
        let photo_album_dirs: HashSet<String> = folder_img_counts
            .into_iter()
            .filter_map(|(dir, (tot, imgs))| {
                (imgs >= 12 && tot > 0 && (imgs as f32 / tot as f32) >= 0.80).then_some(dir)
            })
            .collect();

        let norm_sub = if subpath == "." || subpath.is_empty() {
            String::new()
        } else {
            subpath.trim_matches('/').replace('\\', "/")
        };

        let is_system_skip = |rel: &str| -> bool {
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

        let max_year = current_utc_year();
        let mut rows: Vec<SortPreviewRow> = Vec::with_capacity(active_entries.len());
        let mut media_candidates: Vec<InventoryEntry> = Vec::new();
        let mut skipped_non_doc_count = 0usize;
        let mut touched_bundles: HashSet<String> = HashSet::new();
        let mut protected_bundle_files = 0usize;

        {
            let mut guard = router_lock
                .lock()
                .map_err(|_| EngineError::InvalidArgument("router lock poisoned".to_string()))?;
            let prev_keep = guard.config().keep_original_names;
            if prev_keep != opts.keep_original_names {
                let mut cfg = guard.config().clone();
                cfg.keep_original_names = opts.keep_original_names;
                guard.set_config(cfg);
            }
            let has_semantic_taught = guard.personal().has_semantic_profiles();
            let taught_folder_lows: Vec<String> = guard
                .personal()
                .folders()
                .iter()
                .map(|f| f.to_ascii_lowercase())
                .collect();

            let mut cached_embs: HashMap<String, Vec<f32>> = if has_semantic_taught {
                store.load_cached_doc_embeddings(subpath).unwrap_or_default()
            } else {
                HashMap::new()
            };

            if has_semantic_taught {
                let mut to_embed: Vec<(String, String)> = Vec::new();
                for entry in &active_entries {
                    if ext_opts.top_level_only {
                        let rel_within = if norm_sub.is_empty() {
                            entry.rel_path.as_str()
                        } else {
                            entry
                                .rel_path
                                .strip_prefix(&format!("{norm_sub}/"))
                                .unwrap_or(entry.rel_path.as_str())
                        };
                        if rel_within.contains('/') {
                            continue;
                        }
                    }
                    if find_enclosing_bundle(&entry.rel_path, &protected_bundles).is_some()
                        || is_system_skip(&entry.rel_path)
                    {
                        continue;
                    }
                    if !taught_folder_lows.is_empty() {
                        if let Some((parent, _)) = entry.rel_path.rsplit_once('/') {
                            let parent_low = parent.to_ascii_lowercase();
                            if taught_folder_lows
                                .iter()
                                .any(|tf| parent_low == *tf || parent_low.starts_with(&format!("{tf}/")))
                            {
                                continue;
                            }
                        }
                    }
                    let clean_ext = normalize_ext(&entry.ext);
                    if matches!(ext_opts.mode, SortMode::Photos)
                        || (is_media_lane_candidate_ext(&clean_ext)
                            && !is_ocr_image_extension(&clean_ext))
                    {
                        continue;
                    }
                    if cached_embs.contains_key(&entry.rel_path) {
                        continue;
                    }
                    let doc_text = indexed_docs_map
                        .get(&entry.rel_path)
                        .map(|d| d.text.as_str())
                        .unwrap_or("");
                    let snippet = if !doc_text.is_empty() {
                        format!(
                            "{}\n{}",
                            entry.rel_path,
                            doc_text.chars().take(600).collect::<String>()
                        )
                    } else if is_plain_text_preview_ext(&clean_ext)
                        && entry.size_bytes <= 1024 * 1024
                    {
                        let body = safe_resolve_under_root(
                            store.root(),
                            &entry.rel_path,
                            ResolveOptions::default(),
                        )
                        .ok()
                        .and_then(|(_, abs)| read_bounded_text_preview(&abs, 2048))
                        .unwrap_or_default();
                        format!("{}\n{}", entry.rel_path, body.chars().take(600).collect::<String>())
                    } else {
                        format!("{} .{}", entry.rel_path, clean_ext)
                    };
                    to_embed.push((entry.rel_path.clone(), snippet));
                }

                if !to_embed.is_empty() {
                    let workers = self.prefs.max_worker_threads.clamp(1, 4);
                    if workers > 1 && to_embed.len() >= 4 {
                        let chunk_sz = to_embed.len().div_ceil(workers);
                        let mut computed: Vec<(String, Vec<f32>)> =
                            Vec::with_capacity(to_embed.len());
                        std::thread::scope(|s| {
                            let mut handles = Vec::new();
                            for slice in to_embed.chunks(chunk_sz) {
                                handles.push(s.spawn(move || {
                                    slice
                                        .iter()
                                        .map(|(rp, snip)| (rp.clone(), store.embed_document_f32(snip)))
                                        .collect::<Vec<_>>()
                                }));
                            }
                            for h in handles {
                                if let Ok(part) = h.join() {
                                    computed.extend(part);
                                }
                            }
                        });
                        for (rp, vec) in computed {
                            cached_embs.insert(rp, vec);
                        }
                    } else {
                        for (rp, snip) in to_embed {
                            let vec = store.embed_document_f32(&snip);
                            cached_embs.insert(rp, vec);
                        }
                    }
                }
            }

            for entry in &active_entries {
                if ext_opts.top_level_only {
                    let rel_within = if norm_sub.is_empty() {
                        entry.rel_path.as_str()
                    } else {
                        entry
                            .rel_path
                            .strip_prefix(&format!("{norm_sub}/"))
                            .unwrap_or(entry.rel_path.as_str())
                    };
                    if rel_within.contains('/') {
                        continue;
                    }
                }

                if let Some(b_root) = find_enclosing_bundle(&entry.rel_path, &protected_bundles) {
                    touched_bundles.insert(b_root);
                    protected_bundle_files += 1;
                    continue;
                }

                if !taught_folder_lows.is_empty() {
                    if let Some((parent, _)) = entry.rel_path.rsplit_once('/') {
                        let parent_low = parent.to_ascii_lowercase();
                        if taught_folder_lows
                            .iter()
                            .any(|tf| parent_low == *tf || parent_low.starts_with(&format!("{tf}/")))
                        {
                            skipped_non_doc_count += 1;
                            continue;
                        }
                    }
                }

                if is_system_skip(&entry.rel_path) {
                    skipped_non_doc_count += 1;
                    continue;
                }

                let clean_ext = normalize_ext(&entry.ext);
                let doc_opt = indexed_docs_map.get(&entry.rel_path);
                let on_the_fly_doc = if doc_opt.is_none()
                    && matches!(ext_opts.mode, SortMode::DocsOnly | SortMode::All)
                    && is_sortable_document_path(&entry.rel_path)
                    && !is_ocr_image_extension(&clean_ext)
                    && entry.size_bytes > 0
                    && entry.size_bytes <= 12 * 1024 * 1024
                {
                    safe_resolve_under_root(
                        store.root(),
                        &entry.rel_path,
                        ResolveOptions::default(),
                    )
                    .ok()
                    .and_then(|(_, abs)| extract_document(&abs, &entry.rel_path).ok())
                } else {
                    None
                };
                let eff_hash = doc_opt
                    .map(|d| d.content_hash.as_str())
                    .filter(|h| !h.is_empty())
                    .or_else(|| {
                        on_the_fly_doc
                            .as_ref()
                            .map(|d| d.content_hash.as_str())
                            .filter(|h| !h.is_empty())
                    })
                    .unwrap_or(entry.content_hash.as_str());

                if !eff_hash.is_empty() {
                    if let Some(p_pred) =
                        guard
                            .personal()
                            .predict(&entry.rel_path, eff_hash, "", None, None)
                    {
                        if p_pred.from_exact_feedback {
                            if let Ok(fb_row) =
                                guard.route_document(&entry.rel_path, eff_hash, "", None, None)
                            {
                                rows.push(fb_row);
                                continue;
                            }
                        }
                    }
                }

                let in_album = entry
                    .rel_path
                    .rsplit_once('/')
                    .map(|(p, _)| photo_album_dirs.contains(&p.to_ascii_lowercase()))
                    .unwrap_or(false);
                let doc_text = doc_opt
                    .map(|d| d.text.as_str())
                    .or_else(|| on_the_fly_doc.as_ref().map(|d| d.cleaned_text.as_str()))
                    .unwrap_or("");
                let (has_ocr_text, _) = has_sufficient_text(doc_text, 40);
                let file_emb: Option<&[f32]> = if has_semantic_taught {
                    cached_embs.get(&entry.rel_path).map(Vec::as_slice)
                } else {
                    None
                };

                match ext_opts.mode {
                    SortMode::DocsOnly => {
                        if !is_sortable_document_path(&entry.rel_path) {
                            skipped_non_doc_count += 1;
                            continue;
                        }
                        let boxes_slice = doc_opt
                            .map(|d| d.ocr_boxes.as_slice())
                            .unwrap_or(&[]);
                        let row = if boxes_slice.is_empty() {
                            guard.route_document_with_embedding(
                                &entry.rel_path,
                                eff_hash,
                                doc_text,
                                None,
                                None,
                                file_emb,
                            )?
                        } else {
                            let (paras, boxes) = ocr_boxes_to_paragraphs(boxes_slice);
                            guard.route_document_with_embedding(
                                &entry.rel_path,
                                eff_hash,
                                doc_text,
                                Some(&paras),
                                Some(&boxes),
                                file_emb,
                            )?
                        };
                        rows.push(row);
                    }
                    SortMode::Photos => {
                        if is_media_lane_candidate_ext(&clean_ext) {
                            media_candidates.push(entry.clone());
                        } else {
                            skipped_non_doc_count += 1;
                        }
                    }
                    SortMode::NonDocs => {
                        if let Some(prow) = guard.route_nondoc_with_personal(
                            &entry.rel_path,
                            eff_hash,
                            doc_text,
                            file_emb,
                        )? {
                            rows.push(prow);
                        } else if let Some(nrow) = route_nondoc_metadata_only(
                            &entry.rel_path,
                            &clean_ext,
                            max_year,
                            ext_opts.include_code_and_data,
                        )? {
                            rows.push(nrow);
                        } else {
                            skipped_non_doc_count += 1;
                        }
                    }
                    SortMode::All => {
                        let is_raster_img = is_ocr_image_extension(&clean_ext);
                        if is_sortable_document_path(&entry.rel_path)
                            && (!is_raster_img || (has_ocr_text && !in_album))
                        {
                            let boxes_slice = doc_opt
                                .map(|d| d.ocr_boxes.as_slice())
                                .unwrap_or(&[]);
                            let row = if boxes_slice.is_empty() {
                                guard.route_document_with_embedding(
                                    &entry.rel_path,
                                    eff_hash,
                                    doc_text,
                                    None,
                                    None,
                                    file_emb,
                                )?
                            } else {
                                let (paras, boxes) = ocr_boxes_to_paragraphs(boxes_slice);
                                guard.route_document_with_embedding(
                                    &entry.rel_path,
                                    eff_hash,
                                    doc_text,
                                    Some(&paras),
                                    Some(&boxes),
                                    file_emb,
                                )?
                            };
                            rows.push(row);
                        } else if !is_media_lane_candidate_ext(&clean_ext)
                            && has_semantic_taught
                        {
                            if let Some(prow) = guard.route_nondoc_with_personal(
                                &entry.rel_path,
                                eff_hash,
                                doc_text,
                                file_emb,
                            )? {
                                rows.push(prow);
                            } else if let Some(nrow) = route_nondoc_metadata_only(
                                &entry.rel_path,
                                &clean_ext,
                                max_year,
                                ext_opts.include_code_and_data,
                            )? {
                                rows.push(nrow);
                            } else {
                                skipped_non_doc_count += 1;
                            }
                        } else if is_media_lane_candidate_ext(&clean_ext) {
                            media_candidates.push(entry.clone());
                        } else if let Some(nrow) = route_nondoc_metadata_only(
                            &entry.rel_path,
                            &clean_ext,
                            max_year,
                            ext_opts.include_code_and_data,
                        )? {
                            rows.push(nrow);
                        } else {
                            skipped_non_doc_count += 1;
                        }
                    }
                }
            }

            if prev_keep != opts.keep_original_names {
                let mut cfg = guard.config().clone();
                cfg.keep_original_names = prev_keep;
                guard.set_config(cfg);
            }
        }

        if !media_candidates.is_empty() {
            let mut media_opts = ext_opts.media.clone();
            media_opts.max_year = max_year;
            let metas =
                store.load_or_extract_media_headers(&media_candidates, &photo_album_dirs, max_year)?;
            let mut media_rows = route_media_batch(&metas, &media_opts)?;
            if ext_opts.mode == SortMode::Photos {
                media_rows.retain(|r| r.plan.base_category != BaseCategory::Videos);
            }
            rows.extend(media_rows);
        }

        rows.sort_by(|a, b| a.old_path.cmp(&b.old_path));

        let mut occupied = all_existing;
        for r in &rows {
            if !r.old_path.eq_ignore_ascii_case(&r.proposed_path) {
                occupied.remove(&r.old_path);
            }
        }
        disambiguate_rows_lockstep(&mut rows, &occupied);

        if let Some(ref csv_path) = opts.csv_out {
            export_dry_run_csv(&rows, csv_path)?;
        }

        let mut auto_routed_count = 0usize;
        let mut personal_routed_count = 0usize;
        let mut review_count = 0usize;
        let mut unchanged_in_place_count = 0usize;
        let mut ops: Vec<PlannedOperationV2> = Vec::new();

        for r in &rows {
            if r.plan.needs_review {
                review_count += 1;
            } else {
                auto_routed_count += 1;
                if r.plan.route_source == RouteSource::PersonalTrainer {
                    personal_routed_count += 1;
                }
            }

            let cur_parent = r
                .old_path
                .rsplit_once('/')
                .map(|(p, _)| p)
                .unwrap_or("");
            if cur_parent.eq_ignore_ascii_case(&r.plan.target_folder)
                && (opts.keep_original_names || r.old_path.eq_ignore_ascii_case(&r.proposed_path))
            {
                unchanged_in_place_count += 1;
                continue;
            }

            if !opts.create_manifest {
                continue;
            }
            if r.plan.needs_review && !opts.stage_review_queue {
                continue;
            }
            if r.old_path.eq_ignore_ascii_case(&r.proposed_path) {
                continue;
            }
            let reason = format!(
                "{:?} ({:.0}%)",
                r.plan.route_source,
                r.plan.confidence * 100.0
            );
            let op = journal.build_operation_from_disk(
                OperationKind::Move,
                &r.old_path,
                &r.proposed_path,
                None,
                reason,
                r.plan.confidence,
            )?;
            ops.push(op);
        }

        let manifest = if opts.create_manifest && !ops.is_empty() {
            Some(journal.save_manifest(ManifestKind::BatchSort, ops)?)
        } else {
            None
        };

        let _ = std::hint::black_box(RoutePlanV2::validate);

        Ok(SortPlanOutcome {
            rows,
            manifest,
            auto_routed_count,
            personal_routed_count,
            review_count,
            unchanged_in_place_count,
            skipped_non_doc_count,
            protected_bundle_count: touched_bundles.len(),
            protected_bundle_files,
        })
    }

    pub fn record_routing_feedback(
        &self,
        rel_path: &str,
        chosen_folder: &str,
        source: &str,
    ) -> Result<FeedbackReceipt, EngineError> {
        let store = self.index()?;
        let personal_dir = self
            .personal_model_dir
            .as_ref()
            .ok_or(EngineError::NoRoot)?;
        let router_lock = self.router.as_ref().ok_or(EngineError::NoRoot)?;

        let (norm_rel, abs_path) =
            safe_resolve_under_root(store.root(), rel_path, ResolveOptions::default())?;
        let norm_chosen = validate_relative_path(chosen_folder, ResolveOptions::default())?;

        let indexed_opt = match store.get_indexed_document(&norm_rel)? {
            Some(found) => Some(found),
            None => {
                let refresh_opts = self.default_refresh_options();
                let _ = store.refresh_index_with_options(&norm_rel, &refresh_opts);
                store.get_indexed_document(&norm_rel)?
            }
        };
        let (content_hash, text, ocr_boxes) = if let Some(doc) = indexed_opt {
            (doc.content_hash, doc.text, doc.ocr_boxes)
        } else {
            let doc = extract_document(&abs_path, &norm_rel)?;
            (doc.content_hash, doc.cleaned_text, Vec::new())
        };
        let (paras_vec, boxes_vec) = if ocr_boxes.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            ocr_boxes_to_paragraphs(&ocr_boxes)
        };
        let paras_opt = (!paras_vec.is_empty()).then_some(paras_vec.as_slice());
        let boxes_opt = (!boxes_vec.is_empty()).then_some(boxes_vec.as_slice());

        let mut guard = router_lock
            .lock()
            .map_err(|_| EngineError::InvalidArgument("router lock poisoned".to_string()))?;
        let current_pred = guard
            .route_document(&norm_rel, &content_hash, &text, paras_opt, boxes_opt)?
            .plan
            .target_folder;

        insert_routing_feedback_row(
            store.db_path(),
            &norm_rel,
            &content_hash,
            &current_pred,
            &norm_chosen,
            source,
        )?;
        let update_ms = guard.personal_mut().apply_feedback_update(
            &norm_rel,
            &content_hash,
            &text,
            paras_opt,
            boxes_opt,
            &current_pred,
            &norm_chosen,
            source,
        )?;
        guard.personal().save_artifacts(personal_dir)?;

        Ok(FeedbackReceipt {
            rel_path: norm_rel,
            predicted_folder: current_pred,
            chosen_folder: norm_chosen,
            source: source.to_string(),
            update_ms,
        })
    }

    pub fn apply_manifest(
        &self,
        manifest_id: &str,
        expected_sha256: &str,
    ) -> Result<ExecutionReceipt, EngineError> {
        self.index()?.close_read_connection();
        let receipt = self.journal()?.apply_manifest(manifest_id, expected_sha256)?;
        let moves: Vec<(String, String)> = receipt
            .operations
            .iter()
            .filter(|op| {
                matches!(
                    op.op,
                    OperationKind::Move | OperationKind::Rename | OperationKind::Quarantine
                )
            })
            .map(|op| (op.old_rel_path.clone(), op.new_rel_path.clone()))
            .collect();
        if !moves.is_empty() {
            let _ = self.index()?.sync_moved_paths(&moves);
        }
        Ok(receipt)
    }

    pub fn undo_transaction(&self, tx_id: &str) -> Result<UndoReceipt, EngineError> {
        self.index()?.close_read_connection();
        let was_batch_sort = matches!(
            self.journal()?.manifest_kind_for_tx(tx_id)?,
            Some(ManifestKind::BatchSort)
        );
        let receipt = self.journal()?.undo_transaction(tx_id)?;
        let restored_moves: Vec<(String, String)> = receipt
            .operations
            .iter()
            .filter(|op| matches!(op.op, OperationKind::Move | OperationKind::Rename))
            .map(|op| (op.reverted_from.clone(), op.restored_to.clone()))
            .collect();
        if !restored_moves.is_empty() {
            let _ = self.index()?.sync_moved_paths(&restored_moves);
        }
        let mut fast_opts = self.default_refresh_options();
        fast_opts.ocr_enabled = false;
        for op in &receipt.operations {
            if op.op == OperationKind::Quarantine {
                let _ = self
                    .index()?
                    .refresh_index_with_options(&op.restored_to, &fast_opts);
            }
        }

        if was_batch_sort {
            if let (Ok(store), Some(personal_dir), Some(router_lock)) = (
                self.index(),
                self.personal_model_dir.as_ref(),
                self.router.as_ref(),
            ) {
                if let Ok(mut guard) = router_lock.lock() {
                    let mut updated = false;
                    for op in &receipt.operations {
                        if op.op != OperationKind::Move {
                            continue;
                        }
                        let predicted_folder = op
                            .reverted_from
                            .rsplit_once('/')
                            .map(|(p, _)| p)
                            .unwrap_or("");
                        let restored_folder = op
                            .restored_to
                            .rsplit_once('/')
                            .map(|(p, _)| p)
                            .unwrap_or(".");
                        if let Ok((norm_rel, abs_path)) = safe_resolve_under_root(
                            store.root(),
                            &op.restored_to,
                            ResolveOptions::default(),
                        ) {
                            if let Ok(doc) = extract_document(&abs_path, &norm_rel) {
                                let _ = insert_routing_feedback_row(
                                    store.db_path(),
                                    &norm_rel,
                                    &doc.content_hash,
                                    predicted_folder,
                                    restored_folder,
                                    "undo_revert",
                                );
                                let _ = guard.personal_mut().apply_feedback_update(
                                    &norm_rel,
                                    &doc.content_hash,
                                    &doc.cleaned_text,
                                    None,
                                    None,
                                    predicted_folder,
                                    restored_folder,
                                    "undo_revert",
                                );
                                updated = true;
                            }
                        }
                    }
                    if updated {
                        let _ = guard.personal().save_artifacts(personal_dir);
                    }
                }
            }
        }

        Ok(receipt)
    }

    pub fn list_journal(&self, limit: usize) -> Result<Vec<JournalEntryView>, EngineError> {
        Ok(self.journal()?.list_journal(limit)?)
    }

    pub fn list_manifests(&self, limit: usize) -> Result<Vec<ManifestSummaryView>, EngineError> {
        Ok(self.journal()?.list_manifests(limit)?)
    }

    pub fn list_journal_transactions(
        &self,
        limit: usize,
    ) -> Result<Vec<JournalTxView>, EngineError> {
        let rows = self.list_journal(limit.saturating_mul(20).max(100))?;
        let mut order: Vec<String> = Vec::new();
        let mut grouped: HashMap<String, JournalTxView> = HashMap::new();
        for row in rows {
            if let Some(entry) = grouped.get_mut(&row.tx_id) {
                entry.op_count += 1;
                if row.status == "ROLLED_BACK" {
                    entry.status = "undone".to_string();
                }
            } else {
                let status = if row.status == "ROLLED_BACK" {
                    "undone".to_string()
                } else {
                    "applied".to_string()
                };
                let summary = if row.op == "TAG" {
                    format!(
                        "Tag {} as {}",
                        row.old_rel_path,
                        row.tag_value.as_deref().unwrap_or("")
                    )
                } else {
                    format!("{} -> {}", row.old_rel_path, row.new_rel_path)
                };
                order.push(row.tx_id.clone());
                grouped.insert(
                    row.tx_id.clone(),
                    JournalTxView {
                        tx_id: row.tx_id,
                        manifest_id: row.manifest_id,
                        timestamp: row.timestamp,
                        status,
                        op_count: 1,
                        summary,
                    },
                );
            }
        }
        let mut out = Vec::with_capacity(order.len().min(limit));
        for tx_id in order.into_iter().take(limit) {
            if let Some(v) = grouped.remove(&tx_id) {
                out.push(v);
            }
        }
        Ok(out)
    }

    pub fn workspace_status(&self) -> WorkspaceStatusView {
        let (root, indexed_files, db_size_bytes, embedder_mode) = if let Some(ref store) = self.index {
            let count = store.list_inventory_paths(".").map(|v| v.len()).unwrap_or(0);
            let db_bytes = std::fs::metadata(store.db_path())
                .map(|m| m.len())
                .unwrap_or(0);
            (
                Some(store.root().to_string_lossy().to_string()),
                count,
                db_bytes,
                store.embedder_mode().to_string(),
            )
        } else {
            (None, 0, 0, String::new())
        };
        let turbo_helper_available = discover_ntfs_helper_exe().is_some();
        WorkspaceStatusView {
            root,
            indexed_files,
            db_size_bytes,
            has_brain: self.has_command_brain(),
            has_base_router: self.has_base_router(),
            embedder_mode,
            personal_folder_count: self.personal_folder_count(),
            turbo_helper_available,
            use_app_data_db: self.use_app_data_db,
            prefs: self.prefs.clone(),
        }
    }

    pub fn open_file_os(&self, rel_path: &str) -> Result<String, EngineError> {
        let store = self.index()?;
        let (norm_rel, abs_path) = validate_ui_open_target(store.root(), rel_path)?;
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            use windows::Win32::UI::Shell::ShellExecuteW;
            use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
            use windows::core::{PCWSTR, w};

            let raw = abs_path.to_string_lossy();
            let clean = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
            let wide: Vec<u16> = std::ffi::OsStr::new(clean)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let rc = unsafe {
                ShellExecuteW(
                    None,
                    w!("open"),
                    PCWSTR(wide.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    SW_SHOWNORMAL,
                )
            };
            if (rc.0 as isize) <= 32 {
                return Err(EngineError::InvalidArgument(format!(
                    "Windows failed to open {norm_rel} (code {})",
                    rc.0 as isize
                )));
            }
        }
        #[cfg(not(windows))]
        let _ = abs_path;
        Ok(norm_rel)
    }

    pub fn reveal_in_explorer_os(&self, rel_path: &str) -> Result<String, EngineError> {
        let store = self.index()?;
        let (norm_rel, abs_path) =
            safe_resolve_under_root(store.root(), rel_path, ResolveOptions::default())?;
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let raw = abs_path.to_string_lossy();
            let clean = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
            let arg = format!("/select,\"{clean}\"");
            std::process::Command::new("explorer.exe")
                .raw_arg(arg)
                .creation_flags(0x0800_0000)
                .spawn()
                .map_err(|e| EngineError::InvalidArgument(format!("explorer launch failed: {e}")))?;
        }
        #[cfg(not(windows))]
        let _ = abs_path;
        Ok(norm_rel)
    }

    fn resolve_location_for_root(
        &self,
        root: &str,
        use_app_data_db: bool,
    ) -> Result<IndexLocation, EngineError> {
        if use_app_data_db {
            Ok(IndexLocation::CustomDb(default_app_data_db_path(root)?))
        } else {
            Ok(IndexLocation::InsideRoot)
        }
    }

    fn switch_workspace(
        &mut self,
        root: &str,
        use_app_data_db: bool,
        use_turbo_ntfs: bool,
    ) -> Result<(), EngineError> {
        let mut prefs = self.prefs.clone();
        prefs.turbo_ntfs_enabled = use_turbo_ntfs;
        let location = self.resolve_location_for_root(root, use_app_data_db)?;
        let opened = Self::open_with_cached_models(
            root,
            location,
            prefs.clone(),
            self.svd_dir.as_deref(),
            self.router_v2_dir.as_deref(),
            self.shared_embedder.clone(),
            self.brain.is_none(),
        )?;
        self.prefs = prefs;
        self.use_app_data_db = use_app_data_db;
        self.index = opened.index;
        self.journal = opened.journal;
        if self.shared_embedder.is_none() {
            self.shared_embedder = opened.shared_embedder;
        }
        self.personal_model_dir = opened.personal_model_dir;
        self.router = opened.router;
        if self.brain.is_none() {
            self.brain_v2_dir = opened.brain_v2_dir;
            self.brain = opened.brain;
        }
        Ok(())
    }

    pub fn handle_command(&mut self, cmd: EngineCommand) -> EngineEvent {
        match cmd {
            EngineCommand::OpenWorkspace {
                root,
                use_app_data_db,
                use_turbo_ntfs,
            } => match self.switch_workspace(&root, use_app_data_db, use_turbo_ntfs) {
                Ok(()) => EngineEvent::WorkspaceStatus(self.workspace_status()),
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::GetWorkspaceStatus => {
                EngineEvent::WorkspaceStatus(self.workspace_status())
            }
            EngineCommand::FastScanRoot {
                root,
                use_turbo_ntfs,
            } => {
                let already_open = self
                    .index
                    .as_ref()
                    .and_then(|s| canonicalize_root(&root).ok().map(|c| c == s.root()))
                    .unwrap_or(false);
                if !already_open {
                    let use_app_data = self.use_app_data_db;
                    if let Err(e) = self.switch_workspace(&root, use_app_data, use_turbo_ntfs) {
                        return EngineEvent::Error(e.to_string());
                    }
                }
                let mut opts = self.default_refresh_options();
                opts.use_turbo_ntfs = use_turbo_ntfs;
                opts.tier1_only = true;
                match self.refresh_index_with_options(".", &opts) {
                    Ok(m) => EngineEvent::ScanProgress {
                        files_seen: m.total_files,
                        mode: m.scan_mode,
                        elapsed_ms: m.elapsed_ms,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ScanRoot {
                root,
                use_turbo_ntfs,
            } => {
                let already_open = self
                    .index
                    .as_ref()
                    .and_then(|s| canonicalize_root(&root).ok().map(|c| c == s.root()))
                    .unwrap_or(false);
                if !already_open {
                    let use_app_data = self.use_app_data_db;
                    if let Err(e) = self.switch_workspace(&root, use_app_data, use_turbo_ntfs) {
                        return EngineEvent::Error(e.to_string());
                    }
                }
                let mut opts = self.default_refresh_options();
                opts.use_turbo_ntfs = use_turbo_ntfs;
                match self.refresh_index_with_options(".", &opts) {
                    Ok(m) => EngineEvent::ScanProgress {
                        files_seen: m.total_files,
                        mode: m.scan_mode,
                        elapsed_ms: m.elapsed_ms,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::GetDriveMap {
                subpath,
                use_turbo_ntfs,
            } => {
                let mut opts = self.default_refresh_options();
                opts.use_turbo_ntfs = use_turbo_ntfs;
                let cached_map = self
                    .index
                    .as_ref()
                    .and_then(|s| s.build_drive_map_from_index(&subpath, 200).ok().flatten());
                let map_res = match cached_map {
                    Some(m) => Ok(m),
                    None => self.drive_map(&subpath, 200, &opts),
                };
                match map_res {
                    Ok(map) => {
                        let bundle_roots: HashSet<String> = self
                            .index
                            .as_ref()
                            .and_then(|s| s.list_inventory_paths(".").ok())
                            .map(|paths| detect_protected_bundles(&paths).into_iter().collect())
                            .unwrap_or_default();
                        let folders = map
                            .folders
                            .into_iter()
                            .map(|f| {
                                let is_bundle = bundle_roots.contains(&f.folder);
                                DriveFolderView {
                                    rel_path: f.folder,
                                    file_count: f.file_count,
                                    total_bytes: f.total_bytes,
                                    excluded_files: usize::from(f.is_excluded),
                                    is_bundle,
                                }
                            })
                            .collect();
                        EngineEvent::DriveMapReady {
                            scan_mode: map.scan_mode,
                            total_files: map.total_files,
                            total_bytes: map.total_bytes,
                            excluded_files: map.excluded_files,
                            excluded_bytes: map.excluded_bytes,
                            doc_files: map.doc_files,
                            folders,
                            elapsed_ms: map.elapsed_ms,
                            fallback_note: map.fallback_note,
                        }
                    }
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ListScannedFiles {
                subpath,
                filter,
                offset,
                limit,
            } => match self.list_scanned_files(&subpath, filter.as_deref(), offset, limit) {
                Ok((total_count, files)) => EngineEvent::ScannedFilesList {
                    subpath,
                    total_count,
                    files,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ListFolderChildren {
                parent_rel_path,
                include_excluded,
            } => match self.list_folder_children(&parent_rel_path, include_excluded) {
                Ok((folders, files, total_files_in_dir)) => EngineEvent::FolderChildrenReady {
                    parent_rel_path,
                    folders,
                    files,
                    total_files_in_dir,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::PreviewFile {
                rel_path,
                max_chars,
            } => match self.preview_file(&rel_path, max_chars) {
                Ok(view) => EngineEvent::FilePreviewReady(view),
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::Search(q) => match self.search_files(&q) {
                Ok(resp) => EngineEvent::SearchResults {
                    query: resp.query,
                    hits: resp.hits.into_iter().map(SearchHitView::from).collect(),
                    elapsed_ms: resp.elapsed_ms,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ParseCommand { text } => match self.propose_command_plan(&text) {
                Ok(out) => EngineEvent::CommandParsed {
                    plan: out.plan,
                    confidence: out.confidence,
                    resolved_path: out.resolved_source,
                    manifest: out.manifest,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ExecuteCommandPreview { text } => {
                match self.execute_command_preview(&text) {
                    Ok(rep) => EngineEvent::CommandPreviewReady {
                        plan: rep.outcome.plan,
                        confidence: rep.outcome.confidence,
                        backend: rep.backend,
                        parse_ms: rep.parse_ms,
                        resolved_path: rep.outcome.resolved_source,
                        manifest: rep.outcome.manifest,
                        search_hits: rep
                            .search_response
                            .map(|r| r.hits.into_iter().map(SearchHitView::from).collect())
                            .unwrap_or_default(),
                        summary_sentences: rep
                            .summary
                            .map(|s| s.sentences)
                            .unwrap_or_default(),
                        dedup_clusters: rep.dedup_clusters,
                        undo_tx_id: rep.undo_tx_id,
                        note: rep.note,
                        disambiguation_files: rep.disambiguation_files,
                        disambiguation_folders: rep.disambiguation_folders,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ProposeDedup { subpath } => {
                match self.propose_dedup_quarantine_plan(&subpath) {
                    Ok(out) => EngineEvent::CommandParsed {
                        plan: ActionPlanV2::FlagDups {
                            folder_slot: None,
                            folder: Some(subpath),
                        },
                        confidence: 1.0,
                        resolved_path: None,
                        manifest: out.manifest,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ScanDuplicates { subpath } => {
                let force_refresh = self
                    .index
                    .as_ref()
                    .map(|s| s.indexed_file_count() == 0)
                    .unwrap_or(true);
                match self.propose_dedup_quarantine_plan_with_refresh(&subpath, force_refresh) {
                    Ok(out) => {
                        let op_sizes: HashMap<String, u64> = out
                            .manifest
                            .as_ref()
                            .map(|m| {
                                m.operations
                                    .iter()
                                    .map(|op| (op.old_rel_path.clone(), op.size_bytes))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let mut total_reclaim = 0u64;
                        let clusters = out
                            .report
                            .clusters
                            .into_iter()
                            .map(|c| {
                                let bytes: u64 = c
                                    .duplicate_paths
                                    .iter()
                                    .map(|p| op_sizes.get(p).copied().unwrap_or(0))
                                    .sum();
                                total_reclaim = total_reclaim.saturating_add(bytes);
                                DedupClusterView {
                                    keep_path: c.primary_path,
                                    duplicate_paths: c.duplicate_paths,
                                    reason: format!("{} ({})", c.relation, c.reason),
                                    similarity: if c.relation == "exact" { 1.0 } else { 0.9 },
                                    reclaimable_bytes: bytes,
                                }
                            })
                            .collect();
                        EngineEvent::DedupPreviewReady {
                            clusters,
                            template_siblings_blocked: out.report.template_siblings_blocked,
                            reclaimable_bytes: total_reclaim,
                            manifest: out.manifest,
                        }
                    }
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ApplyManifest {
                manifest_id,
                expected_sha256,
            } => match self.apply_manifest(&manifest_id, &expected_sha256) {
                Ok(r) => EngineEvent::ManifestApplied {
                    tx_id: r.tx_id,
                    op_count: r.applied_count,
                    elapsed_ms: r.elapsed_ms,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::UndoTransaction { tx_id } => match self.undo_transaction(&tx_id) {
                Ok(r) => EngineEvent::TransactionUndone {
                    tx_id: r.tx_id,
                    restored_count: r.restored_count,
                    elapsed_ms: r.elapsed_ms,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ListJournal { limit } => match self.list_journal_transactions(limit) {
                Ok(entries) => EngineEvent::JournalHistory { entries },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::OpenFile { rel_path } => match self.open_file_os(&rel_path) {
                Ok(norm) => EngineEvent::FileOpened {
                    rel_path: norm,
                    revealed: false,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::RevealInExplorer { rel_path } => {
                match self.reveal_in_explorer_os(&rel_path) {
                    Ok(norm) => EngineEvent::FileOpened {
                        rel_path: norm,
                        revealed: true,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::UpdatePrefs(prefs) => {
                self.set_prefs(prefs);
                EngineEvent::WorkspaceStatus(self.workspace_status())
            }
            EngineCommand::ProposeSort { subpath } => {
                match self.propose_sort_plan(
                    &subpath,
                    SortPlanOptions {
                        create_manifest: true,
                        keep_original_names: false,
                        stage_review_queue: false,
                        csv_out: None,
                    },
                ) {
                    Ok(out) => EngineEvent::SortPreview {
                        decisions: out.rows.into_iter().map(|r| r.plan).collect(),
                        manifest: out.manifest,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::RunExtendedSort {
                subpath,
                mode,
                keep_original_names,
                top_level_only,
                group_events,
                event_gap_hours,
                split_raw,
                by_camera,
            } => {
                let engine_mode = match mode {
                    SortModeDto::DocsOnly => SortMode::DocsOnly,
                    SortModeDto::Photos => SortMode::Photos,
                    SortModeDto::NonDocs => SortMode::NonDocs,
                    SortModeDto::All => SortMode::All,
                };
                let mut ext_opts = ExtendedSortOptions {
                    mode: engine_mode,
                    top_level_only,
                    protect_bundles: true,
                    include_code_and_data: false,
                    skip_refresh_if_indexed: true,
                    ..ExtendedSortOptions::default()
                };
                ext_opts.media.group_events = group_events;
                ext_opts.media.event_gap_hours = event_gap_hours.max(1);
                ext_opts.media.split_raw = split_raw;
                ext_opts.media.by_camera = by_camera;
                match self.propose_extended_sort_plan(
                    &subpath,
                    SortPlanOptions {
                        create_manifest: true,
                        keep_original_names,
                        stage_review_queue: false,
                        csv_out: None,
                    },
                    ext_opts,
                ) {
                    Ok(out) => {
                        let rows = out
                            .rows
                            .into_iter()
                            .map(|r| {
                                let source_label = match r.plan.route_source {
                                    RouteSource::PersonalTrainer => "Learned",
                                    RouteSource::ModernBase => "Built-in",
                                    RouteSource::MediaExif => "Photo EXIF",
                                    RouteSource::MetadataRule => "File Type",
                                    RouteSource::ReviewFallback => "Needs Review",
                                }
                                .to_string();
                                let review_reason = if r.plan.needs_review {
                                    if r.plan.confidence <= 0.01 {
                                        "no readable text or unsupported scan".to_string()
                                    } else {
                                        "low confidence".to_string()
                                    }
                                } else {
                                    String::new()
                                };
                                SortRowView {
                                    old_path: r.old_path,
                                    proposed_path: r.proposed_path,
                                    confidence: r.plan.confidence,
                                    source_label,
                                    needs_review: r.plan.needs_review,
                                    review_reason,
                                    iso_date: r.plan.iso_date,
                                    base_category: format!("{:?}", r.plan.base_category),
                                }
                            })
                            .collect();
                        EngineEvent::ExtendedSortPreview {
                            rows,
                            manifest: out.manifest,
                            auto_routed_count: out.auto_routed_count,
                            personal_routed_count: out.personal_routed_count,
                            review_count: out.review_count,
                            unchanged_in_place_count: out.unchanged_in_place_count,
                            protected_bundle_count: out.protected_bundle_count,
                            protected_bundle_files: out.protected_bundle_files,
                        }
                    }
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::TrainPersonalFolders { root } => {
                if self.index.is_none() {
                    let use_app_data = self.use_app_data_db;
                    let turbo = self.prefs.turbo_ntfs_enabled;
                    let _ = self.switch_workspace(&root, use_app_data, turbo);
                }
                match self.train_personal_folders(None) {
                    Ok(rep) => EngineEvent::PersonalTrainerReady {
                        folder_count: rep.folder_count,
                        file_count: rep.file_count,
                        elapsed_ms: rep.elapsed_ms,
                    },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::TeachFolder {
                folder_rel_path,
                description,
            } => match self.teach_folder(&folder_rel_path, &description) {
                Ok((folder, total_taught, elapsed_ms)) => EngineEvent::FolderTaught {
                    folder,
                    total_taught,
                    elapsed_ms,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ForgetFolder { folder_rel_path } => {
                match self.forget_folder(&folder_rel_path) {
                    Ok(folders) => EngineEvent::TaughtFoldersList { folders },
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ListTaughtFolders => EngineEvent::TaughtFoldersList {
                folders: self.list_taught_folders(),
            },
            EngineCommand::CheckSortAccuracy { subpath } => {
                match self.check_sort_accuracy(&subpath) {
                    Ok(rep) => EngineEvent::SortAccuracyReady(rep),
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
            EngineCommand::ResetMemory { scope } => match self.reset_memory(scope) {
                Ok((cleared_folders, cleared_files)) => EngineEvent::MemoryReset {
                    scope,
                    cleared_folders,
                    cleared_files,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::SummarizeFile { rel_path } => match self.summarize_file(&rel_path, 4) {
                Ok(res) => EngineEvent::FileSummary {
                    rel_path: res.rel_path,
                    sentences: res.sentences,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::RecordFeedback {
                rel_path,
                chosen_folder,
            } => match self.record_routing_feedback(&rel_path, &chosen_folder, "review_queue") {
                Ok(rec) => EngineEvent::PersonalTrainerReady {
                    folder_count: self.personal_folder_count(),
                    file_count: 1,
                    elapsed_ms: rec.update_ms,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
        }
    }
}
