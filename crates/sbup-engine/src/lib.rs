use std::env;
use std::path::{Path, PathBuf};

use sbup_api::{EngineCommand, EngineEvent, SearchHitView, SearchQuery, UiPrefs};
use sbup_contracts::{
    AbstainReason, ActionPlanV2, CannotAnswerReason, DryRunManifestV2, ManifestKind, OperationKind,
    PlannedOperationV2,
};
use sbup_extract::{ExtractError, extract_document};
use sbup_index::{
    CandidateSlots, DedupReport, IndexError, IndexLocation, IndexStore, ScanMetrics,
    SearchResponse,
};
use sbup_journal::{
    ExecutionReceipt, JournalEntryView, JournalError, ManifestSummaryView, UndoJournalManager,
    UndoReceipt, generate_id,
};
use sbup_ntfs::{
    INTERNAL_QUARANTINE_DIR, NtfsGuardError, ResolveOptions, canonicalize_root,
    safe_resolve_under_root, sanitize_filename_slug, validate_open_file_target,
    validate_relative_path,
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
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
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

pub fn discover_default_svd_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("../../models/svd_128d"),
        manifest_dir.join("../../../scratch-hybrid-file-search/artifacts/svd_128d"),
    ];
    for cand in candidates {
        if cand.join("svd_vocab.json").is_file() && cand.join("svd_projector.safetensors").is_file()
        {
            return Some(cand);
        }
    }
    None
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

pub fn build_airgapped_slot_prompt(command: &str, slots: &CandidateSlots) -> String {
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
    index: Option<IndexStore>,
    journal: Option<UndoJournalManager>,
    svd_dir: Option<PathBuf>,
}

impl SbupEngine {
    pub fn new(prefs: UiPrefs) -> Self {
        Self {
            prefs,
            index: None,
            journal: None,
            svd_dir: discover_default_svd_dir(),
        }
    }

    pub fn open(
        root: impl AsRef<Path>,
        location: IndexLocation,
        prefs: UiPrefs,
        svd_dir: Option<&Path>,
    ) -> Result<Self, EngineError> {
        let resolved_svd = svd_dir.map(Path::to_path_buf).or_else(discover_default_svd_dir);
        let store = IndexStore::open(&root, location, resolved_svd.as_deref())?;
        let journal = UndoJournalManager::new(store.root(), store.db_path())?;
        Ok(Self {
            prefs,
            index: Some(store),
            journal: Some(journal),
            svd_dir: resolved_svd,
        })
    }

    pub fn prefs(&self) -> &UiPrefs {
        &self.prefs
    }

    pub fn set_prefs(&mut self, prefs: UiPrefs) {
        self.prefs = prefs;
    }

    pub fn index(&self) -> Result<&IndexStore, EngineError> {
        self.index.as_ref().ok_or(EngineError::NoRoot)
    }

    pub fn journal(&self) -> Result<&UndoJournalManager, EngineError> {
        self.journal.as_ref().ok_or(EngineError::NoRoot)
    }

    pub fn refresh_index(&self, subpath: &str) -> Result<ScanMetrics, EngineError> {
        Ok(self.index()?.refresh_index(subpath)?)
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
        let ext = abs_old
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| EngineError::InvalidArgument("source missing extension".to_string()))?;
        let safe_name = sanitize_filename_slug(new_stem, ext, 64)?;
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
        let store = self.index()?;
        let journal = self.journal()?;
        store.refresh_index(subpath)?;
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

    pub fn propose_command_plan(&self, command: &str) -> Result<CommandPlanOutcome, EngineError> {
        let store = self.index()?;
        if store.list_inventory_paths(".")?.is_empty() {
            store.refresh_index(".")?;
        }
        let slots = store.retrieve_command_candidates(command, 12, 8)?;
        let prompt_text = build_airgapped_slot_prompt(command, &slots);

        if is_destructive_command(command) {
            return Ok(CommandPlanOutcome {
                plan: ActionPlanV2::CannotAnswer {
                    reason: CannotAnswerReason::UnsupportedOperation,
                },
                confidence: 1.0,
                prompt_text,
                resolved_source: None,
                manifest: None,
            });
        }

        let trimmed = command.trim();
        let lower = trimmed.to_lowercase();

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

    pub fn apply_manifest(
        &self,
        manifest_id: &str,
        expected_sha256: &str,
    ) -> Result<ExecutionReceipt, EngineError> {
        self.index()?.close_read_connection();
        let receipt = self.journal()?.apply_manifest(manifest_id, expected_sha256)?;
        let _ = self.index()?.refresh_index(".");
        Ok(receipt)
    }

    pub fn undo_transaction(&self, tx_id: &str) -> Result<UndoReceipt, EngineError> {
        self.index()?.close_read_connection();
        let receipt = self.journal()?.undo_transaction(tx_id)?;
        let _ = self.index()?.refresh_index(".");
        Ok(receipt)
    }

    pub fn list_journal(&self, limit: usize) -> Result<Vec<JournalEntryView>, EngineError> {
        Ok(self.journal()?.list_journal(limit)?)
    }

    pub fn list_manifests(&self, limit: usize) -> Result<Vec<ManifestSummaryView>, EngineError> {
        Ok(self.journal()?.list_manifests(limit)?)
    }

    pub fn handle_command(&mut self, cmd: EngineCommand) -> EngineEvent {
        match cmd {
            EngineCommand::ScanRoot { root, .. } => {
                match Self::open(&root, IndexLocation::InsideRoot, self.prefs.clone(), self.svd_dir.as_deref()) {
                    Ok(opened) => {
                        self.index = opened.index;
                        self.journal = opened.journal;
                        match self.refresh_index(".") {
                            Ok(m) => EngineEvent::ScanProgress {
                                files_seen: m.total_files,
                                mode: "win32_parallel".to_string(),
                                elapsed_ms: m.elapsed_ms,
                            },
                            Err(e) => EngineEvent::Error(e.to_string()),
                        }
                    }
                    Err(e) => EngineEvent::Error(e.to_string()),
                }
            }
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
                    manifest: out.manifest,
                },
                Err(e) => EngineEvent::Error(e.to_string()),
            },
            EngineCommand::ProposeDedup { subpath } => {
                match self.propose_dedup_quarantine_plan(&subpath) {
                    Ok(out) => EngineEvent::CommandParsed {
                        plan: ActionPlanV2::FlagDups {
                            folder_slot: None,
                            folder: Some(subpath),
                        },
                        confidence: 1.0,
                        manifest: out.manifest,
                    },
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
            EngineCommand::UpdatePrefs(prefs) => {
                self.set_prefs(prefs);
                EngineEvent::ScanProgress {
                    files_seen: 0,
                    mode: "prefs_updated".to_string(),
                    elapsed_ms: 0.0,
                }
            }
            _ => EngineEvent::Error("command scheduled for Sprint 2-4".to_string()),
        }
    }
}
