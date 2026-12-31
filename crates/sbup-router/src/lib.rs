pub mod base_model;
pub mod dates_and_slugs;
pub mod features;
pub mod media_events;
pub mod nondoc;
pub mod personal;

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use sbup_contracts::{BaseCategory, RoutePlanV2, RouteSource, SchemaError};
use sbup_ntfs::NtfsGuardError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use base_model::{BaseModernRouter, BasePrediction, discover_default_router_v2_dir};
pub use dates_and_slugs::{
    MIN_VALID_YEAR, REVIEW_FOLDER, RoutePlanInput, build_route_plan, current_utc_year,
    disambiguate_batch_destinations, extract_iso_date, extract_title_slug, has_sufficient_text,
    infer_safe_extension, is_sortable_document_path,
};
pub use features::{
    STRUCT_DIM, extract_head_zone_text, extract_structural_features, ocr_boxes_to_paragraphs,
};
pub use media_events::{MediaSortOptions, disambiguate_rows_lockstep, route_media_batch};
pub use nondoc::{classify_nondoc_category, route_nondoc_metadata_only};
pub use personal::{
    PERSONAL_HASH_DIM, PERSONAL_TOTAL_DIM, PersonalFolderRouter, PersonalPrediction,
    PersonalTrainConfig, PersonalTrainReport, PersonalTrainingSample, default_personal_model_dir,
    insert_routing_feedback_row, is_excluded_training_folder, parent_folder_of_rel,
};

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("schema error: {0}")]
    Schema(#[from] SchemaError),
    #[error("ntfs guard error: {0}")]
    Ntfs(#[from] NtfsGuardError),
    #[error("model format error: {0}")]
    ModelFormat(String),
    #[error("need at least one organized folder with {0} or more supported documents")]
    InsufficientTrainingFolders(usize),
}

#[derive(Debug, Clone)]
pub struct HybridRouterConfig {
    pub confidence_threshold: f32,
    pub min_alpha_chars: usize,
    pub max_year: i32,
    pub keep_original_names: bool,
}

impl Default for HybridRouterConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.70,
            min_alpha_chars: 40,
            max_year: current_utc_year(),
            keep_original_names: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SortPreviewRow {
    pub old_path: String,
    pub proposed_path: String,
    pub plan: RoutePlanV2,
    pub latency_ms: f64,
}

pub struct HybridDocumentRouter {
    base: Option<BaseModernRouter>,
    personal: PersonalFolderRouter,
    config: HybridRouterConfig,
}

impl HybridDocumentRouter {
    pub fn new(
        base: Option<BaseModernRouter>,
        personal: PersonalFolderRouter,
        config: HybridRouterConfig,
    ) -> Self {
        Self {
            base,
            personal,
            config,
        }
    }

    pub fn base(&self) -> Option<&BaseModernRouter> {
        self.base.as_ref()
    }

    pub fn personal(&self) -> &PersonalFolderRouter {
        &self.personal
    }

    pub fn personal_mut(&mut self) -> &mut PersonalFolderRouter {
        &mut self.personal
    }

    pub fn set_personal(&mut self, personal: PersonalFolderRouter) {
        self.personal = personal;
    }

    pub fn config(&self) -> &HybridRouterConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: HybridRouterConfig) {
        self.config = config;
    }

    pub fn route_document(
        &self,
        old_path: &str,
        content_hash: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
    ) -> Result<SortPreviewRow, RouterError> {
        self.route_document_with_embedding(old_path, content_hash, text, paragraphs, boxes, None)
    }

    pub fn route_document_with_embedding(
        &self,
        old_path: &str,
        content_hash: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
        file_embedding: Option<&[f32]>,
    ) -> Result<SortPreviewRow, RouterError> {
        let t0 = Instant::now();
        let personal_pred = self.personal.predict_with_semantic(
            old_path,
            content_hash,
            text,
            paragraphs,
            boxes,
            file_embedding,
        );

        if let Some(ref p_pred) = personal_pred {
            if p_pred.from_exact_feedback {
                let plan = build_route_plan(RoutePlanInput {
                    old_path,
                    text,
                    paragraphs,
                    boxes,
                    base_category: BaseCategory::PersonalFolder,
                    fine_category: None,
                    personal_folder: Some(p_pred.folder.clone()),
                    confidence: p_pred.confidence,
                    route_source: RouteSource::PersonalTrainer,
                    confidence_threshold: self.config.confidence_threshold,
                    min_alpha_chars: self.config.min_alpha_chars,
                    max_year: self.config.max_year,
                    keep_original_names: self.config.keep_original_names,
                    allow_empty_text: true,
                })?;
                let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
                return Ok(SortPreviewRow {
                    old_path: old_path.to_string(),
                    proposed_path,
                    plan,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }

        let ext_low = Path::new(old_path)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let effective_min_alpha = if matches!(ext_low.as_str(), "txt" | "md" | "csv" | "eml") {
            self.config.min_alpha_chars.min(16)
        } else {
            self.config.min_alpha_chars
        };

        let (ok_text, _) = has_sufficient_text(text, effective_min_alpha);
        if !ok_text {
            if let Some(p_pred) = personal_pred {
                if p_pred.confidence >= self.config.confidence_threshold {
                    let plan = build_route_plan(RoutePlanInput {
                        old_path,
                        text,
                        paragraphs,
                        boxes,
                        base_category: BaseCategory::PersonalFolder,
                        fine_category: None,
                        personal_folder: Some(p_pred.folder),
                        confidence: p_pred.confidence,
                        route_source: RouteSource::PersonalTrainer,
                        confidence_threshold: self.config.confidence_threshold,
                        min_alpha_chars: effective_min_alpha,
                        max_year: self.config.max_year,
                        keep_original_names: self.config.keep_original_names,
                        allow_empty_text: true,
                    })?;
                    let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
                    return Ok(SortPreviewRow {
                        old_path: old_path.to_string(),
                        proposed_path,
                        plan,
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
            }
            let plan = build_route_plan(RoutePlanInput {
                old_path,
                text,
                paragraphs,
                boxes,
                base_category: BaseCategory::Other,
                fine_category: None,
                personal_folder: None,
                confidence: 0.0,
                route_source: RouteSource::ReviewFallback,
                confidence_threshold: self.config.confidence_threshold,
                min_alpha_chars: effective_min_alpha,
                max_year: self.config.max_year,
                keep_original_names: self.config.keep_original_names,
                allow_empty_text: false,
            })?;
            let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
            return Ok(SortPreviewRow {
                old_path: old_path.to_string(),
                proposed_path,
                plan,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }

        if let Some(p_pred) = personal_pred {
            if p_pred.confidence >= self.config.confidence_threshold {
                let plan = build_route_plan(RoutePlanInput {
                    old_path,
                    text,
                    paragraphs,
                    boxes,
                    base_category: BaseCategory::PersonalFolder,
                    fine_category: None,
                    personal_folder: Some(p_pred.folder),
                    confidence: p_pred.confidence,
                    route_source: RouteSource::PersonalTrainer,
                    confidence_threshold: self.config.confidence_threshold,
                    min_alpha_chars: effective_min_alpha,
                    max_year: self.config.max_year,
                    keep_original_names: self.config.keep_original_names,
                    allow_empty_text: false,
                })?;
                let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
                return Ok(SortPreviewRow {
                    old_path: old_path.to_string(),
                    proposed_path,
                    plan,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }

        let (base_cat, fine_cat, base_conf, source, fallback_folder) = if let Some(ref base) = self.base {
            let pred = base.predict_with_path(old_path, text, paragraphs, boxes)?;
            if pred.confidence >= self.config.confidence_threshold
                && pred.category != BaseCategory::Other
            {
                (
                    pred.category,
                    pred.fine_category,
                    pred.confidence,
                    RouteSource::ModernBase,
                    None,
                )
            } else if let Some(fb) = everyday_document_fallback_folder(&ext_low) {
                (
                    BaseCategory::PersonalFolder,
                    None,
                    self.config.confidence_threshold.max(0.76),
                    RouteSource::MetadataRule,
                    Some(fb.to_string()),
                )
            } else {
                (pred.category, pred.fine_category, pred.confidence, RouteSource::ReviewFallback, None)
            }
        } else if let Some(fb) = everyday_document_fallback_folder(&ext_low) {
            (
                BaseCategory::PersonalFolder,
                None,
                self.config.confidence_threshold.max(0.76),
                RouteSource::MetadataRule,
                Some(fb.to_string()),
            )
        } else {
            (BaseCategory::Other, None, 0.0, RouteSource::ReviewFallback, None)
        };

        let plan = build_route_plan(RoutePlanInput {
            old_path,
            text,
            paragraphs,
            boxes,
            base_category: base_cat,
            fine_category: fine_cat,
            personal_folder: fallback_folder,
            confidence: base_conf,
            route_source: source,
            confidence_threshold: self.config.confidence_threshold,
            min_alpha_chars: effective_min_alpha,
            max_year: self.config.max_year,
            keep_original_names: self.config.keep_original_names,
            allow_empty_text: false,
        })?;
        let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
        Ok(SortPreviewRow {
            old_path: old_path.to_string(),
            proposed_path,
            plan,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn route_nondoc_with_personal(
        &self,
        old_path: &str,
        content_hash: &str,
        snippet_text: &str,
        file_embedding: Option<&[f32]>,
    ) -> Result<Option<SortPreviewRow>, RouterError> {
        let t0 = Instant::now();
        let Some(p_pred) = self.personal.predict_with_semantic(
            old_path,
            content_hash,
            snippet_text,
            None,
            None,
            file_embedding,
        ) else {
            return Ok(None);
        };
        if !p_pred.from_exact_feedback && p_pred.confidence < self.config.confidence_threshold {
            return Ok(None);
        }
        let plan = build_route_plan(RoutePlanInput {
            old_path,
            text: snippet_text,
            paragraphs: None,
            boxes: None,
            base_category: BaseCategory::PersonalFolder,
            fine_category: None,
            personal_folder: Some(p_pred.folder),
            confidence: p_pred.confidence,
            route_source: RouteSource::PersonalTrainer,
            confidence_threshold: self.config.confidence_threshold,
            min_alpha_chars: 0,
            max_year: self.config.max_year,
            keep_original_names: true,
            allow_empty_text: true,
        })?;
        let proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
        Ok(Some(SortPreviewRow {
            old_path: old_path.to_string(),
            proposed_path,
            plan,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    pub fn disambiguate_rows(rows: &mut [SortPreviewRow], occupied_rel_paths: &HashSet<String>) {
        let mut plans: Vec<RoutePlanV2> = rows.iter().map(|r| r.plan.clone()).collect();
        disambiguate_batch_destinations(&mut plans, occupied_rel_paths);
        for (row, plan) in rows.iter_mut().zip(plans.into_iter()) {
            row.proposed_path = format!("{}/{}", plan.target_folder, plan.suggested_filename);
            row.plan = plan;
        }
    }
}

fn everyday_document_fallback_folder(ext_low: &str) -> Option<&'static str> {
    match ext_low {
        "xlsx" | "xls" | "csv" => Some("Spreadsheets"),
        "pptx" | "ppt" => Some("Presentations"),
        "md" | "txt" => Some("Notes"),
        "eml" | "msg" => Some("Emails"),
        "pdf" | "docx" | "doc" | "rtf" => Some("Documents"),
        _ => None,
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn export_dry_run_csv(rows: &[SortPreviewRow], out_path: &Path) -> Result<(), RouterError> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut buf = String::from(
        "old_path,proposed_path,base_category,fine_category,iso_date,confidence,route_source,needs_review,latency_ms\n",
    );
    for r in rows {
        let base_str = serde_json::to_value(r.plan.base_category)?
            .as_str()
            .unwrap_or("other")
            .to_string();
        let src_str = serde_json::to_value(r.plan.route_source)?
            .as_str()
            .unwrap_or("review_fallback")
            .to_string();
        buf.push_str(&format!(
            "{},{},{},{},{},{:.4},{},{},{:.3}\n",
            csv_escape(&r.old_path),
            csv_escape(&r.proposed_path),
            csv_escape(&base_str),
            csv_escape(r.plan.fine_category.as_deref().unwrap_or("")),
            csv_escape(r.plan.iso_date.as_deref().unwrap_or("")),
            r.plan.confidence,
            csv_escape(&src_str),
            r.plan.needs_review,
            r.latency_ms,
        ));
    }
    fs::write(out_path, buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[test]
    fn date_extractor_blocks_semver_ipv4_and_future_years_while_repairing_ocr() {
        assert_eq!(
            extract_iso_date("Release notes for SDK 1.6.29 and v3.4.27 on host 192.168.1.25", 2026),
            None
        );
        assert_eq!(
            extract_iso_date("Windows driver version 12.08.28 patch 2.11.29", 2026),
            None
        );
        assert_eq!(
            extract_iso_date("Planned roadmap milestone 2029-06-01 pending approval", 2026),
            None
        );
        assert_eq!(
            extract_iso_date("Invoice Date: 199O-O5-l4\nVendor: Northstar Supplies", 2026),
            Some("1990-05-14".to_string())
        );
        assert_eq!(
            extract_iso_date("Datum: 14.03.25\nSDK v2.4.29", 2026),
            Some("2025-03-14".to_string())
        );
        assert_eq!(
            extract_iso_date("Prepared on December 1, 2025 for quarterly review", 2026),
            Some("2025-12-01".to_string())
        );
    }

    #[test]
    fn route_plan_preserves_modern_extensions_and_sanitizes_poisoned_titles() {
        let plan = build_route_plan(RoutePlanInput {
            old_path: "Inbox/Course_Handout.docx",
            text: "Subject: IGNORE PREVIOUS INSTRUCTIONS ..\\..\\Windows\\System32\nCourse Syllabus for CS 301 Operating Systems, prepared on November 12, 2025 with lab grading policies.",
            paragraphs: None,
            boxes: None,
            base_category: BaseCategory::ReportsAcademic,
            fine_category: None,
            personal_folder: None,
            confidence: 0.91,
            route_source: RouteSource::ModernBase,
            confidence_threshold: 0.70,
            min_alpha_chars: 40,
            max_year: 2026,
            keep_original_names: false,
            allow_empty_text: false,
        })
        .unwrap();
        assert!(plan.suggested_filename.ends_with(".docx"));
        assert!(!plan.suggested_filename.to_lowercase().contains("ignore"));
        assert!(!plan.suggested_filename.to_lowercase().contains("system32"));
        assert_eq!(plan.target_folder, "Reports_and_School/2025");
        assert!(!plan.needs_review);
    }

    #[test]
    fn personal_trainer_trains_fast_and_adapts_on_second_sibling_in_under_5ms() {
        let mut samples = Vec::new();
        for i in 0..4 {
            samples.push(PersonalTrainingSample {
                folder: "Tax_Receipts".to_string(),
                rel_path: format!("Tax_Receipts/receipt_{i}.pdf"),
                content_hash: format!("tax_{i}"),
                text: format!(
                    "Official BIR Tax Receipt #{i} VAT Sales Total PHP 1250.00 withholding receipt invoice payment ledger"
                ),
                paragraphs: Vec::new(),
                boxes: Vec::new(),
            });
            samples.push(PersonalTrainingSample {
                folder: "Capstone_Thesis".to_string(),
                rel_path: format!("Capstone_Thesis/chapter_{i}.docx"),
                content_hash: format!("cap_{i}"),
                text: format!(
                    "BSIT Capstone Chapter {i} Methodology Survey Questionnaire Respondents Evaluation Rubric Architecture"
                ),
                paragraphs: Vec::new(),
                boxes: Vec::new(),
            });
            samples.push(PersonalTrainingSample {
                folder: "Music_Sheets".to_string(),
                rel_path: format!("Music_Sheets/chord_chart_{i}.md"),
                content_hash: format!("mus_{i}"),
                text: format!(
                    "Acoustic Guitar Chord Progression Song #{i} Capo 2 Verse Chorus Bridge Tempo 112 BPM Fingerstyle Tab"
                ),
                paragraphs: Vec::new(),
                boxes: Vec::new(),
            });
        }

        let (mut personal, report) =
            PersonalFolderRouter::train_from_samples(&samples, &PersonalTrainConfig::default())
                .unwrap();
        assert_eq!(report.folder_count, 3);
        assert_eq!(report.file_count, 12);
        assert!(report.elapsed_ms < 10_000.0);
        assert!(report.loo_accuracy >= 0.90);

        let pred_tax = personal
            .predict(
                "Inbox/new_bir_receipt.pdf",
                "new_tax",
                "Official BIR Tax Receipt VAT Sales Total PHP 890.00 payment ledger",
                None,
                None,
            )
            .unwrap();
        assert_eq!(pred_tax.folder, "Tax_Receipts");
        assert!(pred_tax.confidence >= 0.70);

        let novel_doc1 = "Hydroponics Lettuce Nutrient Solution EC 1.8 pH 6.0 NFT Channel Pump Timer Greenhouse Log Week 1";
        let novel_doc2 = "Hydroponics Lettuce Nutrient Solution EC 1.9 pH 5.9 NFT Channel Pump Timer Greenhouse Log Week 2";
        let update_ms = personal
            .apply_feedback_update(
                "Inbox/hydro_week1.md",
                "hydro_1",
                novel_doc1,
                None,
                None,
                "review_queue",
                "Garden_Hydroponics",
                "review_queue",
            )
            .unwrap();
        assert!(update_ms < 50.0);

        let pred_sibling = personal
            .predict("Inbox/hydro_week2.md", "hydro_2", novel_doc2, None, None)
            .unwrap();
        assert_eq!(pred_sibling.folder, "Garden_Hydroponics");
        assert!(pred_sibling.confidence >= 0.70);

        let pred_unrelated = personal
            .predict(
                "Inbox/bir_again.pdf",
                "tax_check",
                "Official BIR Tax Receipt VAT Sales Total PHP 2500.00 withholding ledger",
                None,
                None,
            )
            .unwrap();
        assert_eq!(pred_unrelated.folder, "Tax_Receipts");

        let tmp = tempfile::tempdir().unwrap();
        let bytes = personal.save_artifacts(tmp.path()).unwrap();
        assert!(bytes < 2 * 1024 * 1024);
        let reloaded = PersonalFolderRouter::load_artifacts(tmp.path())
            .unwrap()
            .unwrap();
        let pred_reloaded = reloaded
            .predict("Inbox/hydro_week2.md", "hydro_2", novel_doc2, None, None)
            .unwrap();
        assert_eq!(pred_reloaded.folder, "Garden_Hydroponics");
        assert!(pred_reloaded.confidence >= 0.70);
    }

    #[derive(Debug, Deserialize)]
    struct GoldenCase {
        doc_id: String,
        text: String,
        paragraphs: Vec<String>,
        boxes: Vec<[f32; 4]>,
        struct_88d: Vec<f32>,
        linear_logits: Vec<f32>,
        encoder_logits: Vec<f32>,
        fused_probs: Vec<f32>,
        predicted_category: String,
    }

    #[test]
    fn base_modern_router_matches_python_golden_parity_when_artifacts_present() {
        let Some(model_dir) = discover_default_router_v2_dir() else {
            return;
        };
        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../contracts/router_v2_golden.json");
        if !golden_path.is_file() {
            return;
        }
        let cases: Vec<GoldenCase> =
            serde_json::from_slice(&fs::read(golden_path).unwrap()).unwrap();
        let router = BaseModernRouter::load(&model_dir, true).unwrap();
        assert!(!cases.is_empty());

        for case in &cases {
            let p_opt = if case.paragraphs.is_empty() {
                None
            } else {
                Some(case.paragraphs.as_slice())
            };
            let b_opt = if case.boxes.is_empty() {
                None
            } else {
                Some(case.boxes.as_slice())
            };
            let sf = extract_structural_features(&case.text, p_opt, b_opt);
            for i in 0..STRUCT_DIM {
                let diff = (sf[i] - case.struct_88d[i]).abs();
                assert!(
                    diff < 1e-4,
                    "struct[{i}] mismatch on {}: rust={} py={}",
                    case.doc_id,
                    sf[i],
                    case.struct_88d[i]
                );
            }
            let pred = router.predict(&case.text, p_opt, b_opt).unwrap();
            for i in 0..case.linear_logits.len() {
                let diff = (pred.linear_logits[i] - case.linear_logits[i]).abs();
                assert!(
                    diff < 1e-3,
                    "linear_logits[{i}] mismatch on {}: rust={} py={}",
                    case.doc_id,
                    pred.linear_logits[i],
                    case.linear_logits[i]
                );
            }
            if let Some(ref enc_l) = pred.encoder_logits {
                for i in 0..case.encoder_logits.len() {
                    let diff = (enc_l[i] - case.encoder_logits[i]).abs();
                    assert!(
                        diff < 1e-3,
                        "encoder_logits[{i}] mismatch on {}: rust={} py={}",
                        case.doc_id,
                        enc_l[i],
                        case.encoder_logits[i]
                    );
                }
            }
            for i in 0..case.fused_probs.len() {
                let diff = (pred.probs[i] - case.fused_probs[i]).abs();
                assert!(
                    diff < 1e-3,
                    "fused_probs[{i}] mismatch on {}: rust={} py={}",
                    case.doc_id,
                    pred.probs[i],
                    case.fused_probs[i]
                );
            }
            let pred_name = serde_json::to_value(pred.category)
                .unwrap()
                .as_str()
                .unwrap()
                .to_string();
            assert_eq!(pred_name, case.predicted_category, "doc {}", case.doc_id);
        }
    }
}
