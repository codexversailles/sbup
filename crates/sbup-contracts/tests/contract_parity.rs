use std::fs;
use std::path::PathBuf;

use sbup_contracts::bpe::{SharedBpeTokenizer, pretokenize_gpt4};
use sbup_contracts::sanitizer::{SanitizerRules, sanitize_text};
use sbup_contracts::schemas::{
    AbstainReason, ActionPlanV2, BaseCategory, CannotAnswerReason, DedupRules, DryRunManifestV2,
    ManifestKind, ManifestStatus, OperationKind, PlannedOperationV2, RoutePlanV2, RouteSource,
    RrfConfig,
};
use serde::Deserialize;

fn contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("contracts")
}

#[derive(Debug, Deserialize)]
struct BpeGoldenFile {
    vocab_size: usize,
    cases: Vec<BpeGoldenCase>,
}

#[derive(Debug, Deserialize)]
struct BpeGoldenCase {
    id: String,
    text: String,
    pretokens: Vec<String>,
    token_ids: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct SanitizerGoldenFile {
    cases: Vec<SanitizerGoldenCase>,
}

#[derive(Debug, Deserialize)]
struct SanitizerGoldenCase {
    id: String,
    input: Option<String>,
    pages: Option<Vec<String>>,
    expected_output: String,
}

#[test]
fn bpe_tokenizer_matches_python_golden_vectors_100pct() {
    let dir = contracts_dir();
    let tok = SharedBpeTokenizer::from_files(dir.join("vocab.json"), dir.join("merges.txt"))
        .expect("load shared vocab + merges");
    let raw = fs::read_to_string(dir.join("bpe_golden_cases.json")).expect("read bpe golden");
    let golden: BpeGoldenFile = serde_json::from_str(&raw).expect("parse bpe golden");

    assert_eq!(tok.vocab_size(), golden.vocab_size);
    assert_eq!(tok.vocab_size(), 4096);
    assert_eq!(tok.special().pad, 4088);
    assert_eq!(tok.special().bos, 4089);
    assert_eq!(tok.special().eos, 4090);
    assert_eq!(tok.special().json, 4094);
    assert!(golden.cases.len() >= 18);

    for case in &golden.cases {
        let rust_pretokens: Vec<String> = pretokenize_gpt4(&case.text)
            .into_iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            rust_pretokens, case.pretokens,
            "pretokenize mismatch on case {}",
            case.id
        );

        let rust_ids = tok.encode(&case.text);
        assert_eq!(
            rust_ids, case.token_ids,
            "token_ids mismatch on case {}",
            case.id
        );

        let decoded = tok.decode(&rust_ids).expect("decode roundtrip");
        assert_eq!(decoded, case.text, "decode mismatch on case {}", case.id);
    }

    let head_tail = tok.encode_head_tail(
        &"CONFIDENTIAL INVOICE ".repeat(40),
        144,
        48,
    );
    assert_eq!(head_tail.len(), 192);
}

#[test]
fn sanitizer_matches_all_10_python_golden_vectors() {
    let dir = contracts_dir();
    let rules = SanitizerRules::from_file(dir.join("text_sanitizer_rules.json"))
        .expect("load sanitizer rules");
    let raw = fs::read_to_string(dir.join("sanitizer_cases.json")).expect("read sanitizer cases");
    let golden: SanitizerGoldenFile = serde_json::from_str(&raw).expect("parse sanitizer cases");

    assert_eq!(golden.cases.len(), 10);
    for case in &golden.cases {
        let report = match (&case.input, &case.pages) {
            (_, Some(pages)) => sanitize_text("", Some(pages.as_slice()), &rules),
            (Some(text), None) => sanitize_text(text, None, &rules),
            (None, None) => panic!("golden case {} has neither input nor pages", case.id),
        };
        assert_eq!(
            report.cleaned_text, case.expected_output,
            "sanitizer mismatch on case {}",
            case.id
        );
    }
}

#[test]
fn action_plan_v2_blocks_delete_and_validates_slots() {
    let delete_payload = r#"{"tool":"delete_files","args":{"file_slot":"F0"}}"#;
    assert!(serde_json::from_str::<ActionPlanV2>(delete_payload).is_err());

    let valid_move = ActionPlanV2::ProposeMove {
        file_slot: "F0".to_string(),
        folder_slot: Some("D2".to_string()),
        new_folder: None,
    };
    assert!(valid_move.validate(2026).is_ok());

    let valid_compound = ActionPlanV2::FindAndMove {
        query: "november invoices".to_string(),
        date_from: Some("2026-11-01".to_string()),
        date_to: Some("2026-11-30".to_string()),
        ext: Some("pdf".to_string()),
        folder_slot: Some("D1".to_string()),
        new_folder: None,
    };
    assert!(valid_compound.validate(2026).is_ok());

    let bad_slot = ActionPlanV2::ProposeMove {
        file_slot: "F99".to_string(),
        folder_slot: Some("D0".to_string()),
        new_folder: None,
    };
    assert!(bad_slot.validate(2026).is_err());

    let missing_dest = ActionPlanV2::ProposeMove {
        file_slot: "F0".to_string(),
        folder_slot: None,
        new_folder: None,
    };
    assert!(missing_dest.validate(2026).is_err());

    let abstain = ActionPlanV2::AskUser {
        reason: AbstainReason::AmbiguousFile,
    };
    let refuse = ActionPlanV2::CannotAnswer {
        reason: CannotAnswerReason::UnsupportedOperation,
    };
    assert!(abstain.validate(2026).is_ok());
    assert!(refuse.validate(2026).is_ok());
}

#[test]
fn route_plan_v2_preserves_office_extensions_and_caps_future_dates() {
    let valid = RoutePlanV2 {
        schema_version: "2.0.0".to_string(),
        base_category: BaseCategory::from_rvl16("invoice"),
        fine_category: Some("invoice".to_string()),
        iso_date: Some("2026-12-01".to_string()),
        target_folder: "Finance/2026".to_string(),
        suggested_filename: "2026-12-01_finance_q4_summary.docx".to_string(),
        confidence: 0.94,
        needs_review: false,
        route_source: RouteSource::PersonalTrainer,
    };
    assert_eq!(valid.base_category, BaseCategory::FinanceReceipts);
    assert!(valid.validate(2026).is_ok());

    let future_date = RoutePlanV2 {
        iso_date: Some("2029-06-01".to_string()),
        ..valid.clone()
    };
    assert!(future_date.validate(2026).is_err());

    let executable_ext = RoutePlanV2 {
        suggested_filename: "payload.exe".to_string(),
        ..valid
    };
    assert!(executable_ext.validate(2026).is_err());
}

#[test]
fn manifest_v2_blocks_delete_op_and_loads_frozen_configs() {
    let dir = contracts_dir();
    let dedup: DedupRules = serde_json::from_str(
        &fs::read_to_string(dir.join("dedup_rules.json")).expect("read dedup_rules"),
    )
    .expect("parse dedup_rules");
    assert_eq!(dedup.version, "2.0.0");

    let rrf: RrfConfig = serde_json::from_str(
        &fs::read_to_string(dir.join("rrf_config.json")).expect("read rrf_config"),
    )
    .expect("parse rrf_config");
    assert!(rrf.zero_pretrained_weights);
    assert!((rrf.rrf.fts_weight - 1.4).abs() < 1e-6);

    assert!(serde_json::from_str::<OperationKind>("\"DELETE\"").is_err());

    let zeros = "0".repeat(64);
    let manifest = DryRunManifestV2 {
        schema_version: "2.0.0".to_string(),
        manifest_id: "man_0123456789abcdef".to_string(),
        manifest_sha256: zeros.clone(),
        kind: ManifestKind::FindAndMove,
        status: ManifestStatus::Pending,
        created_at: "2026-12-29T23:30:00Z".to_string(),
        operations: vec![PlannedOperationV2 {
            op: OperationKind::Move,
            old_rel_path: "Inbox/bill.pdf".to_string(),
            new_rel_path: "Finance/bill.pdf".to_string(),
            tag_value: None,
            sha256_before: zeros.clone(),
            blake3_before: zeros,
            size_bytes: 4096,
            mtime_ns: 1_700_000_000,
            reason: "find_and_move".to_string(),
            confidence: 0.96,
        }],
    };
    assert!(manifest.validate().is_ok());
}
