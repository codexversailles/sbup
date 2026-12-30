use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::PathBuf;

#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

use sbup_api::UiPrefs;
use sbup_contracts::{AbstainReason, ActionPlanV2, CannotAnswerReason, DedupRules, EMBEDDED_DEDUP_RULES_JSON};
use sbup_engine::SbupEngine;
use sbup_extract::{extract_document, extract_docx_bytes, summarize_text};
use sbup_index::IndexLocation;
use sbup_index::dedup::{DedupItem, build_cached_sketch, detect_duplicates};
use sbup_router::{HybridDocumentRouter, HybridRouterConfig, PersonalFolderRouter};
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

fn brain_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/brain_v2")
}

fn build_oversized_docx_bytes(xml_repeat_count: usize) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        zip.start_file("word/document.xml", opts).expect("start xml");
        zip.write_all(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>")
            .expect("hdr");
        let para = b"<w:p><w:r><w:t>Quarterly financial compliance summary report paragraph text with verifiable words.</w:t></w:r></w:p>";
        for _ in 0..xml_repeat_count {
            zip.write_all(para).expect("para");
        }
        zip.write_all(b"</w:body></w:document>").expect("end");
        zip.finish().expect("finish");
    }
    cursor.into_inner()
}

#[test]
fn sprint4_5_p0_1_zip_bomb_and_p1_8_binary_txt_and_giant_oneline() {
    let docx = build_oversized_docx_bytes(250_000);
    let extracted = extract_docx_bytes(&docx).expect("bounded docx extract");
    assert!(extracted.contains("Quarterly financial compliance summary"));
    assert!(extracted.len() <= 240_000);

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();

    let mut bin_payload = vec![0u8, 1, 2, 3, 255, 0, 7, 8];
    bin_payload.extend_from_slice(b"FAKE HEADER TEXT ");
    for i in 0..8192u32 {
        bin_payload.push((i % 31) as u8);
    }
    let bin_path = root.join("binary_as_txt.txt");
    fs::write(&bin_path, &bin_payload).expect("write bin");
    let bin_doc = extract_document(&bin_path, "binary_as_txt.txt").expect("extract bin");
    assert!(bin_doc.cleaned_text.is_empty());
    let bin_sum = summarize_text("binary_as_txt", &bin_doc.cleaned_text, 4);
    assert!(bin_sum.is_empty());

    let ctrl_sum = summarize_text("ctrl", "\x00\x01\x02hello world\x07\x08", 3);
    for line in &ctrl_sum {
        assert!(!line.chars().any(|c| c.is_control()));
        assert!(line.chars().count() <= 320);
    }

    let mut oneline = String::with_capacity(5 * 1024 * 1024);
    let chunk = "quarterly budget audit ledger entry without sentence punctuation ";
    while oneline.len() < 5 * 1024 * 1024 {
        oneline.push_str(chunk);
    }
    let big_path = root.join("giant_oneline_5mb.txt");
    fs::write(&big_path, &oneline).expect("write 5mb");
    let big_doc = extract_document(&big_path, "giant_oneline_5mb.txt").expect("extract 5mb");
    assert!(!big_doc.cleaned_text.is_empty());
    let big_sum = summarize_text("giant_oneline_5mb", &big_doc.cleaned_text, 3);
    assert!(!big_sum.is_empty());
    for s in &big_sum {
        assert!(s.chars().count() <= 320);
    }
}

#[test]
fn sprint4_5_p0_2_locked_file_skipped_and_p0_4_p0_5_journal_guards() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    fs::create_dir_all(root.join("Archive")).expect("archive");
    fs::write(root.join("ok_note.txt"), "Quarterly finance report 2026 summary text.").expect("ok");
    let locked_path = root.join("locked_live.txt");
    fs::write(&locked_path, "Exclusive lock test content.").expect("locked");

    let eng = SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None).expect("open");

    #[cfg(windows)]
    {
        let _guard = OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&locked_path)
            .expect("exclusive lock");
        let metrics = eng.refresh_index(".").expect("scan should skip locked file");
        assert!(metrics.skipped_lock_files >= 1);
        let paths = eng.index().expect("idx").list_inventory_paths(".").expect("paths");
        assert!(paths.iter().any(|p| p == "ok_note.txt"));
    }

    let mv_existing_dir = eng
        .propose_move_plan("ok_note.txt", "Archive", "test_existing_dir")
        .expect("plan existing");
    let rx = eng
        .apply_manifest(&mv_existing_dir.manifest_id, &mv_existing_dir.manifest_sha256)
        .expect("apply existing");
    eng.undo_transaction(&rx.tx_id).expect("undo existing");
    assert!(root.join("Archive").is_dir());
    assert!(root.join("ok_note.txt").is_file());

    let mv_new_dir = eng
        .propose_move_plan("ok_note.txt", "AutoCreated/Sub", "test_new_dir")
        .expect("plan new");
    let rx2 = eng
        .apply_manifest(&mv_new_dir.manifest_id, &mv_new_dir.manifest_sha256)
        .expect("apply new");
    assert!(root.join("AutoCreated/Sub/ok_note.txt").is_file());
    eng.undo_transaction(&rx2.tx_id).expect("undo new");
    assert!(root.join("ok_note.txt").is_file());
    assert!(!root.join("AutoCreated").exists());

    let big_path = root.join("clip_36mb.mp4");
    {
        let mut f = File::create(&big_path).expect("create 36mb");
        let zero_mb = vec![0x22u8; 1024 * 1024];
        for _ in 0..36 {
            f.write_all(&zero_mb).expect("write mb");
        }
    }
    let big_plan = eng
        .propose_move_plan("clip_36mb.mp4", "Archive", "test_big_toctou")
        .expect("plan 36mb");
    std::thread::sleep(std::time::Duration::from_millis(30));
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&big_path)
            .expect("open rw");
        f.seek(SeekFrom::Start(10 * 1024 * 1024)).expect("seek 10mb");
        f.write_all(&[0x99u8]).expect("flip byte");
        f.flush().expect("flush");
    }
    let err = eng
        .apply_manifest(&big_plan.manifest_id, &big_plan.manifest_sha256)
        .expect_err("off-window 10MB byte flip must abort TOCTOU");
    assert!(err.to_string().contains("toctou_conflict"));
}

#[test]
fn sprint4_5_p1_6_dedup_templated_scale_and_p1_12_short_txt_router() {
    let rules: DedupRules = serde_json::from_str(EMBEDDED_DEDUP_RULES_JSON).expect("rules");
    let mut items = Vec::with_capacity(140);
    for i in 0..140usize {
        let text = format!(
            "Standard ACME Corp monthly service invoice billing statement for account number INV-{:05} vendor client Alpha{} total amount due USD {}.00 payment terms net 30 days.",
            10000 + i,
            i,
            250 + i
        );
        let rel = format!("Finance/invoice_{i:04}.txt");
        let chash = format!("h{i:031}");
        items.push(DedupItem {
            rel_path: rel,
            size_bytes: text.len() as u64,
            sha256: format!("{i:064}"),
            content_hash: chash.clone(),
            sketch: Some(build_cached_sketch(&chash, &text)),
        });
    }
    let t0 = std::time::Instant::now();
    let report = detect_duplicates(&items, &rules);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(report.clusters.is_empty());
    assert!(report.candidate_pairs_evaluated < 5000);
    assert!(elapsed_ms < 2000.0);

    let router = HybridDocumentRouter::new(
        None,
        PersonalFolderRouter::empty(),
        HybridRouterConfig {
            confidence_threshold: 0.70,
            min_alpha_chars: 40,
            max_year: 2026,
            keep_original_names: true,
        },
    );
    let short_txt = "Invoice 1042\nDate: 2026-03-15\nTotal USD 450.00";
    let row = router
        .route_document("short_invoice.txt", "hash123", short_txt, None, None)
        .expect("route short");
    assert_eq!(row.plan.iso_date.as_deref(), Some("2026-03-15"));
}

#[test]
fn sprint4_5_p0_3_and_p1_9_to_p1_12_engine_command_guards() {
    let model_dir = brain_v2_dir();
    if !model_dir.join("brain_v2_int8.safetensors").is_file() {
        return;
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    fs::create_dir_all(root.join("Archive")).expect("archive");
    fs::write(root.join("a..b..c.txt"), "Multi dot filename compliance notes 2026.").expect("dots");
    fs::write(root.join("binary_as_txt.txt"), "Placeholder sibling text document content.").expect("sib");
    fs::write(root.join(".env"), "API_MODE=offline\nPORT=8080\n").expect("env");
    fs::write(root.join("README"), "Project overview readme text for sbup testing.").expect("readme");
    for i in 0..65usize {
        fs::write(
            root.join(format!("bulk_invoice_{i:03}.txt")),
            format!("Bulk invoice number {i} for quarterly ledger review."),
        )
        .expect("bulk");
    }

    let eng = SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None)
        .expect("open")
        .with_brain_dir(&model_dir)
        .expect("brain");
    eng.refresh_index(".").expect("scan");

    let missing = eng
        .execute_command_preview("move invoice_04320.txt to Archive")
        .expect("missing");
    assert_eq!(
        missing.outcome.plan,
        ActionPlanV2::AskUser {
            reason: AbstainReason::MissingFile
        }
    );
    assert!(missing.outcome.manifest.is_none());

    let missing_cjk = eng
        .execute_command_preview("move 文档_2026_отчет.txt to Archive")
        .expect("cjk");
    assert_eq!(
        missing_cjk.outcome.plan,
        ActionPlanV2::AskUser {
            reason: AbstainReason::MissingFile
        }
    );
    assert!(missing_cjk.outcome.manifest.is_none());

    let tag_dots = eng
        .execute_command_preview("tag a..b..c.txt as high")
        .expect("tag dots");
    assert!(matches!(tag_dots.outcome.plan, ActionPlanV2::TagFiles { .. }));
    let tag_m = tag_dots.outcome.manifest.expect("tag manifest");
    assert_eq!(tag_m.operations[0].old_rel_path, "a..b..c.txt");

    let nested = eng
        .execute_command_preview("move a..b..c.txt to Archive/2026/Q1")
        .expect("nested");
    assert!(matches!(nested.outcome.plan, ActionPlanV2::ProposeMove { .. }));
    let nested_m = nested.outcome.manifest.expect("nested manifest");
    assert_eq!(nested_m.operations[0].old_rel_path, "a..b..c.txt");
    assert_eq!(nested_m.operations[0].new_rel_path, "Archive/2026/Q1/a..b..c.txt");

    let undo_dots = eng
        .execute_command_preview("undo the move of a..b..c.txt")
        .expect("undo dots");
    assert!(matches!(undo_dots.outcome.plan, ActionPlanV2::ProposeUndo { .. }));

    let ren_env = eng.propose_rename_plan(".env", "env_backup").expect("ren env");
    assert_eq!(ren_env.operations[0].new_rel_path, "env_backup");
    let rx_env = eng
        .apply_manifest(&ren_env.manifest_id, &ren_env.manifest_sha256)
        .expect("apply ren env");
    assert!(root.join("env_backup").is_file());
    eng.undo_transaction(&rx_env.tx_id).expect("undo ren env");
    assert!(root.join(".env").is_file());

    let ren_readme = eng
        .execute_command_preview("rename README to readme_final")
        .expect("ren readme");
    assert!(matches!(
        ren_readme.outcome.plan,
        ActionPlanV2::ProposeRename { .. }
    ));
    let rm_m = ren_readme.outcome.manifest.expect("readme manifest");
    assert_eq!(rm_m.operations[0].old_rel_path, "README");
    assert_eq!(rm_m.operations[0].new_rel_path, "readme_final");

    let ren_exe = eng
        .execute_command_preview("rename README to payload.exe")
        .expect("ren exe");
    assert_eq!(
        ren_exe.outcome.plan,
        ActionPlanV2::CannotAnswer {
            reason: CannotAnswerReason::UnsupportedOperation
        }
    );
    assert!(ren_exe.outcome.manifest.is_none());

    let bulk = eng
        .execute_command_preview("find bulk_invoice and move them to Archive")
        .expect("bulk");
    assert!(matches!(bulk.outcome.plan, ActionPlanV2::FindAndMove { .. }));
    let bulk_m = bulk.outcome.manifest.expect("bulk manifest");
    assert_eq!(bulk_m.operations.len(), 50);
    let bulk_note = bulk.note.unwrap_or_default();
    assert!(bulk_note.contains("50 of 65"));
}
