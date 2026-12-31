use std::fs;

use sbup_api::{EngineCommand, EngineEvent, UiPrefs};
use sbup_contracts::{ManifestKind, RouteSource};
use sbup_engine::{SbupEngine, SortPlanOptions};
use sbup_index::IndexLocation;
use sbup_ntfs::compute_file_hashes;
use sbup_router::PersonalTrainConfig;

#[test]
fn sprint2_teach_sort_feedback_apply_and_undo_revert_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    fs::create_dir_all(root.join("Tax_Receipts")).unwrap();
    fs::create_dir_all(root.join("School_Handouts")).unwrap();
    fs::create_dir_all(root.join("Inbox")).unwrap();

    for i in 0..3 {
        fs::write(
            root.join("Tax_Receipts").join(format!("bir_receipt_{i}.txt")),
            format!(
                "Official Tax Receipt #{i}\nDate: 2025-05-1{i}\nVAT Total USD 450.00 withholding receipt invoice ledger payment"
            ),
        )
        .unwrap();
        fs::write(
            root.join("School_Handouts").join(format!("cs301_week_{i}.md")),
            format!(
                "# CS301 Operating Systems Week {i}\nPrepared: 2025-09-0{i}\nLecture Handout Syllabus Grading Rubric Lab Exercises"
            ),
        )
        .unwrap();
    }

    fs::write(
        root.join("Inbox").join("new_tax_slip.txt"),
        "Official Tax Receipt #99\nDate: 2025-11-20\nVAT Total USD 610.00 withholding receipt invoice ledger payment",
    )
    .unwrap();
    fs::write(
        root.join("Inbox").join("tiny_blank.txt"),
        "ok",
    )
    .unwrap();
    fs::write(
        root.join("Inbox").join("hydro_log_1.md"),
        "Hydroponics Lettuce Nutrient Tank EC 1.8 pH 6.0 NFT Channel Pump Schedule Greenhouse Batch 1",
    )
    .unwrap();
    fs::write(
        root.join("Inbox").join("hydro_log_2.md"),
        "Hydroponics Lettuce Nutrient Tank EC 1.9 pH 5.9 NFT Channel Pump Schedule Greenhouse Batch 2",
    )
    .unwrap();

    let eng = SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None).unwrap();
    let train_rep = eng
        .train_personal_folders(Some(PersonalTrainConfig::default()))
        .unwrap();
    assert_eq!(train_rep.folder_count, 2);
    assert_eq!(train_rep.file_count, 6);
    assert!(train_rep.elapsed_ms < 10_000.0);
    assert!(train_rep.artifact_bytes < 2 * 1024 * 1024);

    let csv_path = root.join(".sbup").join("sort_preview.csv");
    let preview = eng
        .propose_sort_plan(
            "Inbox",
            SortPlanOptions {
                create_manifest: true,
                keep_original_names: true,
                stage_review_queue: false,
                csv_out: Some(csv_path.clone()),
            },
        )
        .unwrap();
    assert!(csv_path.is_file());

    let tax_row = preview
        .rows
        .iter()
        .find(|r| r.old_path == "Inbox/new_tax_slip.txt")
        .unwrap();
    assert_eq!(tax_row.plan.target_folder, "Tax_Receipts");
    assert_eq!(tax_row.plan.route_source, RouteSource::PersonalTrainer);
    assert!(!tax_row.plan.needs_review);
    assert_eq!(tax_row.plan.iso_date.as_deref(), Some("2025-11-20"));

    let blank_row = preview
        .rows
        .iter()
        .find(|r| r.old_path == "Inbox/tiny_blank.txt")
        .unwrap();
    assert!(blank_row.plan.needs_review);
    let manifest = preview.manifest.unwrap();
    assert_eq!(manifest.kind, ManifestKind::BatchSort);
    assert!(
        !manifest
            .operations
            .iter()
            .any(|op| op.old_rel_path == "Inbox/tiny_blank.txt")
    );

    let fb = eng
        .record_routing_feedback("Inbox/hydro_log_1.md", "Garden_Hydroponics", "review_queue")
        .unwrap();
    assert_eq!(fb.chosen_folder, "Garden_Hydroponics");
    assert!(fb.update_ms < 50.0);

    let eng_reopened =
        SbupEngine::open(root, IndexLocation::InsideRoot, UiPrefs::default(), None).unwrap();
    let after_fb = eng_reopened
        .propose_sort_plan(
            "Inbox",
            SortPlanOptions {
                create_manifest: true,
                keep_original_names: true,
                stage_review_queue: false,
                csv_out: None,
            },
        )
        .unwrap();
    let hydro2 = after_fb
        .rows
        .iter()
        .find(|r| r.old_path == "Inbox/hydro_log_2.md")
        .unwrap();
    assert_eq!(hydro2.plan.target_folder, "Garden_Hydroponics");
    assert_eq!(hydro2.plan.route_source, RouteSource::PersonalTrainer);
    assert!(!hydro2.plan.needs_review);

    let orig_hash = compute_file_hashes(&root.join("Inbox/hydro_log_2.md"))
        .unwrap()
        .sha256;
    let m2 = after_fb.manifest.unwrap();
    let applied = eng_reopened
        .apply_manifest(&m2.manifest_id, &m2.manifest_sha256)
        .unwrap();
    assert!(root.join("Garden_Hydroponics/hydro_log_2.md").is_file());
    assert!(root.join("Inbox/tiny_blank.txt").is_file());

    let undone = eng_reopened.undo_transaction(&applied.tx_id).unwrap();
    assert_eq!(undone.restored_count, applied.applied_count);
    assert!(root.join("Inbox/hydro_log_2.md").is_file());
    assert_eq!(
        compute_file_hashes(&root.join("Inbox/hydro_log_2.md"))
            .unwrap()
            .sha256,
        orig_hash
    );

    let after_undo = eng_reopened
        .propose_sort_plan(
            "Inbox",
            SortPlanOptions {
                create_manifest: false,
                keep_original_names: true,
                stage_review_queue: false,
                csv_out: None,
            },
        )
        .unwrap();
    let hydro2_after_undo = after_undo
        .rows
        .iter()
        .find(|r| r.old_path == "Inbox/hydro_log_2.md")
        .unwrap();
    assert_ne!(hydro2_after_undo.plan.target_folder, "Garden_Hydroponics");
}

#[test]
fn sprint2_engine_commands_handle_teach_feedback_and_sort_with_semver_guard() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("Inbox")).unwrap();
    fs::write(
        root.join("Inbox").join("sdk_release_notes.docx"),
        "Release notes for SDK 1.6.29 and v3.4.27 deployed on host 192.168.10.25 with no valid date present anywhere inside this note.",
    )
    .unwrap();

    let mut eng = SbupEngine::new(UiPrefs::default());
    let scan_ev = eng.handle_command(EngineCommand::ScanRoot {
        root: root.to_string_lossy().to_string(),
        use_turbo_ntfs: false,
    });
    assert!(matches!(scan_ev, EngineEvent::ScanProgress { .. }));

    let sort_ev = eng.handle_command(EngineCommand::ProposeSort {
        subpath: "Inbox".to_string(),
    });
    match sort_ev {
        EngineEvent::SortPreview { decisions, .. } => {
            assert_eq!(decisions.len(), 1);
            assert_eq!(decisions[0].iso_date, None);
            assert!(decisions[0].suggested_filename.ends_with(".docx"));
        }
        other => panic!("unexpected event: {other:?}"),
    }
}

#[test]
fn sprint6_teach_folder_accuracy_check_and_reset_memory_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("AgentSkills")).unwrap();
    fs::create_dir_all(root.join("GameFiles")).unwrap();
    fs::write(
        root.join("AgentSkills").join("SKILL.md"),
        "# Coding Agent Skill\nInstructions for autonomous tool routing, prompt orchestration, and MCP workflow automation for an AI agent.",
    )
    .unwrap();
    fs::write(
        root.join("AgentSkills").join("agent_manifest.json"),
        "{\"name\":\"research-skill\",\"kind\":\"ai-agent-skill\",\"tools\":[\"search\",\"summarize\"]}",
    )
    .unwrap();
    fs::write(
        root.join("GameFiles").join("campaign_slot1.sav"),
        "GAME_SAVE_SLOT_01_RPG_INVENTORY_HP_999",
    )
    .unwrap();
    fs::write(
        root.join("GameFiles").join("graphics_settings.ini"),
        "[Video]\nResolution=1920x1080\nFPSLimit=144\nAntiAliasing=TAA\n",
    )
    .unwrap();

    let mut eng = SbupEngine::new(UiPrefs::default());
    let scan_ev = eng.handle_command(EngineCommand::ScanRoot {
        root: root.to_string_lossy().to_string(),
        use_turbo_ntfs: false,
    });
    assert!(matches!(scan_ev, EngineEvent::ScanProgress { .. }));

    let teach_skill = eng.handle_command(EngineCommand::TeachFolder {
        folder_rel_path: "AgentSkills".to_string(),
        description: "This is a skill folder for an AI agent".to_string(),
    });
    match teach_skill {
        EngineEvent::FolderTaught {
            folder,
            total_taught,
            ..
        } => {
            assert_eq!(folder.rel_path, "AgentSkills");
            assert_eq!(folder.files_learned, 2);
            assert_eq!(total_taught, 1);
        }
        other => panic!("unexpected teach event: {other:?}"),
    }

    let teach_game = eng.handle_command(EngineCommand::TeachFolder {
        folder_rel_path: "GameFiles".to_string(),
        description: "This is a game file".to_string(),
    });
    assert!(matches!(
        teach_game,
        EngineEvent::FolderTaught {
            total_taught: 2,
            ..
        }
    ));

    let acc_ev = eng.handle_command(EngineCommand::CheckSortAccuracy {
        subpath: ".".to_string(),
    });
    match acc_ev {
        EngineEvent::SortAccuracyReady(rep) => {
            assert!(rep.evaluated_files >= 2);
            assert!(rep.overall_accuracy_pct >= 50.0);
            assert!(!rep.per_folder.is_empty());
        }
        other => panic!("unexpected accuracy event: {other:?}"),
    }

    let reset_learned = eng.handle_command(EngineCommand::ResetMemory {
        scope: sbup_api::ResetMemoryScope::LearnedFoldersOnly,
    });
    match reset_learned {
        EngineEvent::MemoryReset {
            cleared_folders, ..
        } => {
            assert_eq!(cleared_folders, 2);
        }
        other => panic!("unexpected reset event: {other:?}"),
    }
    assert_eq!(eng.personal_folder_count(), 0);
    assert!(eng.index().unwrap().indexed_file_count() >= 4);

    let reset_all = eng.handle_command(EngineCommand::ResetMemory {
        scope: sbup_api::ResetMemoryScope::AllMemory,
    });
    match reset_all {
        EngineEvent::MemoryReset { cleared_files, .. } => {
            assert!(cleared_files >= 4);
        }
        other => panic!("unexpected full reset event: {other:?}"),
    }
    assert_eq!(eng.index().unwrap().indexed_file_count(), 0);
    assert!(root.join("AgentSkills").join("SKILL.md").is_file());
    assert!(root.join("GameFiles").join("campaign_slot1.sav").is_file());
}
