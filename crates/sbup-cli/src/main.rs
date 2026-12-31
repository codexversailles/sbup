use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use sbup_api::{SearchQuery, UiPrefs};
use sbup_contracts::RouteSource;
use sbup_engine::{
    ExtendedSortOptions, SbupEngine, SortMode, SortPlanOptions, default_app_data_db_path,
};
use sbup_index::IndexLocation;
use sbup_router::{MediaSortOptions, PersonalTrainConfig};

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn open_engine_from_args(args: &[String]) -> Result<SbupEngine, String> {
    let root = flag_value(args, "--root").ok_or_else(|| "missing --root <PATH>".to_string())?;
    let location = if let Some(custom) = flag_value(args, "--db-path") {
        IndexLocation::CustomDb(PathBuf::from(custom))
    } else if has_flag(args, "--app-data-db") {
        let p = default_app_data_db_path(&root).map_err(|e| e.to_string())?;
        IndexLocation::CustomDb(p)
    } else {
        IndexLocation::InsideRoot
    };
    let svd_dir = flag_value(args, "--svd-dir").map(PathBuf::from);
    let router_dir = flag_value(args, "--router-dir").map(PathBuf::from);
    let brain_dir = flag_value(args, "--brain-dir").map(PathBuf::from);
    let mut prefs = UiPrefs::default();
    if has_flag(args, "--turbo") {
        prefs.turbo_ntfs_enabled = true;
    }
    if has_flag(args, "--no-ocr") {
        prefs.ocr_enabled = false;
    }
    if let Some(mb) = flag_value(args, "--max-ram-mb").and_then(|v| v.parse::<u32>().ok()) {
        prefs.max_ram_mb = mb.clamp(128, 4096);
    }
    let eng = SbupEngine::open_with_models(
        &root,
        location,
        prefs,
        svd_dir.as_deref(),
        router_dir.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    if let Some(bdir) = brain_dir {
        eng.with_brain_dir(bdir).map_err(|e| e.to_string())
    } else {
        Ok(eng)
    }
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

fn run_bench(file_count: usize) -> Result<(), String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let dir = env::temp_dir().join(format!("sbup_bench_{stamp}"));
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let folders = ["Finance", "School", "Notes", "Archive", "Projects", "Inbox"];
    for f in folders {
        fs::create_dir_all(dir.join(f)).map_err(|e| e.to_string())?;
    }
    for i in 0..file_count {
        let folder = folders[i % folders.len()];
        let body = format!(
            "Document #{i} in {folder}\nDate: 2025-03-{:02}\nTopic: quarterly audit invoice budget notes item_{i}\n",
            (i % 28) + 1
        );
        fs::write(dir.join(folder).join(format!("doc_{i:04}.txt")), body)
            .map_err(|e| e.to_string())?;
    }

    let eng = SbupEngine::open(&dir, IndexLocation::InsideRoot, UiPrefs::default(), None)
        .map_err(|e| e.to_string())?;
    let cold = eng.refresh_index(".").map_err(|e| e.to_string())?;
    let warm = eng.refresh_index(".").map_err(|e| e.to_string())?;

    let mut search_ms = Vec::new();
    for i in 0..25 {
        let q = format!("quarterly audit item_{}", (i * 13) % file_count);
        let t0 = Instant::now();
        let resp = eng
            .search_files(&SearchQuery {
                query: q,
                date_from: None,
                date_to: None,
                ext: None,
                top_k: 5,
            })
            .map_err(|e| e.to_string())?;
        search_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        if resp.hits.is_empty() {
            return Err("benchmark search returned empty hits".to_string());
        }
    }
    search_ms.sort_by(|a, b| a.total_cmp(b));
    let p50 = search_ms[search_ms.len() / 2];

    let manifest = eng
        .propose_move_plan("Inbox/doc_0005.txt", "Archive", "bench_move")
        .map_err(|e| e.to_string())?;
    let applied = eng
        .apply_manifest(&manifest.manifest_id, &manifest.manifest_sha256)
        .map_err(|e| e.to_string())?;
    let undone = eng
        .undo_transaction(&applied.tx_id)
        .map_err(|e| e.to_string())?;

    let speedup = cold.elapsed_ms / warm.elapsed_ms.max(0.001);
    println!(
        "Bench ({} files | embedder={}): cold={:.2} ms | warm={:.2} ms ({:.1}x faster) | search_p50={:.2} ms | apply={:.2} ms | undo={:.2} ms | db={:.1} KB",
        cold.total_files,
        eng.index().map_err(|e| e.to_string())?.embedder_mode(),
        cold.elapsed_ms,
        warm.elapsed_ms,
        speedup,
        p50,
        applied.elapsed_ms,
        undone.elapsed_ms,
        warm.db_size_kb,
    );

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 {
        let engine = SbupEngine::new(UiPrefs::default());
        println!(
            "Sbup v{} (turbo_ntfs={}, threads={}, ram_budget_mb={})",
            env!("CARGO_PKG_VERSION"),
            engine.prefs().turbo_ntfs_enabled,
            engine.prefs().max_worker_threads,
            engine.prefs().max_ram_mb
        );
        return Ok(());
    }

    let sub = args[1].as_str();
    let rest = &args[2..];

    match sub {
        "scan" => {
            let eng = open_engine_from_args(rest)?;
            let subpath = flag_value(rest, "--subpath").unwrap_or_else(|| ".".to_string());
            let mut opts = eng.default_refresh_options();
            opts.use_turbo_ntfs = has_flag(rest, "--turbo");
            opts.ocr_enabled = !has_flag(rest, "--no-ocr");
            opts.include_excluded = has_flag(rest, "--include-excluded");
            opts.tier1_only = has_flag(rest, "--tier1-only");
            let m = eng
                .refresh_index_with_options(&subpath, &opts)
                .map_err(|e| e.to_string())?;
            println!(
                "Scanned {} files [{}] ({} indexed, {} unchanged, {} excluded, {} removed | OCR pages={}, cache_hits={} | skipped locks={}, reparse={}, unsafe={}) in {:.2} ms | DB {:.1} KB",
                m.total_files,
                m.scan_mode,
                m.indexed_new_or_changed,
                m.unchanged_skipped,
                m.excluded_files,
                m.removed_files,
                m.ocr_pages_run,
                m.ocr_cache_hits,
                m.skipped_lock_files,
                m.skipped_reparse_points,
                m.skipped_unsafe_names,
                m.elapsed_ms,
                m.db_size_kb,
            );
            if let Some(note) = m.fallback_note {
                println!("  note: {note}");
            }
        }
        "drive-map" => {
            let eng = open_engine_from_args(rest)?;
            let subpath = flag_value(rest, "--subpath").unwrap_or_else(|| ".".to_string());
            let top_n = flag_value(rest, "--top")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(15);
            let mut opts = eng.default_refresh_options();
            opts.use_turbo_ntfs = has_flag(rest, "--turbo");
            opts.include_excluded = has_flag(rest, "--include-excluded");
            opts.tier1_only = true;
            let map = eng
                .drive_map(&subpath, top_n, &opts)
                .map_err(|e| e.to_string())?;
            println!("\n=== Sbup Drive Map [{}] ({:.2} ms) ===", map.scan_mode, map.elapsed_ms);
            println!(
                "  Total files    : {} ({})",
                map.total_files,
                format_bytes(map.total_bytes)
            );
            println!("  Document files : {}", map.doc_files);
            println!(
                "  Auto-excluded  : {} ({}) [skipped during text indexing]",
                map.excluded_files,
                format_bytes(map.excluded_bytes)
            );
            if let Some(note) = map.fallback_note {
                println!("  Note           : {note}");
            }
            println!("\nTop Folders:");
            for f in map.folders {
                let status = if f.is_excluded {
                    "auto-excluded"
                } else {
                    "indexed"
                };
                println!(
                    "  {:>10} | {:>6} files ({:>4} docs) | {:<13} | {}",
                    format_bytes(f.total_bytes),
                    f.file_count,
                    f.doc_count,
                    status,
                    f.folder
                );
            }
        }
        "summarize" => {
            let eng = open_engine_from_args(rest)?;
            let file = flag_value(rest, "--file")
                .ok_or_else(|| "missing --file <REL_PATH>".to_string())?;
            let max_s = flag_value(rest, "--sentences")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4);
            let res = eng
                .summarize_file(&file, max_s)
                .map_err(|e| e.to_string())?;
            let tag = if res.cached { "cached" } else { "computed" };
            println!(
                "\nSummary for {} ({} sentence(s), {}, {:.2} ms):",
                res.rel_path,
                res.sentences.len(),
                tag,
                res.elapsed_ms
            );
            if res.sentences.is_empty() {
                println!("  (no readable text to summarize)");
            } else {
                for (idx, s) in res.sentences.iter().enumerate() {
                    println!("  {}. {}", idx + 1, s);
                }
            }
        }
        "ocr" => {
            let eng = open_engine_from_args(rest)?;
            let file = flag_value(rest, "--file")
                .ok_or_else(|| "missing --file <REL_PATH>".to_string())?;
            let max_p = flag_value(rest, "--pages")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(5);
            let res = eng.inspect_ocr(&file, max_p).map_err(|e| e.to_string())?;
            let tag = if res.cached { "cache hit" } else { "fresh OCR" };
            println!(
                "OCR {} [lang={}, pages={}, boxes={}, {}, {:.2} ms]",
                res.rel_path,
                res.lang,
                res.page_count,
                res.boxes.len(),
                tag,
                res.elapsed_ms
            );
            if res.text.trim().is_empty() {
                println!("  (no readable text detected)");
            } else {
                println!("\n{}", res.text);
            }
        }
        "search" => {
            let eng = open_engine_from_args(rest)?;
            let query = flag_value(rest, "--query")
                .ok_or_else(|| "missing --query <TEXT>".to_string())?;
            let top_k = flag_value(rest, "--top-k")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(5);
            let resp = eng
                .search_files(&SearchQuery {
                    query,
                    date_from: flag_value(rest, "--date-from"),
                    date_to: flag_value(rest, "--date-to"),
                    ext: flag_value(rest, "--ext"),
                    top_k,
                })
                .map_err(|e| e.to_string())?;
            println!(
                "Search {:?} -> {} hit(s) in {:.2} ms (fast_path={}, mode={})",
                resp.query,
                resp.hits.len(),
                resp.elapsed_ms,
                resp.fast_path_used,
                resp.embedder_mode
            );
            for (idx, h) in resp.hits.iter().enumerate() {
                println!("\n[{}] {} (score {:.4})", idx + 1, h.rel_path, h.score);
                println!("    {}", h.snippet);
            }
        }
        "dedup" => {
            let eng = open_engine_from_args(rest)?;
            let subpath = flag_value(rest, "--subpath").unwrap_or_else(|| ".".to_string());
            if has_flag(rest, "--plan") {
                let out = eng
                    .propose_dedup_quarantine_plan(&subpath)
                    .map_err(|e| e.to_string())?;
                println!(
                    "Duplicate clusters: {} | exact={} near={} partial={} | template_siblings_protected={}",
                    out.report.clusters.len(),
                    out.report.exact_pairs,
                    out.report.near_pairs,
                    out.report.partial_pairs,
                    out.report.template_siblings_blocked
                );
                if let Some(m) = out.manifest {
                    println!(
                        "Dry-run quarantine manifest: id={} sha256={} ops={}",
                        m.manifest_id,
                        m.manifest_sha256,
                        m.operations.len()
                    );
                    for op in &m.operations {
                        println!("  QUARANTINE {} -> {}", op.old_rel_path, op.new_rel_path);
                    }
                }
            } else {
                let rep = eng.find_duplicates(&subpath).map_err(|e| e.to_string())?;
                println!(
                    "Duplicate clusters: {} | exact={} near={} partial={} | template_siblings_protected={}",
                    rep.clusters.len(),
                    rep.exact_pairs,
                    rep.near_pairs,
                    rep.partial_pairs,
                    rep.template_siblings_blocked
                );
                for c in &rep.clusters {
                    println!(
                        "  KEEP {} | DUPS: {} ({})",
                        c.primary_path,
                        c.duplicate_paths.join(", "),
                        c.reason
                    );
                }
            }
        }
        "plan-move" => {
            let eng = open_engine_from_args(rest)?;
            let file = flag_value(rest, "--file")
                .ok_or_else(|| "missing --file <REL_PATH>".to_string())?;
            let to = flag_value(rest, "--to")
                .ok_or_else(|| "missing --to <FOLDER>".to_string())?;
            let m = eng
                .propose_move_plan(&file, &to, "cli_move")
                .map_err(|e| e.to_string())?;
            println!(
                "Dry-run manifest: id={} sha256={} ops={}",
                m.manifest_id,
                m.manifest_sha256,
                m.operations.len()
            );
            for op in &m.operations {
                println!("  MOVE {} -> {}", op.old_rel_path, op.new_rel_path);
            }
        }
        "apply" => {
            let eng = open_engine_from_args(rest)?;
            let mid = flag_value(rest, "--manifest")
                .ok_or_else(|| "missing --manifest <ID>".to_string())?;
            let sha = flag_value(rest, "--sha256")
                .ok_or_else(|| "missing --sha256 <HEX>".to_string())?;
            let r = eng.apply_manifest(&mid, &sha).map_err(|e| e.to_string())?;
            println!(
                "Applied {} operation(s) in {:.2} ms | tx_id={}",
                r.applied_count, r.elapsed_ms, r.tx_id
            );
        }
        "undo" => {
            let eng = open_engine_from_args(rest)?;
            let tx = flag_value(rest, "--tx").ok_or_else(|| "missing --tx <ID>".to_string())?;
            let r = eng.undo_transaction(&tx).map_err(|e| e.to_string())?;
            println!(
                "Undid {} operation(s) in {:.2} ms | tx_id={}",
                r.restored_count, r.elapsed_ms, r.tx_id
            );
        }
        "journal" => {
            let eng = open_engine_from_args(rest)?;
            let limit = flag_value(rest, "--limit")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(20);
            let entries = eng.list_journal(limit).map_err(|e| e.to_string())?;
            println!("Undo journal ({} row(s)):", entries.len());
            for e in entries {
                println!(
                    "  {} [{}] {} {} -> {} ({})",
                    e.tx_id, e.status, e.op, e.old_rel_path, e.new_rel_path, e.timestamp
                );
            }
        }
        "teach" => {
            let eng = open_engine_from_args(rest)?;
            let mut cfg = PersonalTrainConfig::default();
            if let Some(min_d) = flag_value(rest, "--min-docs").and_then(|v| v.parse::<usize>().ok())
            {
                cfg.min_docs_per_folder = min_d.max(1);
            }
            let rep = eng
                .train_personal_folders(Some(cfg))
                .map_err(|e| e.to_string())?;
            println!(
                "Learned {} folder(s) from {} file(s) in {:.2} ms | leave-one-out acc {:.1}% | model {:.1} KB",
                rep.folder_count,
                rep.file_count,
                rep.elapsed_ms,
                rep.loo_accuracy * 100.0,
                (rep.artifact_bytes as f64) / 1024.0,
            );
            for (folder, cnt) in rep.folders {
                println!("  {} ({} files)", folder, cnt);
            }
        }
        "sort" => {
            let eng = open_engine_from_args(rest)?;
            let subpath = flag_value(rest, "--subpath").unwrap_or_else(|| ".".to_string());
            let show_all = has_flag(rest, "--all");
            let keep_names = has_flag(rest, "--keep-names");
            let mode_str = flag_value(rest, "--mode").unwrap_or_else(|| "all".to_string());
            let mode = match mode_str.to_ascii_lowercase().as_str() {
                "docs" | "doc" => SortMode::DocsOnly,
                "photos" | "photo" | "media" => SortMode::Photos,
                "nondocs" | "nondoc" => SortMode::NonDocs,
                "all" => SortMode::All,
                other => {
                    return Err(format!(
                        "invalid --mode {other:?}; expected docs, photos, nondocs, or all"
                    ));
                }
            };
            let gap_hours = flag_value(rest, "--event-gap-hours")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(4);
            let opts = SortPlanOptions {
                create_manifest: has_flag(rest, "--plan"),
                keep_original_names: keep_names,
                stage_review_queue: has_flag(rest, "--stage-review-queue"),
                csv_out: flag_value(rest, "--csv").map(PathBuf::from),
            };
            let ext_opts = ExtendedSortOptions {
                mode,
                top_level_only: has_flag(rest, "--top-level-only"),
                protect_bundles: !has_flag(rest, "--include-bundles"),
                include_code_and_data: has_flag(rest, "--include-code"),
                skip_refresh_if_indexed: false,
                media: MediaSortOptions {
                    group_events: has_flag(rest, "--group-events"),
                    event_gap_hours: gap_hours.max(1),
                    split_raw: has_flag(rest, "--split-raw"),
                    by_camera: has_flag(rest, "--by-camera"),
                    preserve_named_albums: !has_flag(rest, "--no-album-names"),
                    max_year: 2026,
                },
            };
            let out = eng
                .propose_extended_sort_plan(&subpath, opts, ext_opts)
                .map_err(|e| e.to_string())?;

            let mut to_move: std::collections::BTreeMap<
                String,
                Vec<(String, String, f32, &'static str)>,
            > = std::collections::BTreeMap::new();
            let mut needs_review: Vec<(String, f32, String)> = Vec::new();
            let mut in_place_count = 0usize;

            for r in &out.rows {
                let cur_parent = r
                    .old_path
                    .rsplit_once('/')
                    .map(|(p, _)| p)
                    .unwrap_or("");
                let file_name = r
                    .old_path
                    .rsplit_once('/')
                    .map(|(_, f)| f)
                    .unwrap_or(&r.old_path);
                let same_folder = cur_parent.eq_ignore_ascii_case(&r.plan.target_folder);
                if same_folder && (keep_names || r.old_path.eq_ignore_ascii_case(&r.proposed_path)) {
                    in_place_count += 1;
                    if !show_all {
                        continue;
                    }
                }
                if r.plan.needs_review {
                    let why = if r.plan.confidence <= 0.001 {
                        if eng.prefs().ocr_enabled {
                            "no readable text".to_string()
                        } else {
                            "empty or image/scan (needs OCR)".to_string()
                        }
                    } else {
                        "unsure".to_string()
                    };
                    needs_review.push((file_name.to_string(), r.plan.confidence * 100.0, why));
                } else {
                    let tag = match r.plan.route_source {
                        RouteSource::PersonalTrainer => "learned",
                        RouteSource::MediaExif => "exif/date",
                        RouteSource::MetadataRule => "file-type",
                        RouteSource::ModernBase | RouteSource::ReviewFallback => "built-in",
                    };
                    to_move
                        .entry(r.plan.target_folder.clone())
                        .or_default()
                        .push((
                            file_name.to_string(),
                            r.plan.suggested_filename.clone(),
                            r.plan.confidence * 100.0,
                            tag,
                        ));
                }
            }

            let move_total: usize = to_move.values().map(Vec::len).sum();
            println!(
                "\n=== Sbup Sort Preview [mode={}] (read-only, 0 files moved) ===",
                mode_str.to_ascii_lowercase()
            );
            println!("  Files checked     : {}", out.rows.len());
            println!("  Ready to move     : {}", move_total);
            println!("  Already in place  : {} (hidden; pass --all to list)", in_place_count);
            println!("  Left untouched    : {} (needs review)", needs_review.len());
            if out.protected_bundle_count > 0 {
                println!(
                    "  Protected bundles : {} app/project folder(s) ({} internal files kept intact)",
                    out.protected_bundle_count, out.protected_bundle_files
                );
            }
            if out.skipped_non_doc_count > 0 {
                println!(
                    "  Skipped system    : {} (desktop.ini, shortcuts, or out-of-mode files)",
                    out.skipped_non_doc_count
                );
            }

            let item_cap = if show_all { usize::MAX } else { 15 };
            if !to_move.is_empty() {
                println!("\nProposed Moves (grouped by destination folder):");
                for (folder, items) in &to_move {
                    println!("\n  -> {}/  ({} file(s))", folder, items.len());
                    for (src_name, dst_name, pct, tag) in items.iter().take(item_cap) {
                        if src_name.eq_ignore_ascii_case(dst_name) {
                            println!("     - {}  ({:.0}%, {})", src_name, pct, tag);
                        } else {
                            println!(
                                "     - {}  ->  {}  ({:.0}%, {})",
                                src_name, dst_name, pct, tag
                            );
                        }
                    }
                    if items.len() > item_cap {
                        println!(
                            "     ... and {} more file(s) (pass --all to list every file)",
                            items.len() - item_cap
                        );
                    }
                }
            }

            if !needs_review.is_empty() {
                println!("\nNeeds Review (stayed where they are):");
                let rev_cap = if show_all { usize::MAX } else { 25 };
                for (name, pct, why) in needs_review.iter().take(rev_cap) {
                    if *pct > 0.1 {
                        println!("  - {}  ({:.0}%, {})", name, pct, why);
                    } else {
                        println!("  - {}  ({})", name, why);
                    }
                }
                if needs_review.len() > rev_cap {
                    println!(
                        "  ... and {} more file(s) left untouched (pass --all to list every file)",
                        needs_review.len() - rev_cap
                    );
                }
            }

            if let Some(m) = out.manifest {
                println!(
                    "\nDry-run plan saved (nothing moved yet):\n  manifest : {}\n  sha256   : {}\n  moves    : {}",
                    m.manifest_id,
                    m.manifest_sha256,
                    m.operations.len()
                );
            }
        }
        "feedback" => {
            let eng = open_engine_from_args(rest)?;
            let file = flag_value(rest, "--file")
                .ok_or_else(|| "missing --file <REL_PATH>".to_string())?;
            let folder = flag_value(rest, "--folder")
                .ok_or_else(|| "missing --folder <TARGET_FOLDER>".to_string())?;
            let source =
                flag_value(rest, "--source").unwrap_or_else(|| "review_queue".to_string());
            let rec = eng
                .record_routing_feedback(&file, &folder, &source)
                .map_err(|e| e.to_string())?;
            println!(
                "Learned feedback in {:.2} ms: {} (was {}, now {}) [source={}]",
                rec.update_ms, rec.rel_path, rec.predicted_folder, rec.chosen_folder, rec.source
            );
        }
        "ask" => {
            let eng = open_engine_from_args(rest)?;
            let mut explicit_cmd: Option<String> = None;
            let mut positional = Vec::new();
            let mut i = 0usize;
            while i < rest.len() {
                let a = &rest[i];
                if matches!(a.as_str(), "--command" | "--cmd") {
                    let val = rest
                        .get(i + 1)
                        .filter(|v| !v.starts_with("--"))
                        .ok_or_else(|| format!("missing value for {a}"))?;
                    explicit_cmd = Some(val.clone());
                    i += 2;
                    continue;
                }
                if matches!(
                    a.as_str(),
                    "--root"
                        | "--db-path"
                        | "--svd-dir"
                        | "--router-dir"
                        | "--brain-dir"
                        | "--max-ram-mb"
                ) {
                    i += 2;
                    continue;
                }
                if matches!(
                    a.as_str(),
                    "--app-data-db" | "--turbo" | "--turbo-ntfs" | "--no-ocr"
                ) {
                    i += 1;
                    continue;
                }
                if a.starts_with("--") {
                    return Err(format!("unknown flag {a:?} for `ask` (supported: --root, --command/--cmd, --brain-dir, --app-data-db, --db-path, --max-ram-mb, --turbo, --no-ocr)"));
                }
                positional.push(a.clone());
                i += 1;
            }
            let command = explicit_cmd
                .or_else(|| (!positional.is_empty()).then(|| positional.join(" ")))
                .filter(|c| !c.trim().is_empty())
                .ok_or_else(|| {
                    "missing command text (pass \"<command>\" or --command \"<command>\")"
                        .to_string()
                })?;
            let rep = eng
                .execute_command_preview(&command)
                .map_err(|e| e.to_string())?;
            let action_json = serde_json::to_string(&rep.outcome.plan)
                .unwrap_or_else(|_| "{}".to_string());
            println!("\n=== Sbup Command Preview (read-only, 0 files moved) ===");
            println!("  Command    : {}", command);
            println!(
                "  Backend    : {} | Confidence: {:.1}% | Parse: {:.2} ms",
                rep.backend,
                rep.outcome.confidence * 100.0,
                rep.parse_ms
            );
            println!("  Action JSON: {}", action_json);
            if let Some(ref src) = rep.outcome.resolved_source {
                println!("  Target File: {}", src);
            }
            if let Some(ref note) = rep.note {
                println!("  Note       : {}", note);
            }
            if let Some(ref resp) = rep.search_response {
                println!(
                    "\nSearch Hits ({} hit(s) in {:.2} ms):",
                    resp.hits.len(),
                    resp.elapsed_ms
                );
                for (idx, h) in resp.hits.iter().take(10).enumerate() {
                    println!("  {}. {}  (score={:.4})", idx + 1, h.rel_path, h.score);
                }
            }
            if let Some(ref sum) = rep.summary {
                println!(
                    "\nSummary ({} | cached={} | {:.2} ms):",
                    sum.rel_path, sum.cached, sum.elapsed_ms
                );
                for s in &sum.sentences {
                    println!("  - {s}");
                }
            }
            if let Some(ref sort_out) = rep.sort_outcome {
                println!(
                    "\nSort Preview: checked={} | auto={} | review={} | protected_bundles={} ({} files)",
                    sort_out.rows.len(),
                    sort_out.auto_routed_count,
                    sort_out.review_count,
                    sort_out.protected_bundle_count,
                    sort_out.protected_bundle_files
                );
            }
            if let Some(clusters) = rep.dedup_clusters {
                println!("\nDuplicate Clusters Found: {}", clusters);
            }
            if let Some(ref tx_id) = rep.undo_tx_id {
                println!("\nUndo Preview: run `sbup-cli undo --root <PATH> --tx {}`", tx_id);
            }
            if let Some(ref m) = rep.outcome.manifest {
                println!(
                    "\nDry-Run Manifest Saved (0 files moved yet):\n  manifest : {}\n  sha256   : {}\n  ops      : {}",
                    m.manifest_id,
                    m.manifest_sha256,
                    m.operations.len()
                );
                for op in m.operations.iter().take(12) {
                    println!("    [{:?}] {} -> {}", op.op, op.old_rel_path, op.new_rel_path);
                }
                if m.operations.len() > 12 {
                    println!("    ... and {} more operation(s)", m.operations.len() - 12);
                }
            }
        }
        "bench" => {
            let n = flag_value(rest, "--files")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(400);
            run_bench(n)?;
        }
        other => {
            return Err(format!(
                "unknown subcommand {other:?}; expected scan, drive-map, search, summarize, ocr, dedup, teach, sort, feedback, ask, plan-move, apply, undo, journal, or bench"
            ));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
