use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use sbup_api::{SearchQuery, UiPrefs};
use sbup_engine::{SbupEngine, default_app_data_db_path};
use sbup_index::IndexLocation;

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
    SbupEngine::open(&root, location, UiPrefs::default(), svd_dir.as_deref())
        .map_err(|e| e.to_string())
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
            "Sbup v{} (turbo_ntfs={}, threads={})",
            env!("CARGO_PKG_VERSION"),
            engine.prefs().turbo_ntfs_enabled,
            engine.prefs().max_worker_threads
        );
        return Ok(());
    }

    let sub = args[1].as_str();
    let rest = &args[2..];

    match sub {
        "scan" => {
            let eng = open_engine_from_args(rest)?;
            let subpath = flag_value(rest, "--subpath").unwrap_or_else(|| ".".to_string());
            let m = eng.refresh_index(&subpath).map_err(|e| e.to_string())?;
            println!(
                "Scanned {} files ({} indexed, {} unchanged, {} removed | skipped locks={}, reparse={}, unsafe={}) in {:.2} ms | DB {:.1} KB",
                m.total_files,
                m.indexed_new_or_changed,
                m.unchanged_skipped,
                m.removed_files,
                m.skipped_lock_files,
                m.skipped_reparse_points,
                m.skipped_unsafe_names,
                m.elapsed_ms,
                m.db_size_kb,
            );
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
        "bench" => {
            let n = flag_value(rest, "--files")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(400);
            run_bench(n)?;
        }
        other => {
            return Err(format!(
                "unknown subcommand {other:?}; expected scan, search, dedup, plan-move, apply, undo, journal, or bench"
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
