#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use sbup_api::{EngineCommand, EngineEvent, UiPrefs};
use sbup_engine::{IndexStore, RefreshOptions, SbupEngine};
use serde::Serialize;

const MAX_SESSION_BYTES: usize = 4 * 1024 * 1024;
const MAX_ERROR_LOGS: usize = 200;

#[derive(Debug, Clone, Serialize)]
struct RustErrorLogEntry {
    id: u64,
    timestamp_ms: u64,
    source: String,
    command: String,
    message: String,
}

#[derive(Default)]
struct ErrorLogState {
    next_id: u64,
    entries: VecDeque<RustErrorLogEntry>,
}

type SharedErrorLog = Arc<Mutex<ErrorLogState>>;

fn push_rust_error(log: &SharedErrorLog, source: &str, command: &str, message: &str) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    eprintln!("[SBUP_ERR][{source}][{command}] {message}");
    if let Ok(mut guard) = log.lock() {
        guard.next_id += 1;
        let id = guard.next_id;
        if guard.entries.len() >= MAX_ERROR_LOGS {
            guard.entries.pop_front();
        }
        guard.entries.push_back(RustErrorLogEntry {
            id,
            timestamp_ms: ts,
            source: source.to_string(),
            command: command.to_string(),
            message: message.to_string(),
        });
    }
}

fn command_label(cmd: &EngineCommand) -> &'static str {
    match cmd {
        EngineCommand::OpenWorkspace { .. } => "OpenWorkspace",
        EngineCommand::GetWorkspaceStatus => "GetWorkspaceStatus",
        EngineCommand::FastScanRoot { .. } => "FastScanRoot",
        EngineCommand::ScanRoot { .. } => "ScanRoot",
        EngineCommand::GetDriveMap { .. } => "GetDriveMap",
        EngineCommand::ListScannedFiles { .. } => "ListScannedFiles",
        EngineCommand::ListFolderChildren { .. } => "ListFolderChildren",
        EngineCommand::PreviewFile { .. } => "PreviewFile",
        EngineCommand::Search(_) => "Search",
        EngineCommand::ParseCommand { .. } => "ParseCommand",
        EngineCommand::ExecuteCommandPreview { .. } => "ExecuteCommandPreview",
        EngineCommand::ProposeSort { .. } => "ProposeSort",
        EngineCommand::RunExtendedSort { .. } => "RunExtendedSort",
        EngineCommand::ProposeDedup { .. } => "ProposeDedup",
        EngineCommand::ScanDuplicates { .. } => "ScanDuplicates",
        EngineCommand::SummarizeFile { .. } => "SummarizeFile",
        EngineCommand::TrainPersonalFolders { .. } => "TrainPersonalFolders",
        EngineCommand::TeachFolder { .. } => "TeachFolder",
        EngineCommand::ForgetFolder { .. } => "ForgetFolder",
        EngineCommand::ListTaughtFolders => "ListTaughtFolders",
        EngineCommand::CheckSortAccuracy { .. } => "CheckSortAccuracy",
        EngineCommand::ResetMemory { .. } => "ResetMemory",
        EngineCommand::RecordFeedback { .. } => "RecordFeedback",
        EngineCommand::ApplyManifest { .. } => "ApplyManifest",
        EngineCommand::UndoTransaction { .. } => "UndoTransaction",
        EngineCommand::ListJournal { .. } => "ListJournal",
        EngineCommand::OpenFile { .. } => "OpenFile",
        EngineCommand::RevealInExplorer { .. } => "RevealInExplorer",
        EngineCommand::UpdatePrefs(_) => "UpdatePrefs",
    }
}

fn ui_session_path() -> PathBuf {
    let base = env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    base.join("Sbup").join("ui_session.json")
}

#[tauri::command]
fn load_ui_session() -> Result<Option<String>, String> {
    let path = ui_session_path();
    if !path.is_file() {
        return Ok(None);
    }
    let meta = fs::metadata(&path).map_err(|e| format!("session metadata error: {e}"))?;
    if meta.len() as usize > MAX_SESSION_BYTES {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path).map_err(|e| format!("session read error: {e}"))?;
    Ok(Some(raw))
}

#[tauri::command]
fn save_ui_session(payload: String) -> Result<(), String> {
    if payload.len() > MAX_SESSION_BYTES {
        return Err("session payload too large".to_string());
    }
    let path = ui_session_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("session dir error: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, payload.as_bytes()).map_err(|e| format!("session write error: {e}"))?;
    fs::rename(&tmp, &path).map_err(|e| format!("session commit error: {e}"))?;
    Ok(())
}

#[tauri::command]
fn clear_ui_session() -> Result<(), String> {
    let path = ui_session_path();
    if path.is_file() {
        fs::remove_file(&path).map_err(|e| format!("session clear error: {e}"))?;
    }
    Ok(())
}

#[tauri::command]
fn get_default_scan_root() -> Result<String, String> {
    if let Some(profile) = env::var_os("USERPROFILE") {
        let p = PathBuf::from(profile);
        if p.is_dir() {
            return Ok(p.to_string_lossy().to_string());
        }
    }
    if let (Some(drive), Some(home)) = (env::var_os("HOMEDRIVE"), env::var_os("HOMEPATH")) {
        let p = PathBuf::from(format!(
            "{}{}",
            drive.to_string_lossy(),
            home.to_string_lossy()
        ));
        if p.is_dir() {
            return Ok(p.to_string_lossy().to_string());
        }
    }
    if let Some(home) = env::var_os("HOME") {
        let p = PathBuf::from(home);
        if p.is_dir() {
            return Ok(p.to_string_lossy().to_string());
        }
    }
    let sys_drive = Path::new(r"C:\");
    if sys_drive.is_dir() {
        return Ok(sys_drive.to_string_lossy().to_string());
    }
    env::current_dir()
        .map(|p| p.to_string_lossy().to_string())
        .map_err(|e| format!("default scan root error: {e}"))
}

#[tauri::command]
fn path_exists(path: String) -> bool {
    Path::new(&path).is_dir()
}

#[tauri::command]
async fn start_ntfs_helper() -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(sbup_engine::launch_ntfs_helper_elevated)
        .await
        .map_err(|e| format!("ntfs helper join error: {e}"))?
}

#[tauri::command]
async fn check_ntfs_helper() -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(sbup_engine::ping_ntfs_helper)
        .await
        .map_err(|e| format!("ntfs ping join error: {e}"))
}

enum WorkerRequest {
    Command {
        cmd: EngineCommand,
        reply: mpsc::Sender<EngineEvent>,
    },
    PrepareBgScan {
        root: String,
        use_turbo_ntfs: bool,
        reply: mpsc::Sender<Result<(Arc<IndexStore>, RefreshOptions), String>>,
    },
}

struct EngineBridge {
    tx: Mutex<mpsc::Sender<WorkerRequest>>,
    bg_cancel: Mutex<Arc<AtomicBool>>,
    errors: SharedErrorLog,
}

impl EngineBridge {
    fn reset_bg_scan_token(&self) -> Arc<AtomicBool> {
        let fresh = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.bg_cancel.lock() {
            guard.store(true, Ordering::Relaxed);
            *guard = Arc::clone(&fresh);
        }
        fresh
    }

    fn cancel_bg_scan(&self) {
        if let Ok(guard) = self.bg_cancel.lock() {
            guard.store(true, Ordering::Relaxed);
        }
    }
}

#[tauri::command]
async fn dispatch_command(
    state: tauri::State<'_, EngineBridge>,
    cmd: EngineCommand,
) -> Result<EngineEvent, String> {
    let label = command_label(&cmd);
    let errors = state.errors.clone();
    let tx = state
        .tx
        .lock()
        .map_err(|_| {
            let msg = "engine worker lock poisoned".to_string();
            push_rust_error(&errors, "tauri", label, &msg);
            msg
        })?
        .clone();

    if let EngineCommand::ScanRoot {
        root,
        use_turbo_ntfs,
    } = cmd
    {
        let cancel = state.reset_bg_scan_token();
        let res = tauri::async_runtime::spawn_blocking(move || -> Result<EngineEvent, String> {
            let (prep_tx, prep_rx) = mpsc::channel();
            tx.send(WorkerRequest::PrepareBgScan {
                root,
                use_turbo_ntfs,
                reply: prep_tx,
            })
            .map_err(|_| "engine worker disconnected".to_string())?;
            let (store, opts) = prep_rx
                .recv()
                .map_err(|_| "engine worker closed reply channel".to_string())??;
            match store.refresh_index_with_options_cancellable(".", &opts, Some(&cancel)) {
                Ok(m) => Ok(EngineEvent::ScanProgress {
                    files_seen: m.total_files,
                    mode: m.scan_mode,
                    elapsed_ms: m.elapsed_ms,
                }),
                Err(e) => Ok(EngineEvent::Error(e.to_string())),
            }
        })
        .await
        .map_err(|e| format!("background scan join error: {e}"))?;

        return match res {
            Ok(ev) => {
                if let EngineEvent::Error(ref msg) = ev {
                    push_rust_error(&errors, "engine", label, msg);
                }
                Ok(ev)
            }
            Err(e) => {
                push_rust_error(&errors, "tauri", label, &e);
                Err(e)
            }
        };
    }

    if matches!(
        cmd,
        EngineCommand::OpenWorkspace { .. }
            | EngineCommand::FastScanRoot { .. }
            | EngineCommand::ResetMemory { .. }
    ) {
        state.cancel_bg_scan();
    }

    let res = tauri::async_runtime::spawn_blocking(move || {
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(WorkerRequest::Command {
            cmd,
            reply: reply_tx,
        })
        .map_err(|_| "engine worker disconnected".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "engine worker closed reply channel".to_string())
    })
    .await
    .map_err(|e| format!("worker join error: {e}"))?;

    match res {
        Ok(ev) => {
            if let EngineEvent::Error(ref msg) = ev {
                push_rust_error(&errors, "engine", label, msg);
            }
            Ok(ev)
        }
        Err(e) => {
            push_rust_error(&errors, "tauri", label, &e);
            Err(e)
        }
    }
}

#[tauri::command]
fn get_rust_error_logs(state: tauri::State<'_, EngineBridge>) -> Vec<RustErrorLogEntry> {
    state
        .errors
        .lock()
        .map(|g| g.entries.iter().cloned().collect())
        .unwrap_or_default()
}

#[tauri::command]
fn clear_rust_error_logs(state: tauri::State<'_, EngineBridge>) {
    if let Ok(mut guard) = state.errors.lock() {
        guard.entries.clear();
    }
}

#[tauri::command]
async fn pick_folder() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .pick_folder()
            .map(|p| p.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| format!("folder dialog error: {e}"))
}

fn main() {
    let errors: SharedErrorLog = Arc::new(Mutex::new(ErrorLogState::default()));
    let panic_errors = errors.clone();
    std::panic::set_hook(Box::new(move |info| {
        push_rust_error(&panic_errors, "panic", "runtime", &info.to_string());
    }));

    let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>();
    thread::spawn(move || {
        let mut engine = SbupEngine::new(UiPrefs::default());
        while let Ok(req) = req_rx.recv() {
            match req {
                WorkerRequest::Command { cmd, reply } => {
                    let ev = engine.handle_command(cmd);
                    let _ = reply.send(ev);
                }
                WorkerRequest::PrepareBgScan {
                    root,
                    use_turbo_ntfs,
                    reply,
                } => {
                    let res = engine
                        .prepare_background_scan(&root, use_turbo_ntfs)
                        .map_err(|e| e.to_string());
                    let _ = reply.send(res);
                }
            }
        }
    });

    tauri::Builder::default()
        .manage(EngineBridge {
            tx: Mutex::new(req_tx),
            bg_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
            errors,
        })
        .invoke_handler(tauri::generate_handler![
            dispatch_command,
            pick_folder,
            load_ui_session,
            save_ui_session,
            clear_ui_session,
            get_default_scan_root,
            path_exists,
            start_ntfs_helper,
            check_ntfs_helper,
            get_rust_error_logs,
            clear_rust_error_logs
        ])
        .run(tauri::generate_context!())
        .expect("failed to run Sbup desktop app");
}
