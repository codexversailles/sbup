#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::{Mutex, mpsc};
use std::thread;

use sbup_api::{EngineCommand, EngineEvent, UiPrefs};
use sbup_engine::SbupEngine;

struct WorkerRequest {
    cmd: EngineCommand,
    reply: mpsc::Sender<EngineEvent>,
}

struct EngineBridge {
    tx: Mutex<mpsc::Sender<WorkerRequest>>,
}

#[tauri::command]
async fn dispatch_command(
    state: tauri::State<'_, EngineBridge>,
    cmd: EngineCommand,
) -> Result<EngineEvent, String> {
    let tx = state
        .tx
        .lock()
        .map_err(|_| "engine worker lock poisoned".to_string())?
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(WorkerRequest {
            cmd,
            reply: reply_tx,
        })
        .map_err(|_| "engine worker disconnected".to_string())?;
        reply_rx
            .recv()
            .map_err(|_| "engine worker closed reply channel".to_string())
    })
    .await
    .map_err(|e| format!("worker join error: {e}"))?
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
    let (req_tx, req_rx) = mpsc::channel::<WorkerRequest>();
    thread::spawn(move || {
        let mut engine = SbupEngine::new(UiPrefs::default());
        while let Ok(req) = req_rx.recv() {
            let ev = engine.handle_command(req.cmd);
            let _ = req.reply.send(ev);
        }
    });

    tauri::Builder::default()
        .manage(EngineBridge {
            tx: Mutex::new(req_tx),
        })
        .invoke_handler(tauri::generate_handler![dispatch_command, pick_folder])
        .run(tauri::generate_context!())
        .expect("failed to run Sbup desktop app");
}
