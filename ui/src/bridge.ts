import type { EngineCommand, EngineEvent, RustErrorLogEntry } from './types';

interface TauriInternals {
  invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

declare global {
  interface Window {
    __TAURI_INTERNALS__?: TauriInternals;
  }
}

type ErrorHook = () => void;
const errorHooks = new Set<ErrorHook>();

export function onRustErrorLogged(cb: ErrorHook): () => void {
  errorHooks.add(cb);
  return () => errorHooks.delete(cb);
}

function notifyErrorHooks() {
  for (const cb of errorHooks) {
    cb();
  }
}

function tauriInvoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const api = window.__TAURI_INTERNALS__?.invoke;
  if (typeof api !== 'function') {
    return Promise.reject(new Error('Tauri desktop runtime is required. Launch sbup.exe instead of opening in a browser.'));
  }
  return api<T>(cmd, args);
}

export async function pickFolder(): Promise<string | null> {
  return tauriInvoke<string | null>('pick_folder');
}

export async function dispatchCommand(cmd: EngineCommand): Promise<EngineEvent> {
  try {
    const ev = await tauriInvoke<EngineEvent>('dispatch_command', { cmd });
    if (ev && typeof ev === 'object' && 'Error' in ev) {
      console.error('[Sbup Rust Error]', cmd, ev.Error);
      notifyErrorHooks();
    }
    return ev;
  } catch (err) {
    console.error('[Sbup IPC Error]', cmd, err);
    notifyErrorHooks();
    throw err;
  }
}

export async function loadUiSession(): Promise<string | null> {
  return tauriInvoke<string | null>('load_ui_session');
}

export async function saveUiSession(payload: string): Promise<void> {
  return tauriInvoke<void>('save_ui_session', { payload });
}

export async function clearUiSession(): Promise<void> {
  return tauriInvoke<void>('clear_ui_session');
}

export async function getDefaultScanRoot(): Promise<string> {
  return tauriInvoke<string>('get_default_scan_root');
}

export async function pathExists(path: string): Promise<boolean> {
  return tauriInvoke<boolean>('path_exists', { path });
}

export async function startNtfsHelper(): Promise<string> {
  return tauriInvoke<string>('start_ntfs_helper');
}

export async function checkNtfsHelper(): Promise<boolean> {
  return tauriInvoke<boolean>('check_ntfs_helper');
}

export async function getRustErrorLogs(): Promise<RustErrorLogEntry[]> {
  return tauriInvoke<RustErrorLogEntry[]>('get_rust_error_logs');
}

export async function clearRustErrorLogs(): Promise<void> {
  return tauriInvoke<void>('clear_rust_error_logs');
}
