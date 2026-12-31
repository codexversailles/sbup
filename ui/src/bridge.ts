import type { EngineCommand, EngineEvent } from './types';

interface TauriInternals {
  invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

declare global {
  interface Window {
    __TAURI_INTERNALS__?: TauriInternals;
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
  return tauriInvoke<EngineEvent>('dispatch_command', { cmd });
}
