import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Eye,
  ExternalLink,
  FileCode,
  FileSearch,
  FileText,
  Folder,
  FolderKanban,
  FolderOpen,
  FolderSearch,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Lock,
  Monitor,
  PanelLeft,
  PanelRight,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  X,
} from 'lucide-react';
import {
  checkNtfsHelper,
  clearRustErrorLogs,
  clearUiSession,
  dispatchCommand,
  getDefaultScanRoot,
  getRustErrorLogs,
  loadUiSession,
  onRustErrorLogged,
  pathExists,
  pickFolder,
  saveUiSession,
  startNtfsHelper,
} from './bridge';
import type {
  CommandPreviewState,
  DedupPreviewState,
  DriveMapState,
  DryRunManifestV2,
  ExtendedSortState,
  FilePreviewView,
  FolderChildDirView,
  JournalTxView,
  PlannedOperationV2,
  ResetMemoryScope,
  RustErrorLogEntry,
  ScannedFileItemView,
  SearchHitView,
  SortAccuracyReportView,
  SortModeDto,
  TaughtFolderView,
  UiPrefs,
  WorkspaceStatusView,
} from './types';

type InspectorTab = 'files' | 'workspace' | 'undo' | 'settings';

const SESSION_STORAGE_KEY = 'sbup_ui_session_v1';
const MAX_SAVED_MESSAGES = 120;
const FILES_PAGE_SIZE = 2500;

interface FolderChildrenCacheEntry {
  folders: FolderChildDirView[];
  files: ScannedFileItemView[];
  total_files_in_dir: number;
}

interface FolderTreeNode {
  path: string;
  name: string;
  folders: FolderTreeNode[];
  files: ScannedFileItemView[];
  totalFiles: number;
}

function normalizeRelPath(p: string): string {
  return p.replace(/\\/g, '/').replace(/^\/+|\/+$/g, '');
}

function ancestorFolderPaths(relPath: string): string[] {
  const norm = normalizeRelPath(relPath);
  if (!norm || norm === '.') return [];
  const parts = norm.split('/').filter(Boolean);
  const out: string[] = [];
  for (let i = 0; i < parts.length - 1; i += 1) {
    out.push(parts.slice(0, i + 1).join('/'));
  }
  return out;
}

function buildFolderTree(
  files: ScannedFileItemView[],
  focusRelPath: string | null
): FolderTreeNode {
  const root: FolderTreeNode = {
    path: '.',
    name: '',
    folders: [],
    files: [],
    totalFiles: 0,
  };
  const dirIndex = new Map<string, FolderTreeNode>();
  dirIndex.set('.', root);

  const ensureDir = (dirPath: string): FolderTreeNode => {
    const existing = dirIndex.get(dirPath);
    if (existing) return existing;
    const parts = dirPath.split('/').filter(Boolean);
    let parent = root;
    let curPath = '';
    for (const part of parts) {
      curPath = curPath ? `${curPath}/${part}` : part;
      let child = dirIndex.get(curPath);
      if (!child) {
        child = { path: curPath, name: part, folders: [], files: [], totalFiles: 0 };
        dirIndex.set(curPath, child);
        parent.folders.push(child);
      }
      parent = child;
    }
    return parent;
  };

  const seenPaths = new Set<string>();
  const insertFile = (item: ScannedFileItemView) => {
    const norm = normalizeRelPath(item.rel_path);
    if (!norm || seenPaths.has(norm)) return;
    seenPaths.add(norm);
    const parentPath = dirname(norm);
    const parent = parentPath === '.' ? root : ensureDir(parentPath);
    parent.files.push({ ...item, rel_path: norm });
  };

  for (const f of files) {
    insertFile(f);
  }
  if (focusRelPath) {
    const normFocus = normalizeRelPath(focusRelPath);
    if (normFocus && !seenPaths.has(normFocus)) {
      const dotIdx = normFocus.lastIndexOf('.');
      const ext = dotIdx > normFocus.lastIndexOf('/') ? normFocus.slice(dotIdx + 1) : '';
      insertFile({
        rel_path: normFocus,
        ext,
        size_bytes: 0,
        mtime_ns: 0,
        is_text_indexed: false,
        ocr_applied: false,
        is_excluded: false,
      });
    }
  }

  const finalize = (node: FolderTreeNode): number => {
    node.folders.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }));
    node.files.sort((a, b) =>
      basename(a.rel_path).localeCompare(basename(b.rel_path), undefined, { sensitivity: 'base' })
    );
    let count = node.files.length;
    for (const child of node.folders) {
      count += finalize(child);
    }
    node.totalFiles = count;
    return count;
  };
  finalize(root);
  return root;
}

interface PersistedSession {
  version: number;
  lastRoot: string | null;
  messages: ChatMessage[];
  prefs?: UiPrefs;
}

type ChatMessage =
  | {
      id: string;
      role: 'user';
      text: string;
      time: string;
    }
  | {
      id: string;
      role: 'assistant';
      time: string;
      title: string;
      subtitle?: string;
      tone?: 'default' | 'ok' | 'warn' | 'err';
      command?: CommandPreviewState;
      search?: { query: string; hits: SearchHitView[]; elapsed_ms: number };
      summary?: { rel_path: string; sentences: string[] };
      sort?: ExtendedSortState;
      dedup?: DedupPreviewState;
      driveMap?: DriveMapState;
      appliedTxId?: string;
      undoneTxId?: string;
    };

interface FolderTransferGroup {
  folderPath: string;
  folderName: string;
  parentPath: string;
  opKind: PlannedOperationV2['op'];
  files: { name: string; relPath: string; fromPath: string; sizeBytes: number }[];
  totalBytes: number;
}

const DEFAULT_PREFS: UiPrefs = {
  turbo_ntfs_enabled: true,
  ocr_enabled: true,
  max_worker_threads: 4,
  max_ram_mb: 600,
  review_confidence_threshold_pct: 70,
};

function nowClock(): string {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function makeId(): string {
  return `${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function basename(path: string): string {
  const norm = path.replace(/\\/g, '/');
  const idx = norm.lastIndexOf('/');
  return idx >= 0 ? norm.slice(idx + 1) : norm;
}

function dirname(path: string): string {
  const norm = path.replace(/\\/g, '/');
  const idx = norm.lastIndexOf('/');
  return idx >= 0 ? norm.slice(0, idx) : '.';
}

function groupManifestByDestination(manifest: DryRunManifestV2): FolderTransferGroup[] {
  const map = new Map<string, FolderTransferGroup>();
  for (const op of manifest.operations) {
    const destDir = dirname(op.new_rel_path);
    const key = `${op.op}::${destDir}`;
    const folderName = destDir === '.' ? 'Workspace Root' : basename(destDir);
    const parentPath = destDir === '.' ? '/' : `${destDir}/`;
    const existing = map.get(key);
    const fileEntry = {
      name: basename(op.old_rel_path),
      relPath: op.old_rel_path,
      fromPath: dirname(op.old_rel_path),
      sizeBytes: op.size_bytes,
    };
    if (existing) {
      existing.files.push(fileEntry);
      existing.totalBytes += op.size_bytes;
    } else {
      map.set(key, {
        folderPath: destDir,
        folderName,
        parentPath,
        opKind: op.op,
        files: [fileEntry],
        totalBytes: op.size_bytes,
      });
    }
  }
  return Array.from(map.values());
}

function describePlan(plan: Record<string, unknown>): string {
  const tool = String(plan.tool ?? '');
  const args = (plan.args as Record<string, unknown> | undefined) ?? {};
  switch (tool) {
    case 'search_files':
      return `Search results for "${String(args.query ?? '')}"`;
    case 'propose_move':
      return 'Move plan ready for review';
    case 'find_and_move':
      return `Matched "${String(args.query ?? '')}" for folder transfer`;
    case 'propose_sort':
      return `Sort preview (${String(args.mode ?? 'docs')})`;
    case 'propose_rename':
      return `Rename preview to "${String(args.new_stem ?? '')}"`;
    case 'tag_files':
      return `Tag preview "${String(args.tag ?? '')}"`;
    case 'open_file':
      return 'Verified safe file open';
    case 'summarize_file':
      return 'Key points extracted verbatim';
    case 'flag_dups':
      return 'Duplicate scan complete';
    case 'propose_undo':
      return `Ready to undo (${String(args.target ?? 'last')})`;
    case 'ask_user': {
      const reason = String(args.reason ?? '');
      if (reason === 'low_confidence') return 'Could you clarify that command?';
      if (reason === 'ambiguous_file') return 'Which exact file did you mean?';
      if (reason === 'missing_destination') return 'Where should I move that file?';
      if (reason === 'missing_file') return 'Could not find that file';
      return 'Need a quick clarification';
    }
    case 'chat_reply': {
      const intent = String(args.intent ?? '');
      if (intent === 'greeting') return 'Hey there';
      if (intent === 'capabilities') return 'What Sbup can do offline';
      if (intent === 'thanks') return 'You are welcome';
      if (intent === 'goodbye') return 'See you later';
      return 'Sbup Assistant';
    }
    case 'cannot_answer':
      return 'Action blocked for safety';
    default:
      return tool || 'Command preview';
  }
}

function formatMtime(mtimeNs: number): string {
  if (!mtimeNs || mtimeNs <= 0) return '';
  const ms = Math.floor(mtimeNs / 1_000_000);
  if (!Number.isFinite(ms) || ms <= 0) return '';
  return new Date(ms).toLocaleDateString([], { year: 'numeric', month: 'short', day: 'numeric' });
}

function parsePersistedSession(raw: string | null): PersistedSession | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<PersistedSession>;
    if (!parsed || typeof parsed !== 'object') return null;
    const msgs = Array.isArray(parsed.messages)
      ? (parsed.messages as ChatMessage[]).filter(
          (m) => m && typeof m.id === 'string' && (m.role === 'user' || m.role === 'assistant')
        )
      : [];
    return {
      version: typeof parsed.version === 'number' ? parsed.version : 1,
      lastRoot: typeof parsed.lastRoot === 'string' && parsed.lastRoot.trim() ? parsed.lastRoot : null,
      messages: msgs.slice(-MAX_SAVED_MESSAGES),
      prefs: parsed.prefs,
    };
  } catch {
    return null;
  }
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('files');
  const [status, setStatus] = useState<WorkspaceStatusView>({
    root: null,
    indexed_files: 0,
    db_size_bytes: 0,
    has_brain: false,
    has_base_router: false,
    personal_folder_count: 0,
    turbo_helper_available: false,
    use_app_data_db: true,
    prefs: DEFAULT_PREFS,
  });
  const [prefsDraft, setPrefsDraft] = useState<UiPrefs>(DEFAULT_PREFS);
  const [busy, setBusy] = useState<string | null>(null);
  const [autoScanNote, setAutoScanNote] = useState<string | null>(null);
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});
  const [activeSummary, setActiveSummary] = useState<{ rel_path: string; sentences: string[] } | null>(null);
  const [sortMode, setSortMode] = useState<SortModeDto>('all');
  const [keepNames, setKeepNames] = useState(true);
  const [topLevelOnly, setTopLevelOnly] = useState(true);
  const [groupEvents, setGroupEvents] = useState(true);
  const [splitRaw, setSplitRaw] = useState(false);
  const [taughtFolders, setTaughtFolders] = useState<TaughtFolderView[]>([]);
  const [teachTarget, setTeachTarget] = useState<{
    relPath: string;
    name: string;
    fileCount?: number;
  } | null>(null);
  const [teachDescription, setTeachDescription] = useState('');
  const [teachBusy, setTeachBusy] = useState(false);
  const [teachFeedback, setTeachFeedback] = useState<string | null>(null);
  const [accuracyReport, setAccuracyReport] = useState<SortAccuracyReportView | null>(null);
  const [accuracyLoading, setAccuracyLoading] = useState(false);
  const [resetBusy, setResetBusy] = useState(false);
  const [confirmFullReset, setConfirmFullReset] = useState(false);
  const [resetNotice, setResetNotice] = useState<string | null>(null);
  const [journal, setJournal] = useState<JournalTxView[]>([]);
  const [scannedFiles, setScannedFiles] = useState<ScannedFileItemView[]>([]);
  const [scannedTotal, setScannedTotal] = useState(0);
  const [dirChildrenCache, setDirChildrenCache] = useState<
    Record<string, FolderChildrenCacheEntry>
  >({});
  const [includeExcludedTree, setIncludeExcludedTree] = useState(false);
  const [filesSubpath, setFilesSubpath] = useState('.');
  const [filesFilter, setFilesFilter] = useState('');
  const [filesLoading, setFilesLoading] = useState(false);
  const [expandedTreeDirs, setExpandedTreeDirs] = useState<Record<string, boolean>>({});
  const [hoveredRelPath, setHoveredRelPath] = useState<string | null>(null);
  const [ntfsActive, setNtfsActive] = useState(false);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [rustErrors, setRustErrors] = useState<RustErrorLogEntry[]>([]);
  const [previewFile, setPreviewFile] = useState<FilePreviewView | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [copiedPreview, setCopiedPreview] = useState(false);
  const [timelineOverflowBottom, setTimelineOverflowBottom] = useState(false);

  const inputRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const timelineRef = useRef<HTMLDivElement>(null);
  const previewDialogRef = useRef<HTMLDialogElement>(null);
  const teachDialogRef = useRef<HTMLDialogElement>(null);
  const msgRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const treeFileRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const sessionLoadedRef = useRef(false);
  const latestPayloadRef = useRef<string | null>(null);
  const dirChildrenCacheRef = useRef<Record<string, FolderChildrenCacheEntry>>({});
  dirChildrenCacheRef.current = dirChildrenCache;

  const pushMsg = (msg: ChatMessage) => {
    setMessages((prev) => [...prev, msg]);
  };

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, busy]);

  const refreshErrorLogs = async () => {
    try {
      const logs = await getRustErrorLogs();
      setRustErrors(logs);
    } catch {
      void 0;
    }
  };

  useEffect(() => {
    void refreshErrorLogs();
    return onRustErrorLogged(() => {
      void refreshErrorLogs();
    });
  }, []);

  const loadFolderChildren = async (parentRelPath: string, includeExcl = includeExcludedTree) => {
    const key = parentRelPath.trim() || '.';
    const ev = await dispatchCommand({
      ListFolderChildren: {
        parent_rel_path: key,
        include_excluded: includeExcl,
      },
    });
    if ('FolderChildrenReady' in ev) {
      const res = ev.FolderChildrenReady as {
        parent_rel_path: string;
        folders: FolderChildDirView[];
        files: ScannedFileItemView[];
        total_files_in_dir: number;
      };
      setDirChildrenCache((prev) => ({
        ...prev,
        [key]: {
          folders: res.folders,
          files: res.files,
          total_files_in_dir: res.total_files_in_dir,
        },
      }));
    }
  };

  const loadScannedFiles = async (
    subpath: string,
    filterText: string,
    offset = 0,
    append = false
  ) => {
    setFilesLoading(true);
    try {
      if (!filterText.trim() && offset === 0 && !append) {
        setDirChildrenCache({});
        await loadFolderChildren(subpath || '.', includeExcludedTree);
      }
      if (filterText.trim()) {
        const ev = await dispatchCommand({
          ListScannedFiles: {
            subpath,
            filter: filterText.trim(),
            offset,
            limit: FILES_PAGE_SIZE,
          },
        });
        if ('ScannedFilesList' in ev) {
          const res = ev.ScannedFilesList as {
            subpath: string;
            total_count: number;
            files: ScannedFileItemView[];
          };
          setScannedTotal(res.total_count);
          setScannedFiles((prev) => (append ? [...prev, ...res.files] : res.files));
        }
      } else {
        setScannedFiles([]);
        setScannedTotal(0);
      }
    } finally {
      setFilesLoading(false);
    }
  };

  const openAndScanRoot = async (
    targetRoot: string,
    turboEnabled: boolean,
    opts?: { silentChat?: boolean; label?: string }
  ) => {
    setBusy(opts?.label ?? 'Scanning folder structure...');
    try {
      const openEv = await dispatchCommand({
        OpenWorkspace: {
          root: targetRoot,
          use_app_data_db: true,
          use_turbo_ntfs: turboEnabled,
        },
      });
      if ('WorkspaceStatus' in openEv) {
        const st = openEv.WorkspaceStatus as WorkspaceStatusView;
        setStatus(st);
        setPrefsDraft(st.prefs);
      } else if ('Error' in openEv) {
        setAutoScanNote(`Scan error: ${String(openEv.Error)}`);
        return;
      }
      const fastEv = await dispatchCommand({
        FastScanRoot: { root: targetRoot, use_turbo_ntfs: turboEnabled },
      });
      if ('ScanProgress' in fastEv) {
        const sp = fastEv.ScanProgress as { files_seen: number; mode: string; elapsed_ms: number };
        await refreshStatus();
        await refreshJournal();
        await refreshTaughtFolders();
        setFilesSubpath('.');
        await loadScannedFiles('.', '', 0, false);
        const fastTime =
          sp.elapsed_ms >= 1000
            ? `${(sp.elapsed_ms / 1000).toFixed(1)} s`
            : `${sp.elapsed_ms.toFixed(0)} ms`;
        setAutoScanNote(`Mapped ${sp.files_seen.toLocaleString()} files in ${fastTime} · indexing text...`);
        setBusy(null);

        const deepEv = await dispatchCommand({
          ScanRoot: { root: targetRoot, use_turbo_ntfs: turboEnabled },
        });
        if ('ScanProgress' in deepEv) {
          const dp = deepEv.ScanProgress as { files_seen: number; mode: string; elapsed_ms: number };
          await refreshStatus();
          const deepTime =
            dp.elapsed_ms >= 1000
              ? `${(dp.elapsed_ms / 1000).toFixed(1)} s`
              : `${dp.elapsed_ms.toFixed(0)} ms`;
          setAutoScanNote(`Indexed ${dp.files_seen.toLocaleString()} files (${dp.mode}) in ${deepTime}`);
          if (!opts?.silentChat) {
            pushMsg({
              id: makeId(),
              role: 'assistant',
              time: nowClock(),
              tone: 'ok',
              title: `Workspace ready: ${basename(targetRoot) || targetRoot}`,
              subtitle: `Mapped ${sp.files_seen.toLocaleString()} files in ${fastTime} and indexed contents in ${deepTime} (${dp.mode}).`,
            });
          }
        }
      } else if ('Error' in fastEv) {
        setAutoScanNote(`Scan error: ${String(fastEv.Error)}`);
      }
    } finally {
      setBusy(null);
    }
  };

  useEffect(() => {
    let active = true;
    void (async () => {
      let saved: PersistedSession | null = null;
      try {
        const diskRaw = await loadUiSession();
        saved = parsePersistedSession(diskRaw);
      } catch {
        saved = null;
      }
      if (!saved) {
        try {
          saved = parsePersistedSession(window.localStorage.getItem(SESSION_STORAGE_KEY));
        } catch {
          saved = null;
        }
      }
      if (!active) return;

      let effectivePrefs = DEFAULT_PREFS;
      const hadSavedMessages = Boolean(saved && saved.messages.length > 0);
      if (saved) {
        if (saved.messages.length > 0) {
          setMessages(saved.messages);
        }
        if (saved.prefs) {
          effectivePrefs = { ...DEFAULT_PREFS, ...saved.prefs };
          setPrefsDraft(effectivePrefs);
          await dispatchCommand({ UpdatePrefs: effectivePrefs });
        }
      }
      sessionLoadedRef.current = true;

      let startupRoot: string | null = null;
      if (saved?.lastRoot) {
        try {
          if (await pathExists(saved.lastRoot)) {
            startupRoot = saved.lastRoot;
          }
        } catch {
          startupRoot = null;
        }
      }
      if (!startupRoot) {
        try {
          startupRoot = await getDefaultScanRoot();
        } catch {
          startupRoot = null;
        }
      }
      if (!active) return;

      if (effectivePrefs.turbo_ntfs_enabled) {
        try {
          const state = await startNtfsHelper();
          if (active) setNtfsActive(state === 'running' || state === 'started');
        } catch {
          if (active) setNtfsActive(false);
        }
      } else {
        try {
          const alive = await checkNtfsHelper();
          if (active) setNtfsActive(alive);
        } catch {
          if (active) setNtfsActive(false);
        }
      }

      if (startupRoot) {
        await openAndScanRoot(startupRoot, effectivePrefs.turbo_ntfs_enabled, {
          silentChat: hadSavedMessages,
          label: `Scanning ${basename(startupRoot) || startupRoot}...`,
        });
      } else {
        await refreshStatus();
        await refreshJournal();
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!sessionLoadedRef.current) return;
    const payload: PersistedSession = {
      version: 1,
      lastRoot: status.root,
      messages: messages.slice(-MAX_SAVED_MESSAGES),
      prefs: status.prefs,
    };
    const serialized = JSON.stringify(payload);
    latestPayloadRef.current = serialized;
    try {
      window.localStorage.setItem(SESSION_STORAGE_KEY, serialized);
    } catch {
      void 0;
    }
    const timer = window.setTimeout(() => {
      void saveUiSession(serialized).catch(() => undefined);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [messages, status.root, status.prefs]);

  useEffect(() => {
    const flushSession = () => {
      const payload = latestPayloadRef.current;
      if (!payload) return;
      try {
        window.localStorage.setItem(SESSION_STORAGE_KEY, payload);
      } catch {
        void 0;
      }
      void saveUiSession(payload).catch(() => undefined);
    };
    window.addEventListener('beforeunload', flushSession);
    window.addEventListener('pagehide', flushSession);
    return () => {
      window.removeEventListener('beforeunload', flushSession);
      window.removeEventListener('pagehide', flushSession);
    };
  }, []);

  useEffect(() => {
    if (!status.root) return;
    const timer = window.setTimeout(() => {
      void loadScannedFiles(filesSubpath, filesFilter, 0, false);
    }, 150);
    return () => window.clearTimeout(timer);
  }, [filesFilter, filesSubpath, status.root, includeExcludedTree]);

  useEffect(() => {
    if (!hoveredRelPath) return;
    const norm = normalizeRelPath(hoveredRelPath);
    const ancestors = ancestorFolderPaths(norm);
    const timer = window.setTimeout(() => {
      if (ancestors.length > 0) {
        setExpandedTreeDirs((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const dir of ancestors) {
            if (!next[dir]) {
              next[dir] = true;
              changed = true;
            }
          }
          return changed ? next : prev;
        });
        if (!filesFilter.trim() && status.root) {
          const missing = ancestors.filter((d) => !dirChildrenCacheRef.current[d]);
          if (missing.length > 0) {
            void Promise.all(missing.map((d) => loadFolderChildren(d, includeExcludedTree)));
          }
        }
      }
      window.requestAnimationFrame(() => {
        const node = treeFileRefs.current[norm];
        if (node) {
          node.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      });
    }, 90);
    return () => window.clearTimeout(timer);
  }, [hoveredRelPath]);

  useEffect(() => {
    const dialog = previewDialogRef.current;
    if (!dialog) return;
    const onClose = () => {
      dialog.returnValue = '';
      setPreviewFile(null);
      setPreviewError(null);
      setPreviewLoading(false);
      setCopiedPreview(false);
    };
    dialog.addEventListener('close', onClose);

    if (!('closedBy' in HTMLDialogElement.prototype)) {
      const isOutside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOutside = false;
      const onDown = (e: PointerEvent) => {
        pressedOutside = isOutside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && isOutside(e)) {
          dialog.close();
        }
      };
      dialog.addEventListener('pointerdown', onDown);
      dialog.addEventListener('pointerup', onUp);
      return () => {
        dialog.removeEventListener('close', onClose);
        dialog.removeEventListener('pointerdown', onDown);
        dialog.removeEventListener('pointerup', onUp);
      };
    }
    return () => {
      dialog.removeEventListener('close', onClose);
    };
  }, []);

  const openFilePreview = async (relPath: string) => {
    setPreviewError(null);
    setPreviewFile(null);
    setPreviewLoading(true);
    setCopiedPreview(false);
    const dialog = previewDialogRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
    }
    try {
      const ev = await dispatchCommand({
        PreviewFile: { rel_path: relPath, max_chars: 24000 },
      });
      if ('FilePreviewReady' in ev) {
        setPreviewFile(ev.FilePreviewReady as FilePreviewView);
      } else if ('Error' in ev) {
        setPreviewError(String(ev.Error));
      }
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewLoading(false);
    }
  };

  const closeFilePreview = () => {
    const dialog = previewDialogRef.current;
    if (dialog?.open) {
      dialog.close();
    }
  };

  const handleScanComputer = async () => {
    try {
      const pcRoot = await getDefaultScanRoot();
      await openAndScanRoot(pcRoot, status.prefs.turbo_ntfs_enabled, {
        silentChat: false,
        label: 'Scanning your computer...',
      });
    } catch (err) {
      setAutoScanNote(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const jumpToMessage = (id: string) => {
    const el = msgRefs.current[id];
    if (!el) return;
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setHighlightedId(id);
    window.setTimeout(() => {
      setHighlightedId((curr) => (curr === id ? null : curr));
    }, 1250);
  };

  const refreshStatus = async () => {
    const ev = await dispatchCommand('GetWorkspaceStatus');
    if ('WorkspaceStatus' in ev) {
      const st = ev.WorkspaceStatus as WorkspaceStatusView;
      setStatus(st);
      setPrefsDraft(st.prefs);
    }
  };

  const refreshJournal = async () => {
    const j = await dispatchCommand({ ListJournal: { limit: 100 } });
    if ('JournalHistory' in j) {
      setJournal((j.JournalHistory as { entries: JournalTxView[] }).entries);
    }
  };

  const refreshTaughtFolders = async () => {
    const ev = await dispatchCommand('ListTaughtFolders');
    if ('TaughtFoldersList' in ev) {
      setTaughtFolders((ev.TaughtFoldersList as { folders: TaughtFolderView[] }).folders);
    }
  };

  const runAccuracyCheck = async () => {
    if (!status.root) return;
    setAccuracyLoading(true);
    setInspectorOpen(true);
    setInspectorTab('workspace');
    try {
      const ev = await dispatchCommand({ CheckSortAccuracy: { subpath: '.' } });
      if ('SortAccuracyReady' in ev) {
        setAccuracyReport(ev.SortAccuracyReady as SortAccuracyReportView);
      }
    } finally {
      setAccuracyLoading(false);
    }
  };

  const runResetMemory = async (scope: ResetMemoryScope) => {
    setResetBusy(true);
    setResetNotice(null);
    try {
      const ev = await dispatchCommand({ ResetMemory: { scope } });
      if ('MemoryReset' in ev) {
        const mr = ev.MemoryReset as {
          scope: ResetMemoryScope;
          cleared_folders: number;
          cleared_files: number;
        };
        setTaughtFolders([]);
        setAccuracyReport(null);
        setConfirmFullReset(false);
        if (scope === 'all_memory') {
          setMessages([]);
          setActiveSummary(null);
          setDirChildrenCache({});
          setScannedFiles([]);
          setScannedTotal(0);
          setExpandedTreeDirs({});
          setAutoScanNote('Memory cleared · click Rescan or Switch to scan again');
          setPrefsDraft(DEFAULT_PREFS);
          try {
            window.localStorage.removeItem(SESSION_STORAGE_KEY);
          } catch {
            void 0;
          }
          await clearUiSession().catch(() => undefined);
          setResetNotice(
            `Cleared ${mr.cleared_folders} learned folder(s), ${mr.cleared_files.toLocaleString()} indexed file entries, and chat history. Your real files are untouched.`
          );
        } else {
          setResetNotice(
            `Cleared ${mr.cleared_folders} learned folder(s) and routing memory. Your file index and real files are untouched.`
          );
        }
        await refreshStatus();
      } else if ('Error' in ev) {
        setResetNotice(`Reset failed: ${String(ev.Error)}`);
      }
    } finally {
      setResetBusy(false);
    }
  };

  const openTeachFolderDialog = (relPath: string, name: string, fileCount?: number) => {
    const norm = normalizeRelPath(relPath);
    const existing = taughtFolders.find((t) => normalizeRelPath(t.rel_path) === norm);
    setTeachTarget({ relPath: norm, name, fileCount });
    setTeachDescription(existing?.description ?? '');
    setTeachFeedback(null);
    const dialog = teachDialogRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
    }
  };

  const closeTeachFolderDialog = () => {
    const dialog = teachDialogRef.current;
    if (dialog?.open) {
      dialog.close();
    }
    setTeachTarget(null);
    setTeachFeedback(null);
  };

  const submitTeachFolder = async () => {
    if (!teachTarget) return;
    setTeachBusy(true);
    setTeachFeedback(null);
    try {
      const ev = await dispatchCommand({
        TeachFolder: {
          folder_rel_path: teachTarget.relPath,
          description: teachDescription.trim(),
        },
      });
      if ('FolderTaught' in ev) {
        const res = ev.FolderTaught as {
          folder: TaughtFolderView;
          total_taught: number;
          elapsed_ms: number;
        };
        await refreshTaughtFolders();
        await refreshStatus();
        const extSummary =
          res.folder.extensions.length > 0
            ? ` · types: ${res.folder.extensions.slice(0, 5).map((e) => `.${e}`).join(', ')}`
            : '';
        setTeachFeedback(
          `Learned from ${res.folder.files_learned} file(s) inside${extSummary} (${res.elapsed_ms.toFixed(0)} ms).`
        );
      } else if ('Error' in ev) {
        setTeachFeedback(`Error: ${String(ev.Error)}`);
      }
    } finally {
      setTeachBusy(false);
    }
  };

  const submitForgetFolder = async (relPath: string) => {
    setTeachBusy(true);
    try {
      const ev = await dispatchCommand({ ForgetFolder: { folder_rel_path: relPath } });
      if ('TaughtFoldersList' in ev) {
        setTaughtFolders((ev.TaughtFoldersList as { folders: TaughtFolderView[] }).folders);
        await refreshStatus();
        setTeachDescription('');
        setTeachFeedback('Removed this folder from Sbup memory.');
      }
    } finally {
      setTeachBusy(false);
    }
  };

  const handleChooseFolder = async () => {
    const picked = await pickFolder();
    if (!picked) return;
    await openAndScanRoot(picked, status.prefs.turbo_ntfs_enabled, {
      silentChat: false,
      label: `Scanning ${basename(picked) || picked}...`,
    });
  };

  const runSortInChat = async (modeOverride?: SortModeDto) => {
    const activeMode = modeOverride ?? sortMode;
    pushMsg({
      id: makeId(),
      role: 'user',
      text: `Sort folder (${activeMode.replace('_', ' ')})`,
      time: nowClock(),
    });
    setBusy('Building visual sort plan...');
    try {
      const ev = await dispatchCommand({
        RunExtendedSort: {
          subpath: '.',
          mode: activeMode,
          keep_original_names: keepNames,
          top_level_only: topLevelOnly,
          group_events: groupEvents,
          event_gap_hours: 4,
          split_raw: splitRaw,
          by_camera: false,
        },
      });
      if ('ExtendedSortPreview' in ev) {
        const sp = ev.ExtendedSortPreview as ExtendedSortState;
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          title: `Sort plan: ${sp.auto_routed_count} file(s) ready`,
          subtitle: `${sp.review_count} need review · ${sp.protected_bundle_count} app/project bundles (${sp.protected_bundle_files} files) kept intact.`,
          sort: sp,
        });
      } else if ('Error' in ev) {
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone: 'err',
          title: 'Sort preview failed',
          subtitle: String(ev.Error),
        });
      }
    } finally {
      setBusy(null);
    }
  };

  const runDedupInChat = async () => {
    pushMsg({ id: makeId(), role: 'user', text: 'Check for duplicate files', time: nowClock() });
    setBusy('Checking duplicates with template guard...');
    try {
      const ev = await dispatchCommand({ ScanDuplicates: { subpath: '.' } });
      if ('DedupPreviewReady' in ev) {
        const dp = ev.DedupPreviewReady as DedupPreviewState;
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          title: `${dp.clusters.length} duplicate cluster(s) found`,
          subtitle: `${formatBytes(dp.reclaimable_bytes)} reclaimable · ${dp.template_siblings_blocked} similar invoice/template files safely kept separate.`,
          dedup: dp,
        });
      }
    } finally {
      setBusy(null);
    }
  };

  const runDriveMapInChat = async () => {
    pushMsg({ id: makeId(), role: 'user', text: 'Show biggest folders', time: nowClock() });
    setBusy('Mapping folder sizes...');
    try {
      const ev = await dispatchCommand({
        GetDriveMap: { subpath: '.', use_turbo_ntfs: status.prefs.turbo_ntfs_enabled },
      });
      if ('DriveMapReady' in ev) {
        const dm = ev.DriveMapReady as DriveMapState;
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          title: `${formatBytes(dm.total_bytes)} across ${dm.total_files.toLocaleString()} files`,
          subtitle: `Mapped via ${dm.scan_mode} in ${dm.elapsed_ms.toFixed(1)} ms (${dm.doc_files.toLocaleString()} documents).`,
          driveMap: dm,
        });
      }
    } finally {
      setBusy(null);
    }
  };

  const handleSend = async (rawText?: string) => {
    const text = (rawText ?? input).trim();
    if (!text) return;
    setInput('');

    const low = text.toLowerCase();
    if (low === 'sort my folder' || low === 'sort my photos by event') {
      await runSortInChat(low.includes('photo') ? 'photos' : 'all');
      return;
    }
    if (low === 'check for duplicate files' || low === 'check for duplicates') {
      await runDedupInChat();
      return;
    }
    if (low === 'show me my biggest folders' || low === 'show biggest folders' || low === 'drive map') {
      await runDriveMapInChat();
      return;
    }

    pushMsg({ id: makeId(), role: 'user', text, time: nowClock() });

    if (low.startsWith('search ') || low.startsWith('find inside ')) {
      const q = text.replace(/^(search|find inside)\s+/i, '');
      setBusy('Searching inside documents...');
      try {
        const ev = await dispatchCommand({
          Search: { query: q, date_from: null, date_to: null, ext: null, top_k: 20 },
        });
        if ('SearchResults' in ev) {
          const sr = ev.SearchResults as { query: string; hits: SearchHitView[]; elapsed_ms: number };
          pushMsg({
            id: makeId(),
            role: 'assistant',
            time: nowClock(),
            title: `Found ${sr.hits.length} file(s) matching "${sr.query}"`,
            subtitle: `Hybrid search completed in ${sr.elapsed_ms.toFixed(2)} ms.`,
            search: sr,
          });
        }
      } finally {
        setBusy(null);
      }
      return;
    }

    setBusy('Planning offline...');
    try {
      const ev = await dispatchCommand({ ExecuteCommandPreview: { text } });
      if ('CommandPreviewReady' in ev) {
        const cp = ev.CommandPreviewReady as CommandPreviewState;
        const tool = String(cp.plan.tool ?? '');
        const tone =
          tool === 'cannot_answer'
            ? 'err'
            : tool === 'ask_user'
              ? 'warn'
              : tool === 'chat_reply'
                ? 'ok'
                : 'default';
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone,
          title: describePlan(cp.plan),
          subtitle: cp.note ?? undefined,
          command: cp,
          search:
            cp.search_hits.length > 0
              ? { query: text, hits: cp.search_hits, elapsed_ms: cp.parse_ms }
              : undefined,
          summary:
            cp.summary_sentences.length > 0 && cp.resolved_path
              ? { rel_path: cp.resolved_path, sentences: cp.summary_sentences }
              : undefined,
        });
      } else if ('Error' in ev) {
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone: 'err',
          title: 'Command error',
          subtitle: String(ev.Error),
        });
      }
    } finally {
      setBusy(null);
    }
  };

  const applyManifestInMessage = async (msgId: string, manifest: DryRunManifestV2) => {
    setBusy('Applying approved moves...');
    try {
      const ev = await dispatchCommand({
        ApplyManifest: {
          manifest_id: manifest.manifest_id,
          expected_sha256: manifest.manifest_sha256,
        },
      });
      if ('ManifestApplied' in ev) {
        const ma = ev.ManifestApplied as { tx_id: string; op_count: number; elapsed_ms: number };
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId && m.role === 'assistant' ? { ...m, appliedTxId: ma.tx_id } : m
          )
        );
        await refreshJournal();
        await refreshStatus();
        await loadScannedFiles(filesSubpath, filesFilter, 0, false);
      } else if ('Error' in ev) {
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone: 'err',
          title: 'Apply aborted safely',
          subtitle: String(ev.Error),
        });
      }
    } finally {
      setBusy(null);
    }
  };

  const undoTxInMessage = async (txId: string, msgId?: string) => {
    setBusy('Restoring original files...');
    try {
      const ev = await dispatchCommand({ UndoTransaction: { tx_id: txId } });
      if ('TransactionUndone' in ev) {
        const tu = ev.TransactionUndone as { tx_id: string; restored_count: number; elapsed_ms: number };
        if (msgId) {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === msgId && m.role === 'assistant' ? { ...m, undoneTxId: tu.tx_id } : m
            )
          );
        }
        await refreshJournal();
        await refreshStatus();
        await loadScannedFiles(filesSubpath, filesFilter, 0, false);
      }
    } finally {
      setBusy(null);
    }
  };

  const summarizeInChat = async (relPath: string) => {
    setBusy('Extracting key points...');
    try {
      const ev = await dispatchCommand({ SummarizeFile: { rel_path: relPath } });
      if ('FileSummary' in ev) {
        const fs = ev.FileSummary as { rel_path: string; sentences: string[] };
        setActiveSummary(fs);
        setInspectorOpen(true);
        setInspectorTab('workspace');
      }
    } finally {
      setBusy(null);
    }
  };

  const renderVisualFolderTransfers = (
    msgId: string,
    manifest: DryRunManifestV2,
    appliedTxId?: string,
    undoneTxId?: string
  ) => {
    const groups = groupManifestByDestination(manifest);
    const totalFiles = manifest.operations.length;
    const totalBytes = groups.reduce((acc, g) => acc + g.totalBytes, 0);
    const defaultExpanded = groups.length === 1 && totalFiles <= 6;
    const allExpanded = groups.every((_, idx) => expandedGroups[`${msgId}_${idx}`] ?? defaultExpanded);

    return (
      <div className="mt-3 space-y-2.5">
        {groups.length > 1 && (
          <div className="flex items-center justify-between rounded-xl bg-white/[0.03] px-3 py-2 text-xs">
            <span className="tabular-nums text-slate-300">
              <strong className="text-white">{totalFiles} files</strong> across{' '}
              <strong className="text-white">{groups.length} folders</strong> · {formatBytes(totalBytes)}
            </span>
            <button
              type="button"
              onClick={() => {
                const nextVal = !allExpanded;
                setExpandedGroups((prev) => {
                  const copy = { ...prev };
                  groups.forEach((_, idx) => {
                    copy[`${msgId}_${idx}`] = nextVal;
                  });
                  return copy;
                });
              }}
              className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-slate-300 hover:bg-white/[0.12] hover:text-white"
            >
              {allExpanded ? 'Collapse all' : 'Expand all'}
            </button>
          </div>
        )}

        {groups.map((grp, idx) => {
          const expandKey = `${msgId}_${idx}`;
          const isExpanded = expandedGroups[expandKey] ?? defaultExpanded;
          const isQuarantine = grp.opKind === 'QUARANTINE';

          return (
            <div key={expandKey} className="overflow-hidden rounded-2xl bg-[#0c0f17] p-3.5">
              <div className="grid grid-cols-1 items-center gap-3 sm:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]">
                <button
                  type="button"
                  onClick={() =>
                    setExpandedGroups((prev) => ({ ...prev, [expandKey]: !isExpanded }))
                  }
                  className="tactile flex min-w-0 items-center gap-3 rounded-xl bg-[#151a27] p-3 text-left hover:bg-[#1a2030]"
                >
                  <div className="relative flex h-11 w-11 shrink-0 items-center justify-center">
                    <div className="absolute -right-0.5 -top-0.5 h-8 w-8 rounded-lg bg-white/[0.06]" />
                    <div className="absolute -bottom-0.5 -left-0.5 h-8 w-8 rounded-lg bg-white/[0.09]" />
                    <div className="relative flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/20 text-sky-300">
                      <FileText className="h-4 w-4" strokeWidth={1.75} />
                    </div>
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                      <span>
                        {grp.files.length} file{grp.files.length === 1 ? '' : 's'}
                      </span>
                      <span className="tabular-nums text-[11px] font-normal text-slate-400">
                        · {formatBytes(grp.totalBytes)}
                      </span>
                    </div>
                    <div className="mt-0.5 truncate text-[11px] text-slate-400">
                      {grp.files
                        .slice(0, 3)
                        .map((f) => f.name)
                        .join(', ')}
                      {grp.files.length > 3 ? ` +${grp.files.length - 3} more` : ''}
                    </div>
                  </div>
                  {isExpanded ? (
                    <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" strokeWidth={1.75} />
                  ) : (
                    <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" strokeWidth={1.75} />
                  )}
                </button>

                <div className="flex shrink-0 flex-col items-center justify-center gap-1 px-1">
                  <span
                    className={`rounded-md px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                      isQuarantine
                        ? 'bg-amber-500/15 text-amber-300'
                        : 'bg-sky-500/15 text-sky-300'
                    }`}
                  >
                    {grp.opKind}
                  </span>
                  <div className="flex items-center text-slate-400">
                    <div className="h-0.5 w-6 rounded-full bg-gradient-to-r from-sky-500/40 to-emerald-400/80" />
                    <ArrowRight className="-ml-1 h-4 w-4 text-emerald-400" strokeWidth={2} />
                  </div>
                </div>

                <div
                  className={`flex min-w-0 items-center gap-3 rounded-xl p-3 ${
                    isQuarantine ? 'bg-amber-500/[0.09]' : 'bg-emerald-500/[0.08]'
                  }`}
                >
                  <div
                    className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${
                      isQuarantine
                        ? 'bg-amber-500/20 text-amber-300'
                        : 'bg-emerald-500/20 text-emerald-300'
                    }`}
                  >
                    <Folder className="h-5 w-5" strokeWidth={1.75} />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-semibold text-white">
                      {grp.folderName}
                    </div>
                    <div
                      className="mt-0.5 truncate font-mono text-[11px] text-slate-300/80"
                      title={status.root ? `${status.root}\\${grp.folderPath}` : grp.parentPath}
                    >
                      {grp.parentPath}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">
                      {status.root ? `in ${basename(status.root)}` : 'destination folder'}
                    </div>
                  </div>
                </div>
              </div>

              {isExpanded && (
                <div className="mt-2.5 rounded-xl bg-black/25 p-2.5">
                  <div className="pb-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    Files going into {grp.folderName} ({grp.files.length})
                  </div>
                  <div className="scroller max-h-56 space-y-1 overflow-y-auto pr-1">
                    {grp.files.map((f, fIdx) => (
                      <div
                        key={`${f.relPath}_${fIdx}`}
                        onMouseEnter={() => setHoveredRelPath(f.relPath)}
                        onMouseLeave={() =>
                          setHoveredRelPath((cur) => (cur === f.relPath ? null : cur))
                        }
                        className={`flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs transition-colors ${
                          hoveredRelPath === f.relPath
                            ? 'bg-sky-500/18 ring-1 ring-sky-400/50'
                            : 'bg-white/[0.03] hover:bg-white/[0.06]'
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => void openFilePreview(f.relPath)}
                          className="flex min-w-0 flex-1 items-center gap-2 text-left"
                          title={`Preview ${f.relPath}`}
                        >
                          <FileText className="h-3.5 w-3.5 shrink-0 text-sky-400/80" strokeWidth={1.75} />
                          <span className="truncate font-mono text-slate-200 hover:text-sky-300">{f.name}</span>
                          <span className="hidden truncate text-[11px] text-slate-500 sm:inline">
                            from {f.fromPath}/
                          </span>
                        </button>
                        <div className="flex shrink-0 items-center gap-2">
                          <span className="tabular-nums text-[11px] text-slate-400">
                            {formatBytes(f.sizeBytes)}
                          </span>
                          <button
                            type="button"
                            onClick={() => void openFilePreview(f.relPath)}
                            className="tactile rounded-md bg-white/[0.06] p-1 text-slate-300 hover:bg-sky-500/20 hover:text-sky-200"
                            title="Preview contents"
                            aria-label={`Preview ${f.name}`}
                          >
                            <Eye className="h-3 w-3" strokeWidth={1.75} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          );
        })}

        {undoneTxId ? (
          <div className="flex items-center gap-2 rounded-xl bg-emerald-500/12 px-3.5 py-2.5 text-xs text-emerald-300">
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Undone ({undoneTxId}). All files are back in their original folders.</span>
          </div>
        ) : appliedTxId ? (
          <div className="flex items-center justify-between gap-3 rounded-xl bg-emerald-500/12 px-3.5 py-2.5 text-xs text-emerald-300">
            <span className="flex items-center gap-1.5">
              <Check className="h-3.5 w-3.5" strokeWidth={2} />
              Moved {manifest.operations.length} file(s) · Undo ID {appliedTxId}
            </span>
            <button
              onClick={() => void undoTxInMessage(appliedTxId, msgId)}
              className="tactile flex items-center gap-1 rounded-lg bg-white/12 px-2.5 py-1 font-medium text-white hover:bg-white/20"
            >
              <RotateCcw className="h-3 w-3" strokeWidth={1.75} />
              1-Click Undo
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-white/[0.03] px-3.5 py-2.5">
            <div className="flex items-center gap-2 text-[11px] text-slate-400">
              <Lock className="h-3.5 w-3.5 text-amber-300" strokeWidth={1.75} />
              <span className="font-mono text-amber-200/80">
                sha256:{manifest.manifest_sha256.slice(0, 12)}
              </span>
              <span>· Zero files moved until approved</span>
            </div>
            <button
              onClick={() => void applyManifestInMessage(msgId, manifest)}
              className="tactile flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400"
            >
              <Check className="h-3.5 w-3.5" strokeWidth={2.25} />
              Approve &amp; Move
            </button>
          </div>
        )}
      </div>
    );
  };

  const userMessages = messages.filter((m): m is Extract<ChatMessage, { role: 'user' }> => m.role === 'user');
  const timelineMessages = [...userMessages].reverse();

  useEffect(() => {
    const el = timelineRef.current;
    if (!el) return;
    el.scrollTo({ top: 0, behavior: 'smooth' });
  }, [userMessages.length]);

  useEffect(() => {
    const el = timelineRef.current;
    if (!el) return;
    const syncFade = () => {
      const hasMoreEnd = el.scrollTop + el.clientHeight < el.scrollHeight - 4;
      setTimelineOverflowBottom(hasMoreEnd);
      if (typeof CSS === 'undefined' || !CSS.supports('animation-timeline', 'scroll()')) {
        el.classList.toggle('more-end', hasMoreEnd);
      }
    };
    syncFade();
    el.addEventListener('scroll', syncFade, { passive: true });
    const ro = new ResizeObserver(syncFade);
    ro.observe(el);
    return () => {
      el.removeEventListener('scroll', syncFade);
      ro.disconnect();
    };
  }, [timelineMessages.length, sidebarOpen]);

  const renderLazyFileLeaf = (
    f: ScannedFileItemView,
    depth: number,
    normHover: string | null
  ) => {
    const normPath = normalizeRelPath(f.rel_path);
    const isHovered = normHover === normPath;
    const isImg = ['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp'].includes(f.ext.toLowerCase());
    const isCode = ['ts', 'tsx', 'js', 'py', 'rs', 'json', 'md', 'html', 'css'].includes(
      f.ext.toLowerCase()
    );

    return (
      <button
        key={`file:${normPath}`}
        ref={(el) => {
          treeFileRefs.current[normPath] = el;
        }}
        type="button"
        onClick={() => void openFilePreview(normPath)}
        style={{ paddingLeft: `${depth * 12 + 22}px` }}
        className={`tactile group flex w-full items-center gap-1.5 rounded-lg py-1.5 pr-2 text-left text-[11px] transition-colors ${
          isHovered
            ? 'bg-sky-500/25 font-medium text-white ring-1 ring-sky-400/75'
            : 'text-slate-300 hover:bg-white/[0.05] hover:text-white'
        }`}
        title={`Click to preview ${normPath}`}
      >
        {isImg ? (
          <ImageIcon
            className={`h-3.5 w-3.5 shrink-0 ${isHovered ? 'text-sky-200' : 'text-slate-400'}`}
            strokeWidth={1.75}
          />
        ) : isCode ? (
          <FileCode
            className={`h-3.5 w-3.5 shrink-0 ${isHovered ? 'text-sky-200' : 'text-slate-400'}`}
            strokeWidth={1.75}
          />
        ) : (
          <FileText
            className={`h-3.5 w-3.5 shrink-0 ${isHovered ? 'text-sky-200' : 'text-sky-400/75'}`}
            strokeWidth={1.75}
          />
        )}
        <span className="min-w-0 flex-1 truncate font-mono">{basename(normPath)}</span>
        {f.ocr_applied && (
          <span className="shrink-0 rounded bg-amber-500/20 px-1 py-0.5 text-[9px] text-amber-200">
            OCR
          </span>
        )}
        <Eye
          className={`h-3 w-3 shrink-0 ${
            isHovered ? 'text-sky-200' : 'text-slate-600 opacity-0 group-hover:opacity-100'
          }`}
          strokeWidth={1.75}
        />
      </button>
    );
  };

  return (
    <div className="app-canvas flex h-screen w-screen overflow-hidden text-[#eceef2]">
      {sidebarOpen && (
        <aside className="sidebar-surface flex w-60 shrink-0 flex-col">
          <div className="flex items-center justify-between px-3.5 py-3.5">
            <div className="flex items-center gap-2">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400">
                <Layers className="h-4 w-4" strokeWidth={1.75} />
              </div>
              <span className="text-sm font-semibold tracking-tight text-white">Sbup</span>
            </div>
            <button
              onClick={() => {
                setMessages([]);
                setActiveSummary(null);
              }}
              className="tactile flex items-center gap-1 rounded-lg bg-white/[0.06] px-2 py-1 text-xs font-medium text-slate-200 hover:bg-white/[0.12]"
              title="Start a fresh session"
            >
              <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
              New
            </button>
          </div>

          <div className="px-3 pb-3">
            <div className="rounded-xl bg-[#0e121b] p-2.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Workspace</span>
                <span className="tabular-nums text-slate-400">
                  {status.indexed_files.toLocaleString()} files
                </span>
              </div>
              <div
                className="mt-1 truncate text-xs font-medium text-white"
                title={status.root ?? 'Scanning computer...'}
              >
                {status.root ? basename(status.root) || status.root : 'Scanning computer...'}
              </div>
              <div className="truncate font-mono text-[10px] text-slate-500">
                {autoScanNote ?? status.root ?? 'AppData non-intrusive index'}
              </div>
              <div className="mt-2 flex gap-1.5">
                <button
                  onClick={handleChooseFolder}
                  disabled={!!busy}
                  className="tactile flex flex-1 items-center justify-center gap-1 rounded-lg bg-white/[0.06] px-2 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-white/[0.12] disabled:opacity-40"
                >
                  <FolderOpen className="h-3.5 w-3.5" strokeWidth={1.75} />
                  Switch
                </button>
                <button
                  disabled={!!busy}
                  onClick={() => void handleScanComputer()}
                  className="tactile flex items-center justify-center gap-1 rounded-lg bg-sky-500/15 px-2 py-1.5 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
                  title="Scan your user computer folder"
                >
                  <Monitor className="h-3.5 w-3.5" strokeWidth={1.75} />
                  PC
                </button>
                <button
                  disabled={!status.root || !!busy}
                  onClick={() =>
                    status.root &&
                    void openAndScanRoot(status.root, status.prefs.turbo_ntfs_enabled, {
                      silentChat: true,
                      label: 'Rescanning files...',
                    })
                  }
                  className="tactile flex items-center justify-center rounded-lg bg-white/[0.06] px-2 py-1.5 text-slate-300 hover:bg-white/[0.12] disabled:opacity-40"
                  title="Rescan current workspace"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} strokeWidth={1.75} />
                </button>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between px-3.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            <span>Session Timeline</span>
            {timelineMessages.length > 0 && (
              <span className="tabular-nums text-[10px] font-normal text-slate-600">
                {timelineMessages.length} saved
              </span>
            )}
          </div>
          <div className="relative flex min-h-0 flex-1 flex-col">
            <div ref={timelineRef} className="timeline-scroller flex-1 space-y-0.5 overflow-y-auto px-2.5 pb-8 pt-1">
              {timelineMessages.length === 0 ? (
                <div className="px-2 py-3 text-xs text-slate-500">
                  Commands appear here newest first and stay saved when you close Sbup.
                </div>
              ) : (
                timelineMessages.map((um) => (
                  <button
                    key={um.id}
                    onClick={() => jumpToMessage(um.id)}
                    className="tactile flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-slate-300 hover:bg-white/[0.06] hover:text-white"
                    title="Jump to this message in the conversation"
                  >
                    <span className="truncate">{um.text}</span>
                    <span className="shrink-0 tabular-nums text-[10px] text-slate-500">{um.time}</span>
                  </button>
                ))
              )}
            </div>
            {timelineOverflowBottom && (
              <div className="timeline-fade-bottom pointer-events-none absolute inset-x-0 bottom-0 z-10 h-14" />
            )}
          </div>

          <div className="space-y-1 p-2.5">
            <div className="px-1 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Tools
            </div>
            {[
              {
                label: 'Browse & Preview Files',
                icon: FolderSearch,
                action: () => {
                  setInspectorOpen(true);
                  setInspectorTab('files');
                  if (status.root) void loadScannedFiles(filesSubpath, filesFilter, 0, false);
                },
              },
              { label: 'Organize & Sort', icon: FolderKanban, action: () => void runSortInChat() },
              { label: 'Find Duplicates', icon: Copy, action: () => void runDedupInChat() },
              { label: 'Drive Size Map', icon: HardDrive, action: () => void runDriveMapInChat() },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.label}
                  onClick={item.action}
                  className="tactile flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs text-slate-300 hover:bg-white/[0.06] hover:text-white"
                >
                  <Icon className="h-3.5 w-3.5 text-slate-400" strokeWidth={1.75} />
                  {item.label}
                </button>
              );
            })}
          </div>
        </aside>
      )}

      <div className="relative flex min-w-0 flex-1 flex-col">
        <header className="glass-bar sticky top-0 z-10 flex h-12 shrink-0 items-center justify-between px-4">
          <div className="flex items-center gap-2.5">
            <button
              onClick={() => setSidebarOpen((v) => !v)}
              className="tactile rounded-lg p-1.5 text-slate-400 hover:bg-white/[0.06] hover:text-white"
              aria-label="Toggle sidebar"
            >
              <PanelLeft className="h-4 w-4" strokeWidth={1.75} />
            </button>
            <span className="text-xs font-medium text-slate-200">Sbup Agent</span>
            <span className="hidden rounded-md bg-white/[0.05] px-2 py-0.5 text-[11px] text-slate-400 sm:inline">
              Offline · English / Bisaya / Tagalog
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-1 text-[11px] text-emerald-400 sm:flex">
              <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} />
              Zero Delete
            </span>
            <button
              type="button"
              onClick={() => {
                setConsoleOpen((v) => !v);
                void refreshErrorLogs();
              }}
              className={`tactile flex items-center gap-1.5 rounded-lg px-2 py-1 text-[11px] font-medium ${
                rustErrors.length > 0
                  ? 'bg-rose-500/18 text-rose-300 hover:bg-rose-500/28'
                  : consoleOpen
                    ? 'bg-white/[0.1] text-white'
                    : 'bg-white/[0.04] text-slate-400 hover:bg-white/[0.08] hover:text-white'
              }`}
              title="Temporary Rust error console log"
            >
              <Terminal className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>Console</span>
              {rustErrors.length > 0 && (
                <span className="rounded bg-rose-500 px-1 py-0.5 text-[10px] font-semibold leading-none text-slate-950 tabular-nums">
                  {rustErrors.length}
                </span>
              )}
            </button>
            <button
              onClick={() => setInspectorOpen((v) => !v)}
              className={`tactile rounded-lg p-1.5 ${
                inspectorOpen ? 'bg-white/[0.08] text-white' : 'text-slate-400 hover:bg-white/[0.06] hover:text-white'
              }`}
              aria-label="Toggle workspace panel"
            >
              <PanelRight className="h-4 w-4" strokeWidth={1.75} />
            </button>
          </div>
        </header>

        <div className="flex min-h-0 flex-1 overflow-hidden">
          <div className="relative flex min-w-0 flex-1 flex-col">
            <main className="scroller flex-1 overflow-y-auto px-5 pb-36 pt-6">
              <div className="mx-auto max-w-2xl">
                {messages.length === 0 ? (
                  <div className="flex min-h-[58vh] flex-col items-center justify-center text-center">
                    <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-sky-500/15 text-sky-400">
                      <Layers className="h-6 w-6" strokeWidth={1.75} />
                    </div>
                    <h1 className="mt-4 text-2xl font-semibold tracking-tight text-white">
                      What should Sbup organize?
                    </h1>
                    <p className="mt-2 max-w-md text-sm text-slate-400">
                      Give a command in English, Bisaya, or Tagalog. You will see every file stack and destination folder before anything moves.
                    </p>

                    <div className="mt-7 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
                      {[
                        {
                          icon: FileSearch,
                          title: 'Find & move invoices',
                          prompt: 'find invoices and move to Finance',
                          desc: 'Visual file stack -> Finance folder preview',
                        },
                        {
                          icon: FolderKanban,
                          title: 'Sort my folder',
                          prompt: 'sort my folder',
                          desc: 'Docs, EXIF photo events & non-docs with bundle guard',
                        },
                        {
                          icon: Copy,
                          title: 'Check for duplicates',
                          prompt: 'check for duplicate files',
                          desc: 'Quarantine copies while keeping separate invoices safe',
                        },
                        {
                          icon: HardDrive,
                          title: 'Show biggest folders',
                          prompt: 'show biggest folders',
                          desc: 'WizTree-style folder size breakdown',
                        },
                      ].map((card) => {
                        const Icon = card.icon;
                        return (
                          <button
                            key={card.title}
                            onClick={() => void handleSend(card.prompt)}
                            className="tactile group flex items-start gap-3 rounded-2xl bg-[#131722] p-3.5 text-left hover:bg-[#191f2e]"
                          >
                            <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-white/[0.06] text-slate-300 group-hover:bg-sky-500/15 group-hover:text-sky-300">
                              <Icon className="h-4 w-4" strokeWidth={1.75} />
                            </div>
                            <div className="min-w-0">
                              <div className="text-sm font-medium text-white">{card.title}</div>
                              <div className="mt-0.5 text-xs text-slate-400">{card.desc}</div>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-5">
                    {messages.map((msg) =>
                      msg.role === 'user' ? (
                        <div
                          key={msg.id}
                          ref={(el) => {
                            msgRefs.current[msg.id] = el;
                          }}
                          className="msg-enter flex justify-end"
                        >
                          <div
                            className={`max-w-[82%] rounded-2xl rounded-br-md bg-sky-500 px-4 py-2.5 text-sm font-medium text-slate-950 ${
                              highlightedId === msg.id ? 'msg-highlight' : ''
                            }`}
                          >
                            {msg.text}
                          </div>
                        </div>
                      ) : (
                        <div
                          key={msg.id}
                          ref={(el) => {
                            msgRefs.current[msg.id] = el;
                          }}
                          className="msg-enter flex items-start gap-3"
                        >
                          <div
                            className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-xl ${
                              msg.tone === 'err'
                                ? 'bg-rose-500/15 text-rose-400'
                                : msg.tone === 'warn'
                                  ? 'bg-amber-500/15 text-amber-400'
                                  : msg.tone === 'ok'
                                    ? 'bg-emerald-500/15 text-emerald-400'
                                    : 'bg-sky-500/15 text-sky-400'
                            }`}
                          >
                            {msg.tone === 'err' ? (
                              <ShieldAlert className="h-3.5 w-3.5" strokeWidth={1.75} />
                            ) : (
                              <Layers className="h-3.5 w-3.5" strokeWidth={1.75} />
                            )}
                          </div>

                          <div
                            className={`min-w-0 flex-1 rounded-2xl bg-[#131722] p-4 ${
                              highlightedId === msg.id ? 'msg-highlight' : ''
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <div className="text-sm font-semibold text-white">{msg.title}</div>
                              <div className="flex items-center gap-2 text-[11px] tabular-nums text-slate-500">
                                {msg.command && (
                                  <span className="rounded bg-white/[0.05] px-1.5 py-0.5 text-slate-300">
                                    {(msg.command.confidence * 100).toFixed(0)}% ·{' '}
                                    {msg.command.parse_ms.toFixed(1)} ms
                                  </span>
                                )}
                                <span>{msg.time}</span>
                              </div>
                            </div>

                            {msg.subtitle && (
                              <p
                                className={`mt-1 text-xs leading-relaxed ${
                                  msg.tone === 'err' ? 'text-rose-300' : 'text-slate-400'
                                }`}
                              >
                                {msg.subtitle}
                              </p>
                            )}

                            {msg.command?.manifest &&
                              renderVisualFolderTransfers(
                                msg.id,
                                msg.command.manifest,
                                msg.appliedTxId,
                                msg.undoneTxId
                              )}

                            {msg.command?.undo_tx_id && !msg.undoneTxId && (
                              <button
                                onClick={() => void undoTxInMessage(msg.command!.undo_tx_id!, msg.id)}
                                className="tactile mt-3 flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500"
                              >
                                <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
                                Undo Transaction {msg.command.undo_tx_id}
                              </button>
                            )}

                            {msg.command && msg.command.disambiguation_files.length > 0 && (
                              <div className="mt-3 space-y-1.5">
                                <div className="text-[11px] font-medium text-amber-300">Pick exact file:</div>
                                <div className="flex flex-wrap gap-1.5">
                                  {msg.command.disambiguation_files.map((f) => (
                                    <button
                                      key={f}
                                      onMouseEnter={() => setHoveredRelPath(f)}
                                      onMouseLeave={() =>
                                        setHoveredRelPath((cur) => (cur === f ? null : cur))
                                      }
                                      onClick={() => {
                                        setInput(`move ${f} to `);
                                        inputRef.current?.focus();
                                      }}
                                      className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-xs text-slate-200 hover:bg-sky-500/20"
                                    >
                                      {f}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            )}

                            {msg.command && msg.command.disambiguation_folders.length > 0 && (
                              <div className="mt-3 space-y-1.5">
                                <div className="text-[11px] font-medium text-amber-300">Pick destination folder:</div>
                                <div className="flex flex-wrap gap-1.5">
                                  {msg.command.disambiguation_folders.map((d) => (
                                    <button
                                      key={d}
                                      onClick={() => {
                                        setInput(`move  to ${d}`);
                                        inputRef.current?.focus();
                                      }}
                                      className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-xs text-slate-200 hover:bg-sky-500/20"
                                    >
                                      {d}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            )}

                            {msg.command &&
                              String(msg.command.plan.tool ?? '') === 'ask_user' &&
                              msg.command.disambiguation_files.length === 0 &&
                              msg.command.disambiguation_folders.length === 0 && (
                                <div className="mt-3 flex flex-wrap gap-1.5">
                                  {[
                                    { label: 'Search files...', draft: 'find ' },
                                    { label: 'Move a file...', draft: 'move ' },
                                    { label: 'Sort my folder', send: 'sort my folder' },
                                    { label: 'Check duplicates', send: 'check for duplicate files' },
                                  ].map((opt) => (
                                    <button
                                      key={opt.label}
                                      type="button"
                                      onClick={() => {
                                        if (opt.send) {
                                          void handleSend(opt.send);
                                        } else if (opt.draft) {
                                          setInput(opt.draft);
                                          inputRef.current?.focus();
                                        }
                                      }}
                                      className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-xs text-slate-200 hover:bg-sky-500/20"
                                    >
                                      {opt.label}
                                    </button>
                                  ))}
                                </div>
                              )}

                            {msg.search && (
                              <div className="mt-3 space-y-1.5">
                                {msg.search.hits.map((hit) => (
                                  <div
                                    key={hit.rel_path}
                                    onMouseEnter={() => setHoveredRelPath(hit.rel_path)}
                                    onMouseLeave={() =>
                                      setHoveredRelPath((cur) =>
                                        cur === hit.rel_path ? null : cur
                                      )
                                    }
                                    className={`flex items-start justify-between gap-3 rounded-xl p-3 transition-colors ${
                                      hoveredRelPath === hit.rel_path
                                        ? 'bg-sky-500/14 ring-1 ring-sky-400/50'
                                        : 'bg-[#080b11]'
                                    }`}
                                  >
                                    <button
                                      type="button"
                                      onClick={() => void openFilePreview(hit.rel_path)}
                                      className="min-w-0 flex-1 text-left"
                                      title={`Preview contents of ${hit.rel_path}`}
                                    >
                                      <div className="truncate font-mono text-xs font-medium text-white hover:text-sky-300">
                                        {hit.rel_path}
                                      </div>
                                      <p className="mt-0.5 line-clamp-2 text-xs text-slate-400">{hit.snippet}</p>
                                    </button>
                                    <div className="flex shrink-0 items-center gap-1">
                                      <button
                                        onClick={() => void openFilePreview(hit.rel_path)}
                                        className="tactile flex items-center gap-1 rounded-lg bg-sky-500/15 px-2 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25"
                                        title="Preview file contents"
                                      >
                                        <Eye className="h-3 w-3" strokeWidth={1.75} />
                                        Preview
                                      </button>
                                      <button
                                        onClick={() => void summarizeInChat(hit.rel_path)}
                                        className="tactile rounded-lg bg-white/[0.06] px-2 py-1 text-[11px] text-slate-200 hover:bg-white/[0.12]"
                                      >
                                        Key Points
                                      </button>
                                      <button
                                        onClick={() => void dispatchCommand({ OpenFile: { rel_path: hit.rel_path } })}
                                        className="tactile rounded-lg bg-white/[0.06] p-1.5 text-slate-300 hover:bg-white/[0.12]"
                                        title="Open"
                                      >
                                        <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.75} />
                                      </button>
                                    </div>
                                  </div>
                                ))}
                              </div>
                            )}

                            {msg.sort && (
                              <div className="mt-3 space-y-3">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  {(
                                    [
                                      ['docs_only', 'Documents'],
                                      ['photos', 'Photos & Events'],
                                      ['non_docs', 'Non-Docs'],
                                      ['all', 'Everything'],
                                    ] as [SortModeDto, string][]
                                  ).map(([m, label]) => (
                                    <button
                                      key={m}
                                      onClick={() => {
                                        setSortMode(m);
                                        void runSortInChat(m);
                                      }}
                                      className={`tactile rounded-lg px-2.5 py-1 text-[11px] font-medium ${
                                        sortMode === m
                                          ? 'bg-sky-500 text-slate-950'
                                          : 'bg-white/[0.06] text-slate-300 hover:text-white'
                                      }`}
                                    >
                                      {label}
                                    </button>
                                  ))}
                                  <label className="ml-2 flex items-center gap-1 text-[11px] text-slate-400">
                                    <input
                                      type="checkbox"
                                      checked={topLevelOnly}
                                      onChange={(e) => setTopLevelOnly(e.target.checked)}
                                    />
                                    Top-level only
                                  </label>
                                  <label className="flex items-center gap-1 text-[11px] text-slate-400">
                                    <input
                                      type="checkbox"
                                      checked={keepNames}
                                      onChange={(e) => setKeepNames(e.target.checked)}
                                    />
                                    Keep names
                                  </label>
                                  <label className="flex items-center gap-1 text-[11px] text-slate-400">
                                    <input
                                      type="checkbox"
                                      checked={groupEvents}
                                      onChange={(e) => setGroupEvents(e.target.checked)}
                                    />
                                    Group events
                                  </label>
                                  <label className="flex items-center gap-1 text-[11px] text-slate-400">
                                    <input
                                      type="checkbox"
                                      checked={splitRaw}
                                      onChange={(e) => setSplitRaw(e.target.checked)}
                                    />
                                    Split RAW
                                  </label>
                                  <button
                                    type="button"
                                    disabled={accuracyLoading}
                                    onClick={() => void runAccuracyCheck()}
                                    className="tactile ml-auto flex items-center gap-1 rounded-lg bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
                                  >
                                    <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.75} />
                                    {accuracyLoading ? 'Checking...' : 'Check Accuracy'}
                                  </button>
                                </div>

                                {msg.sort.rows.length > 0 && (() => {
                                  const avgConf =
                                    (msg.sort.rows.reduce((acc, r) => acc + r.confidence, 0) /
                                      msg.sort.rows.length) *
                                    100;
                                  const highConf = msg.sort.rows.filter((r) => !r.needs_review).length;
                                  return (
                                    <div className="flex flex-wrap items-center gap-2 rounded-xl bg-[#0c0f17] px-3 py-2 text-[11px] text-slate-300">
                                      <span className="tabular-nums font-medium text-emerald-300">
                                        Avg confidence {avgConf.toFixed(0)}%
                                      </span>
                                      <span className="text-slate-600">·</span>
                                      <span className="tabular-nums">
                                        {highConf}/{msg.sort.rows.length} auto-routed
                                      </span>
                                      {msg.sort.personal_routed_count > 0 && (
                                        <>
                                          <span className="text-slate-600">·</span>
                                          <span className="tabular-nums text-sky-300">
                                            {msg.sort.personal_routed_count} via learned folders
                                          </span>
                                        </>
                                      )}
                                    </div>
                                  );
                                })()}

                                {msg.sort.manifest &&
                                  renderVisualFolderTransfers(
                                    msg.id,
                                    msg.sort.manifest,
                                    msg.appliedTxId,
                                    msg.undoneTxId
                                  )}

                                {msg.sort.rows.some((r) => r.needs_review) && (
                                  <div className="rounded-xl bg-[#0c0f17] p-3">
                                    <div className="pb-1.5 text-[11px] font-medium text-amber-300">
                                      Needs Review (stayed untouched · double-click or click the sparkle icon on any folder in Folders to teach Sbup)
                                    </div>
                                    {msg.sort.rows
                                      .filter((r) => r.needs_review)
                                      .map((r) => (
                                        <div
                                          key={r.old_path}
                                          className="mt-1.5 flex items-center justify-between gap-2 text-xs"
                                        >
                                          <button
                                            type="button"
                                            onMouseEnter={() => setHoveredRelPath(r.old_path)}
                                            onMouseLeave={() =>
                                              setHoveredRelPath((cur) =>
                                                cur === r.old_path ? null : cur
                                              )
                                            }
                                            onClick={() => void openFilePreview(r.old_path)}
                                            className="flex min-w-0 items-center gap-1.5 truncate font-mono text-left text-slate-300 hover:text-sky-300"
                                            title="Preview file contents"
                                          >
                                            <Eye className="h-3 w-3 shrink-0 text-sky-400" strokeWidth={1.75} />
                                            <span className="truncate">{r.old_path}</span>
                                          </button>
                                          <button
                                            type="button"
                                            onClick={() => {
                                              setInspectorOpen(true);
                                              setInspectorTab('files');
                                              setHoveredRelPath(r.old_path);
                                            }}
                                            className="tactile shrink-0 rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-sky-500/20 hover:text-sky-200"
                                          >
                                            Locate in Folders
                                          </button>
                                        </div>
                                      ))}
                                  </div>
                                )}
                              </div>
                            )}

                            {msg.dedup && msg.dedup.manifest &&
                              renderVisualFolderTransfers(
                                msg.id,
                                msg.dedup.manifest,
                                msg.appliedTxId,
                                msg.undoneTxId
                              )}

                            {msg.driveMap && (
                              <div className="mt-3 space-y-2 rounded-xl bg-[#0c0f17] p-3">
                                {msg.driveMap.folders.map((f) => {
                                  const pct = Math.min(
                                    100,
                                    (f.total_bytes / Math.max(1, msg.driveMap!.total_bytes)) * 100
                                  );
                                  return (
                                    <button
                                      key={f.rel_path}
                                      type="button"
                                      onClick={() => {
                                        setFilesSubpath(f.rel_path || '.');
                                        setInspectorOpen(true);
                                        setInspectorTab('files');
                                      }}
                                      className="tactile block w-full space-y-1 rounded-lg p-1.5 text-left text-xs hover:bg-white/[0.04]"
                                      title={`Browse scanned files in ${f.rel_path}`}
                                    >
                                      <div className="flex items-center justify-between gap-2">
                                        <span className="flex min-w-0 items-center gap-1.5 font-mono text-slate-200">
                                          <Folder className="h-3.5 w-3.5 shrink-0 text-sky-400" strokeWidth={1.75} />
                                          <span className="truncate">{f.rel_path}</span>
                                        </span>
                                        <div className="flex items-center gap-2 tabular-nums">
                                          {f.is_bundle && (
                                            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                              Protected Bundle
                                            </span>
                                          )}
                                          <span className="font-medium text-white">{formatBytes(f.total_bytes)}</span>
                                          <span className="w-10 text-right text-slate-500">{pct.toFixed(0)}%</span>
                                        </div>
                                      </div>
                                      <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                                        <div
                                          className="h-full rounded-full bg-sky-400/80"
                                          style={{ width: `${Math.max(2, pct)}%` }}
                                        />
                                      </div>
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        </div>
                      )
                    )}

                    {busy && (
                      <div className="msg-enter flex items-center gap-2.5 pl-10 text-xs text-slate-400">
                        <RefreshCw className="h-3.5 w-3.5 animate-spin text-sky-400" strokeWidth={1.75} />
                        <span>{busy}</span>
                      </div>
                    )}
                    <div ref={endRef} />
                  </div>
                )}
              </div>
            </main>

            <div className="composer-scrim pointer-events-none absolute inset-x-0 bottom-0 z-20 flex justify-center px-5 pb-5 pt-14">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void handleSend();
                }}
                className="glass-composer pointer-events-auto w-full max-w-2xl rounded-[22px] p-2"
              >
                <div className="flex items-center gap-2 px-2 py-1">
                  <input
                    ref={inputRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder="Ask Sbup in English, Bisaya, or Tagalog... (Ctrl+K)"
                    className="min-w-0 flex-1 bg-transparent text-sm text-white placeholder:text-slate-500 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={!input.trim() || !!busy}
                    aria-label="Send command"
                    className="tactile flex h-8 w-8 shrink-0 items-center justify-center rounded-[14px] bg-sky-500 text-slate-950 hover:bg-sky-400 disabled:bg-white/[0.08] disabled:text-slate-500"
                  >
                    <ArrowUp className="h-4 w-4" strokeWidth={2.25} />
                  </button>
                </div>

                <div className="mt-1 flex flex-wrap items-center justify-between gap-1.5 px-2 pt-1">
                  <div className="flex flex-wrap items-center gap-1">
                    {[
                      { label: 'Sort', onClick: () => void runSortInChat() },
                      { label: 'Duplicates', onClick: () => void runDedupInChat() },
                      { label: 'Drive Map', onClick: () => void runDriveMapInChat() },
                      { label: 'Try Refusal', onClick: () => void handleSend('burahin mo yung report.pdf') },
                    ].map((chip) => (
                      <button
                        key={chip.label}
                        type="button"
                        onClick={chip.onClick}
                        className="tactile rounded-lg bg-white/[0.05] px-2 py-1 text-[11px] text-slate-400 hover:bg-white/[0.1] hover:text-slate-200"
                      >
                        {chip.label}
                      </button>
                    ))}
                  </div>
                  <span className="text-[10px] text-slate-500">Dry-run first · 100% offline</span>
                </div>
              </form>
            </div>

            {consoleOpen && (
              <div className="z-30 flex h-52 shrink-0 flex-col bg-[#04060a] border-t border-white/[0.08]">
                <div className="flex items-center justify-between bg-[#090c14] px-3.5 py-2 text-[11px]">
                  <div className="flex items-center gap-2 font-mono text-slate-300">
                    <Terminal className="h-3.5 w-3.5 text-rose-400" strokeWidth={1.75} />
                    <span>Rust Error Console (temporary)</span>
                    <span className="tabular-nums text-slate-500">
                      {rustErrors.length} event(s)
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => void refreshErrorLogs()}
                      className="tactile rounded bg-white/[0.06] px-2 py-0.5 text-slate-300 hover:bg-white/[0.12] hover:text-white"
                    >
                      Refresh
                    </button>
                    {rustErrors.length > 0 && (
                      <button
                        type="button"
                        onClick={() => {
                          const dump = rustErrors
                            .map(
                              (e) =>
                                `[${new Date(e.timestamp_ms).toLocaleTimeString()}][${e.source}][${e.command}] ${e.message}`
                            )
                            .join('\n');
                          void navigator.clipboard?.writeText(dump);
                        }}
                        className="tactile rounded bg-white/[0.06] px-2 py-0.5 text-slate-300 hover:bg-white/[0.12] hover:text-white"
                      >
                        Copy All
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        void clearRustErrorLogs().then(() => setRustErrors([]));
                      }}
                      className="tactile rounded bg-white/[0.06] px-2 py-0.5 text-slate-300 hover:bg-white/[0.12] hover:text-white"
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      onClick={() => setConsoleOpen(false)}
                      className="tactile rounded p-0.5 text-slate-400 hover:text-white"
                      aria-label="Close error console"
                    >
                      <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                    </button>
                  </div>
                </div>
                <div className="scroller flex-1 overflow-y-auto px-3.5 py-2 font-mono text-[11px]">
                  {rustErrors.length === 0 ? (
                    <div className="py-4 text-slate-500">
                      No Rust errors captured in this session.
                    </div>
                  ) : (
                    <div className="space-y-1">
                      {[...rustErrors].reverse().map((e) => (
                        <div
                          key={e.id}
                          className="flex items-start gap-2 rounded bg-rose-500/[0.07] px-2 py-1 text-rose-200"
                        >
                          <span className="shrink-0 tabular-nums text-slate-500">
                            {new Date(e.timestamp_ms).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                              second: '2-digit',
                            })}
                          </span>
                          <span className="shrink-0 rounded bg-rose-500/20 px-1 text-[10px] text-rose-300">
                            {e.source}:{e.command}
                          </span>
                          <span className="min-w-0 break-all text-rose-100">{e.message}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {inspectorOpen && (
            <aside className="sidebar-surface scroller flex w-84 shrink-0 flex-col overflow-y-auto p-4">
              <div className="flex items-center justify-between pb-3">
                <div className="flex rounded-xl bg-[#0f131d] p-1">
                  {(
                    [
                      ['files', 'Folders'],
                      ['workspace', 'Status'],
                      ['undo', 'Undo'],
                      ['settings', 'Settings'],
                    ] as [InspectorTab, string][]
                  ).map(([t, label]) => (
                    <button
                      key={t}
                      onClick={() => {
                        setInspectorTab(t);
                        if (t === 'undo') void refreshJournal();
                        if (t === 'files' && status.root) {
                          void loadScannedFiles(filesSubpath, filesFilter, 0, false);
                        }
                      }}
                      className={`tactile rounded-lg px-2 py-1 text-[11px] font-medium ${
                        inspectorTab === t ? 'bg-sky-500 text-slate-950' : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <button
                  onClick={() => setInspectorOpen(false)}
                  className="tactile rounded-lg p-1 text-slate-400 hover:bg-white/[0.08] hover:text-white"
                  aria-label="Close panel"
                >
                  <X className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>

              {inspectorTab === 'files' && (
                <div className="flex min-h-0 flex-1 flex-col space-y-2.5 text-xs">
                  <div className="relative">
                    <Search
                      className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-500"
                      strokeWidth={1.75}
                    />
                    <input
                      value={filesFilter}
                      onChange={(e) => setFilesFilter(e.target.value)}
                      placeholder="Filter scanned files..."
                      className="w-full rounded-xl bg-[#0e121b] py-2 pl-8 pr-7 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:ring-1 focus:ring-sky-500/60"
                    />
                    {filesFilter && (
                      <button
                        type="button"
                        onClick={() => setFilesFilter('')}
                        className="absolute right-2 top-2 text-slate-500 hover:text-white"
                        aria-label="Clear filter"
                      >
                        <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                      </button>
                    )}
                  </div>

                  <div className="rounded-xl bg-[#0b0f18] px-2.5 py-2 text-[11px]">
                    <div className="flex items-center justify-between gap-2 text-slate-400">
                      <span className="flex items-center gap-1.5 font-medium text-slate-200">
                        <Sparkles className="h-3.5 w-3.5 text-sky-400" strokeWidth={1.75} />
                        Teach Folders ({taughtFolders.length})
                      </span>
                      <span className="text-[10px] text-slate-500">Double-click or click icon</span>
                    </div>
                    {taughtFolders.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {taughtFolders.map((tf) => (
                          <button
                            key={tf.rel_path}
                            type="button"
                            onClick={() =>
                              openTeachFolderDialog(tf.rel_path, basename(tf.rel_path) || tf.rel_path, tf.files_learned)
                            }
                            className="tactile max-w-full truncate rounded-md bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300 hover:bg-emerald-500/25"
                            title={tf.description ? `${tf.rel_path}: ${tf.description}` : tf.rel_path}
                          >
                            {basename(tf.rel_path) || tf.rel_path}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center justify-between gap-2 px-0.5 text-[11px] text-slate-400">
                    <span className="tabular-nums">
                      {filesLoading
                        ? 'Loading folders...'
                        : filesFilter.trim()
                          ? `${scannedFiles.length.toLocaleString()} of ${scannedTotal.toLocaleString()} matches`
                          : `${status.indexed_files.toLocaleString()} total files`}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <label className="flex cursor-pointer items-center gap-1 text-[10px] text-slate-500 hover:text-slate-300">
                        <input
                          type="checkbox"
                          checked={includeExcludedTree}
                          onChange={(e) => setIncludeExcludedTree(e.target.checked)}
                        />
                        Excluded
                      </label>
                      {filesSubpath !== '.' && (
                        <button
                          type="button"
                          onClick={() => setFilesSubpath('.')}
                          className="tactile flex items-center gap-1 rounded-md bg-sky-500/15 px-2 py-0.5 text-[10px] text-sky-300 hover:bg-sky-500/25"
                          title="Show all folders"
                        >
                          <span className="max-w-24 truncate font-mono">{filesSubpath}</span>
                          <X className="h-2.5 w-2.5" strokeWidth={2} />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="scroller flex-1 overflow-y-auto pr-0.5">
                    {filesFilter.trim() ? (
                      scannedFiles.length === 0 ? (
                        <div className="rounded-xl bg-[#0e121b] p-5 text-center text-xs text-slate-500">
                          No matching files found.
                        </div>
                      ) : (
                        (() => {
                          const normHover = hoveredRelPath ? normalizeRelPath(hoveredRelPath) : null;
                          const hoverAncestors = new Set(
                            normHover ? ancestorFolderPaths(normHover) : []
                          );
                          const tree = buildFolderTree(scannedFiles, normHover);

                          const renderSearchFolder = (node: FolderTreeNode, depth: number) => {
                            const isAncestor = hoverAncestors.has(node.path);
                            return (
                              <div key={`sdir:${node.path}`}>
                                <div
                                  style={{ paddingLeft: `${depth * 12 + 8}px` }}
                                  className={`flex items-center gap-1.5 rounded-lg py-1.5 pr-2 text-[11px] ${
                                    isAncestor ? 'bg-sky-500/15 text-sky-200' : 'text-slate-300'
                                  }`}
                                >
                                  <ChevronDown className="h-3 w-3 shrink-0 text-slate-500" strokeWidth={2} />
                                  <Folder className="h-3.5 w-3.5 shrink-0 text-amber-300/80" strokeWidth={1.75} />
                                  <span
                                    onDoubleClick={() =>
                                      openTeachFolderDialog(node.path, node.name, node.totalFiles)
                                    }
                                    className="min-w-0 flex-1 cursor-pointer truncate"
                                    title="Double-click to teach Sbup what this folder is for"
                                  >
                                    {node.name}
                                  </span>
                                  <span className="shrink-0 tabular-nums text-[10px] text-slate-500">
                                    {node.totalFiles}
                                  </span>
                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      openTeachFolderDialog(node.path, node.name, node.totalFiles);
                                    }}
                                    className={`tactile shrink-0 rounded p-0.5 ${
                                      taughtFolders.some(
                                        (t) => normalizeRelPath(t.rel_path) === normalizeRelPath(node.path)
                                      )
                                        ? 'bg-emerald-500/20 text-emerald-300'
                                        : 'text-slate-500 hover:bg-sky-500/20 hover:text-sky-300'
                                    }`}
                                    title="Teach Sbup what this folder is for"
                                    aria-label={`Teach folder ${node.name}`}
                                  >
                                    <Sparkles className="h-3 w-3" strokeWidth={1.75} />
                                  </button>
                                </div>
                                <div className="space-y-0.5">
                                  {node.folders.map((sub) => renderSearchFolder(sub, depth + 1))}
                                  {node.files.map((f) => renderLazyFileLeaf(f, depth + 1, normHover))}
                                </div>
                              </div>
                            );
                          };

                          return (
                            <div className="space-y-0.5 pb-2">
                              {tree.folders.map((dir) => renderSearchFolder(dir, 0))}
                              {tree.files.map((f) => renderLazyFileLeaf(f, 0, normHover))}
                              {scannedFiles.length < scannedTotal && (
                                <button
                                  type="button"
                                  disabled={filesLoading}
                                  onClick={() =>
                                    void loadScannedFiles(filesSubpath, filesFilter, scannedFiles.length, true)
                                  }
                                  className="tactile mt-2 w-full rounded-xl bg-white/[0.06] py-2 text-xs font-medium text-slate-300 hover:bg-white/[0.12] hover:text-white disabled:opacity-40"
                                >
                                  Load more ({(scannedTotal - scannedFiles.length).toLocaleString()} left)
                                </button>
                              )}
                            </div>
                          );
                        })()
                      )
                    ) : (
                      (() => {
                        const rootKey = filesSubpath || '.';
                        const rootEntry = dirChildrenCache[rootKey];
                        const normHover = hoveredRelPath ? normalizeRelPath(hoveredRelPath) : null;
                        const hoverAncestors = new Set(
                          normHover ? ancestorFolderPaths(normHover) : []
                        );

                        if (!rootEntry) {
                          return (
                            <div className="rounded-xl bg-[#0e121b] p-5 text-center text-xs text-slate-500">
                              {busy ? 'Scanning folder structure...' : 'No folders loaded yet.'}
                            </div>
                          );
                        }
                        if (rootEntry.folders.length === 0 && rootEntry.files.length === 0) {
                          return (
                            <div className="rounded-xl bg-[#0e121b] p-5 text-center text-xs text-slate-500">
                              No scanned files in this folder yet.
                            </div>
                          );
                        }

                        const renderLazyDir = (dir: FolderChildDirView, depth: number) => {
                          const isAncestor = hoverAncestors.has(dir.rel_path);
                          const isOpen = isAncestor || Boolean(expandedTreeDirs[dir.rel_path]);
                          const childEntry = dirChildrenCache[dir.rel_path];
                          const taughtEntry = taughtFolders.find(
                            (t) => normalizeRelPath(t.rel_path) === normalizeRelPath(dir.rel_path)
                          );

                          return (
                            <div key={`ldir:${dir.rel_path}`}>
                              <div
                                style={{ paddingLeft: `${depth * 12 + 8}px` }}
                                className={`group flex w-full items-center gap-1 rounded-lg py-1 pr-1.5 text-[11px] ${
                                  isAncestor
                                    ? 'bg-sky-500/15 font-medium text-sky-200'
                                    : taughtEntry
                                      ? 'bg-emerald-500/[0.06] text-slate-200 hover:bg-emerald-500/[0.12]'
                                      : 'text-slate-300 hover:bg-white/[0.05] hover:text-white'
                                }`}
                              >
                                <button
                                  type="button"
                                  onClick={() => {
                                    const nextOpen = !isOpen;
                                    setExpandedTreeDirs((prev) => ({
                                      ...prev,
                                      [dir.rel_path]: nextOpen,
                                    }));
                                    if (nextOpen && !childEntry) {
                                      void loadFolderChildren(dir.rel_path, includeExcludedTree);
                                    }
                                  }}
                                  onDoubleClick={(e) => {
                                    e.stopPropagation();
                                    openTeachFolderDialog(dir.rel_path, dir.name, dir.file_count);
                                  }}
                                  className="tactile flex min-w-0 flex-1 items-center gap-1.5 py-0.5 text-left"
                                  title={
                                    taughtEntry
                                      ? `Taught: ${taughtEntry.description || taughtEntry.rel_path} (double-click to edit)`
                                      : `Click to expand · double-click to teach "${dir.name}"`
                                  }
                                >
                                  {isOpen ? (
                                    <ChevronDown className="h-3 w-3 shrink-0 text-slate-500" strokeWidth={2} />
                                  ) : (
                                    <ChevronRight className="h-3 w-3 shrink-0 text-slate-500" strokeWidth={2} />
                                  )}
                                  <Folder
                                    className={`h-3.5 w-3.5 shrink-0 ${
                                      isAncestor
                                        ? 'text-sky-300'
                                        : taughtEntry
                                          ? 'text-emerald-300'
                                          : dir.is_excluded
                                            ? 'text-slate-500'
                                            : 'text-amber-300/80'
                                    }`}
                                    strokeWidth={1.75}
                                  />
                                  <span className="min-w-0 flex-1 truncate">{dir.name}</span>
                                  {taughtEntry && (
                                    <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                                  )}
                                  <span className="shrink-0 tabular-nums text-[10px] text-slate-500">
                                    {dir.file_count.toLocaleString()}
                                  </span>
                                </button>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    openTeachFolderDialog(dir.rel_path, dir.name, dir.file_count);
                                  }}
                                  className={`tactile shrink-0 rounded-md p-1 transition-opacity ${
                                    taughtEntry
                                      ? 'bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30'
                                      : 'text-slate-500 opacity-60 hover:bg-sky-500/20 hover:text-sky-300 group-hover:opacity-100'
                                  }`}
                                  title={
                                    taughtEntry
                                      ? `Taught folder (${taughtEntry.description || 'learned contents'})`
                                      : `Teach Sbup what "${dir.name}" is for`
                                  }
                                  aria-label={`Teach folder ${dir.name}`}
                                >
                                  <Sparkles className="h-3 w-3" strokeWidth={1.75} />
                                </button>
                              </div>
                              {isOpen && (
                                <div className="space-y-0.5">
                                  {!childEntry ? (
                                    <div
                                      style={{ paddingLeft: `${(depth + 1) * 12 + 22}px` }}
                                      className="py-1 text-[10px] text-slate-500"
                                    >
                                      Loading...
                                    </div>
                                  ) : (
                                    <>
                                      {childEntry.folders.map((sub) => renderLazyDir(sub, depth + 1))}
                                      {childEntry.files.map((f) =>
                                        renderLazyFileLeaf(f, depth + 1, normHover)
                                      )}
                                      {childEntry.total_files_in_dir > childEntry.files.length && (
                                        <div
                                          style={{ paddingLeft: `${(depth + 1) * 12 + 22}px` }}
                                          className="py-1 text-[10px] text-slate-500"
                                        >
                                          +
                                          {(
                                            childEntry.total_files_in_dir - childEntry.files.length
                                          ).toLocaleString()}{' '}
                                          more files (use filter above)
                                        </div>
                                      )}
                                    </>
                                  )}
                                </div>
                              )}
                            </div>
                          );
                        };

                        return (
                          <div className="space-y-0.5 pb-2">
                            {rootEntry.folders.map((dir) => renderLazyDir(dir, 0))}
                            {rootEntry.files.map((f) => renderLazyFileLeaf(f, 0, normHover))}
                            {rootEntry.total_files_in_dir > rootEntry.files.length && (
                              <div className="px-2 py-1.5 text-[10px] text-slate-500">
                                +
                                {(
                                  rootEntry.total_files_in_dir - rootEntry.files.length
                                ).toLocaleString()}{' '}
                                more root files (use filter above)
                              </div>
                            )}
                          </div>
                        );
                      })()
                    )}
                  </div>
                </div>
              )}

              {inspectorTab === 'workspace' && (
                <div className="space-y-3 text-xs">
                  <div className="rounded-xl bg-[#141824] p-3.5">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Offline Engine Status
                    </div>
                    <div className="mt-2.5 space-y-2 text-slate-300">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Command Brain</span>
                        <span className="font-medium text-white">
                          {status.has_brain ? '2.62 MB INT8' : 'Rule Fallback'}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Semantic Search</span>
                        <span className="font-medium text-white">
                          {status.embedder_mode?.startsWith('arctic')
                            ? 'Arctic-Embed-XS (384d)'
                            : status.embedder_mode || 'Loading...'}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Base Sorter</span>
                        <span className="font-medium text-white">
                          {status.has_base_router ? '8-type v2.1' : 'Off'}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Learned Folders</span>
                        <span className="tabular-nums font-medium text-white">
                          {status.personal_folder_count}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Index Storage</span>
                        <span className="tabular-nums font-medium text-white">
                          {formatBytes(status.db_size_bytes)}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl bg-[#141824] p-3.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Sort Accuracy Check
                      </span>
                      <button
                        type="button"
                        disabled={!status.root || accuracyLoading}
                        onClick={() => void runAccuracyCheck()}
                        className="tactile rounded-lg bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
                      >
                        {accuracyLoading ? 'Evaluating...' : 'Run Check'}
                      </button>
                    </div>

                    {!accuracyReport ? (
                      <p className="mt-2 leading-relaxed text-slate-400">
                        Tests how accurately Sbup routes files back into their true folders without peeking at folder paths.
                      </p>
                    ) : accuracyReport.evaluated_files === 0 ? (
                      <p className="mt-2 leading-relaxed text-slate-400">
                        No organized subfolder files found to evaluate yet. Put files in folders or teach folders first.
                      </p>
                    ) : (
                      <div className="mt-3 space-y-3">
                        <div className="grid grid-cols-2 gap-2">
                          <div className="rounded-lg bg-[#0c0f17] p-2.5">
                            <div className="text-[10px] text-slate-500">Confident Accuracy</div>
                            <div className="mt-0.5 text-base font-semibold tabular-nums text-emerald-300">
                              {accuracyReport.confident_accuracy_pct.toFixed(1)}%
                            </div>
                            <div className="text-[10px] tabular-nums text-slate-500">
                              {accuracyReport.confident_correct}/{accuracyReport.confident_files} auto-routed
                            </div>
                          </div>
                          <div className="rounded-lg bg-[#0c0f17] p-2.5">
                            <div className="text-[10px] text-slate-500">Overall Match</div>
                            <div className="mt-0.5 text-base font-semibold tabular-nums text-white">
                              {accuracyReport.overall_accuracy_pct.toFixed(1)}%
                            </div>
                            <div className="text-[10px] tabular-nums text-slate-500">
                              {accuracyReport.correct_files}/{accuracyReport.evaluated_files} files ·{' '}
                              {accuracyReport.elapsed_ms.toFixed(0)} ms
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>Auto-route coverage: {accuracyReport.coverage_pct.toFixed(0)}%</span>
                          <span>Avg conf: {accuracyReport.avg_confidence_pct.toFixed(0)}%</span>
                        </div>

                        {accuracyReport.per_folder.length > 0 && (
                          <div className="space-y-1.5">
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                              Per Folder
                            </div>
                            {accuracyReport.per_folder.slice(0, 8).map((pf) => (
                              <div key={pf.folder} className="space-y-1 rounded-lg bg-[#0c0f17] p-2">
                                <div className="flex items-center justify-between gap-2 text-[11px]">
                                  <span className="flex min-w-0 items-center gap-1.5 truncate font-mono text-slate-200">
                                    {pf.taught && (
                                      <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                                    )}
                                    <span className="truncate">{pf.folder}</span>
                                  </span>
                                  <span className="shrink-0 tabular-nums text-slate-300">
                                    {pf.accuracy_pct.toFixed(0)}% ({pf.correct_files}/{pf.total_files})
                                  </span>
                                </div>
                                <div className="h-1 overflow-hidden rounded-full bg-white/[0.06]">
                                  <div
                                    className={`h-full rounded-full ${
                                      pf.accuracy_pct >= 80
                                        ? 'bg-emerald-400'
                                        : pf.accuracy_pct >= 50
                                          ? 'bg-amber-400'
                                          : 'bg-rose-400'
                                    }`}
                                    style={{ width: `${Math.max(4, pf.accuracy_pct)}%` }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        {accuracyReport.mismatches.length > 0 && (
                          <div className="space-y-1.5">
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-300/80">
                              Sample Mismatches ({accuracyReport.mismatches.length})
                            </div>
                            <div className="scroller max-h-40 space-y-1 overflow-y-auto pr-1">
                              {accuracyReport.mismatches.map((mm) => (
                                <button
                                  key={mm.rel_path}
                                  type="button"
                                  onMouseEnter={() => setHoveredRelPath(mm.rel_path)}
                                  onMouseLeave={() =>
                                    setHoveredRelPath((cur) => (cur === mm.rel_path ? null : cur))
                                  }
                                  onClick={() => void openFilePreview(mm.rel_path)}
                                  className="tactile block w-full rounded-lg bg-[#0c0f17] p-2 text-left text-[11px] hover:bg-white/[0.05]"
                                >
                                  <div className="truncate font-mono text-slate-200">{basename(mm.rel_path)}</div>
                                  <div className="mt-0.5 truncate text-[10px] text-slate-400">
                                    True: <span className="text-emerald-300">{mm.actual_folder}</span> · Got:{' '}
                                    <span className="text-amber-300">{mm.predicted_folder}</span> (
                                    {(mm.confidence * 100).toFixed(0)}%)
                                  </div>
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {activeSummary ? (
                    <div className="rounded-xl bg-[#141824] p-3.5">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-white">Key Points (Verbatim)</span>
                        <button
                          onClick={() => setActiveSummary(null)}
                          className="text-slate-400 hover:text-white"
                        >
                          <X className="h-3.5 w-3.5" strokeWidth={1.75} />
                        </button>
                      </div>
                      <div className="mt-1 truncate font-mono text-[11px] text-sky-300">
                        {activeSummary.rel_path}
                      </div>
                      <div className="mt-3 space-y-2">
                        {activeSummary.sentences.map((s, idx) => (
                          <div key={idx} className="rounded-lg bg-[#0c0f17] p-2.5 leading-relaxed text-slate-200">
                            {s}
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-xl bg-[#141824] p-3.5 text-slate-400">
                      <div className="font-medium text-slate-200">Live Inspector</div>
                      <p className="mt-1 leading-relaxed">
                        Click <strong className="text-white">Key Points</strong> on any search result to read verbatim excerpts here while keeping your chat visible.
                      </p>
                    </div>
                  )}
                </div>
              )}

              {inspectorTab === 'undo' && (
                <div className="space-y-2.5">
                  {journal.length === 0 ? (
                    <div className="rounded-xl bg-[#141824] p-6 text-center text-xs text-slate-500">
                      No applied transactions yet.
                    </div>
                  ) : (
                    journal.map((tx) => (
                      <div key={tx.tx_id} className="rounded-xl bg-[#141824] p-3 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-medium text-white">{tx.tx_id}</span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] uppercase ${
                              tx.status === 'applied'
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : 'bg-white/[0.06] text-slate-400'
                            }`}
                          >
                            {tx.status}
                          </span>
                        </div>
                        <div className="mt-1 truncate font-mono text-[11px] text-slate-400">{tx.summary}</div>
                        {tx.status === 'applied' && (
                          <button
                            onClick={() => void undoTxInMessage(tx.tx_id)}
                            className="tactile mt-2 flex items-center gap-1 rounded-lg bg-white/[0.08] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-white/[0.15]"
                          >
                            <RotateCcw className="h-3 w-3" strokeWidth={1.75} />
                            1-Click Undo
                          </button>
                        )}
                      </div>
                    ))
                  )}
                </div>
              )}

              {inspectorTab === 'settings' && (
                <div className="space-y-4 rounded-xl bg-[#141824] p-3.5 text-xs">
                  <div className="space-y-2">
                    <label className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        className="mt-0.5"
                        checked={prefsDraft.turbo_ntfs_enabled}
                        onChange={(e) => setPrefsDraft({ ...prefsDraft, turbo_ntfs_enabled: e.target.checked })}
                      />
                      <div>
                        <div className="flex items-center gap-2 font-medium text-white">
                          <span>Instant NTFS Drive Scan</span>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] ${
                              ntfsActive
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : 'bg-white/[0.07] text-slate-400'
                            }`}
                          >
                            {ntfsActive ? 'Active' : 'Win32 Fallback'}
                          </span>
                        </div>
                        <div className="text-slate-400">
                          Read-only elevated NTFS/USN helper (default On, falls back safely if declined).
                        </div>
                      </div>
                    </label>
                    {!ntfsActive && (
                      <button
                        type="button"
                        onClick={() => {
                          void startNtfsHelper().then((res) => {
                            setNtfsActive(res === 'running' || res === 'started');
                          });
                        }}
                        className="tactile rounded-lg bg-sky-500/15 px-2.5 py-1.5 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25"
                      >
                        Start Elevated NTFS Helper
                      </button>
                    )}
                  </div>
                  <label className="flex items-start gap-2.5">
                    <input
                      type="checkbox"
                      className="mt-0.5"
                      checked={prefsDraft.ocr_enabled}
                      onChange={(e) => setPrefsDraft({ ...prefsDraft, ocr_enabled: e.target.checked })}
                    />
                    <div>
                      <div className="font-medium text-white">Built-in Windows OCR</div>
                      <div className="text-slate-400">Offline Windows.Media.Ocr (0 MB).</div>
                    </div>
                  </label>
                  <div className="space-y-3 pt-1">
                    <div>
                      <div className="flex justify-between text-slate-300">
                        <span>CPU Threads</span>
                        <span className="tabular-nums text-white">{prefsDraft.max_worker_threads}</span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={4}
                        value={prefsDraft.max_worker_threads}
                        onChange={(e) =>
                          setPrefsDraft({ ...prefsDraft, max_worker_threads: Number(e.target.value) })
                        }
                        className="mt-1 w-full"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-slate-300">
                        <span>Memory Cap</span>
                        <span className="tabular-nums text-white">{prefsDraft.max_ram_mb} MB</span>
                      </div>
                      <input
                        type="range"
                        min={256}
                        max={600}
                        step={32}
                        value={prefsDraft.max_ram_mb}
                        onChange={(e) => setPrefsDraft({ ...prefsDraft, max_ram_mb: Number(e.target.value) })}
                        className="mt-1 w-full"
                      />
                    </div>
                    <div>
                      <div className="flex justify-between text-slate-300">
                        <span>Sort Confidence</span>
                        <span className="tabular-nums text-white">
                          {prefsDraft.review_confidence_threshold_pct}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={60}
                        max={95}
                        value={prefsDraft.review_confidence_threshold_pct}
                        onChange={(e) =>
                          setPrefsDraft({
                            ...prefsDraft,
                            review_confidence_threshold_pct: Number(e.target.value),
                          })
                        }
                        className="mt-1 w-full"
                      />
                    </div>
                  </div>
                  <button
                    onClick={() => {
                      void dispatchCommand({ UpdatePrefs: prefsDraft }).then(refreshStatus);
                      setInspectorTab('workspace');
                    }}
                    className="tactile w-full rounded-xl bg-sky-500 py-2 font-semibold text-slate-950 hover:bg-sky-400"
                  >
                    Save Preferences
                  </button>

                  <div className="space-y-2.5 border-t border-white/[0.08] pt-4">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-rose-300/80">
                      Memory &amp; Reset
                    </div>
                    <p className="leading-relaxed text-slate-400">
                      Remove taught folder memory or wipe Sbup&apos;s entire local index and session memory. Your real files on disk are never deleted or modified.
                    </p>
                    <button
                      type="button"
                      disabled={resetBusy}
                      onClick={() => void runResetMemory('learned_folders_only')}
                      className="tactile flex w-full items-center justify-center gap-1.5 rounded-xl bg-amber-500/15 py-2 text-xs font-medium text-amber-200 hover:bg-amber-500/25 disabled:opacity-40"
                    >
                      <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
                      {resetBusy ? 'Resetting...' : `Reset Learned Folders (${taughtFolders.length})`}
                    </button>
                    {!confirmFullReset ? (
                      <button
                        type="button"
                        disabled={resetBusy}
                        onClick={() => setConfirmFullReset(true)}
                        className="tactile flex w-full items-center justify-center gap-1.5 rounded-xl bg-rose-500/15 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-40"
                      >
                        <ShieldAlert className="h-3.5 w-3.5" strokeWidth={1.75} />
                        Reset All Memory (Index + Taught + Chat)
                      </button>
                    ) : (
                      <div className="space-y-2 rounded-xl bg-rose-500/12 p-3">
                        <div className="font-medium text-rose-200">
                          Confirm full memory reset?
                        </div>
                        <div className="text-[11px] text-rose-200/80">
                          Clears learned folders, file index, OCR cache, embeddings, and saved session history. Real files stay untouched.
                        </div>
                        <div className="flex gap-2">
                          <button
                            type="button"
                            disabled={resetBusy}
                            onClick={() => void runResetMemory('all_memory')}
                            className="tactile flex-1 rounded-lg bg-rose-500 py-1.5 text-xs font-semibold text-slate-950 hover:bg-rose-400 disabled:opacity-40"
                          >
                            {resetBusy ? 'Clearing...' : 'Yes, Reset All'}
                          </button>
                          <button
                            type="button"
                            disabled={resetBusy}
                            onClick={() => setConfirmFullReset(false)}
                            className="tactile rounded-lg bg-white/[0.08] px-3 py-1.5 text-xs text-slate-200 hover:bg-white/[0.15]"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    )}
                    {resetNotice && (
                      <div className="rounded-xl bg-white/[0.05] px-3 py-2 text-[11px] leading-relaxed text-slate-200">
                        {resetNotice}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </aside>
          )}
        </div>
      </div>

      <dialog
        ref={teachDialogRef}
        aria-labelledby="teach-folder-title"
        {...({ closedby: 'any' } as Record<string, string>)}
        className="preview-dialog"
        style={{ maxWidth: '34rem' }}
      >
        <div className="flex items-start justify-between gap-3 bg-[#090c13] px-5 py-4">
          <div className="min-w-0 flex-1">
            <h1 id="teach-folder-title" className="flex items-center gap-2 text-base font-semibold text-white">
              <Sparkles className="h-4 w-4 text-sky-400" strokeWidth={1.75} />
              <span className="truncate">Teach Folder: {teachTarget?.name ?? ''}</span>
            </h1>
            {teachTarget && (
              <div className="mt-1 truncate font-mono text-[11px] text-sky-300/80">
                {teachTarget.relPath}
                {typeof teachTarget.fileCount === 'number'
                  ? ` · ${teachTarget.fileCount.toLocaleString()} file(s)`
                  : ''}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={closeTeachFolderDialog}
            aria-label="Close teach dialog"
            className="tactile rounded-lg bg-white/[0.07] p-1.5 text-slate-300 hover:bg-white/[0.15] hover:text-white"
          >
            <X className="h-4 w-4" strokeWidth={2} />
          </button>
        </div>

        <div className="space-y-4 p-5 text-xs">
          <p className="leading-relaxed text-slate-400">
            Describe what belongs here. Sbup will read files, extensions, filenames, and text inside this folder offline so future files route here automatically.
          </p>

          <div className="space-y-1.5">
            <label htmlFor="teach-folder-desc" className="block font-medium text-slate-200">
              What is this folder for?
            </label>
            <textarea
              id="teach-folder-desc"
              rows={3}
              value={teachDescription}
              onChange={(e) => setTeachDescription(e.target.value)}
              placeholder='e.g. "This is a skill folder for an AI agent" or "This is a game file"'
              className="w-full rounded-xl bg-[#04060a] p-3 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:ring-1 focus:ring-sky-500/70"
            />
          </div>

          <div className="space-y-1.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Quick examples
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                'This is a skill folder for an AI agent',
                'This is a game file',
                'Work invoices, receipts, and billing PDFs',
                'School lectures, assignments, and study notes',
              ].map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => setTeachDescription(ex)}
                  className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] text-slate-300 hover:bg-sky-500/20 hover:text-white"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>

          {teachFeedback && (
            <div
              className={`rounded-xl px-3.5 py-2.5 text-xs ${
                teachFeedback.startsWith('Error:')
                  ? 'bg-rose-500/15 text-rose-200'
                  : 'bg-emerald-500/15 text-emerald-200'
              }`}
            >
              {teachFeedback}
            </div>
          )}

          <div className="flex items-center justify-between gap-2 pt-1">
            {teachTarget &&
            taughtFolders.some(
              (t) => normalizeRelPath(t.rel_path) === normalizeRelPath(teachTarget.relPath)
            ) ? (
              <button
                type="button"
                disabled={teachBusy}
                onClick={() => void submitForgetFolder(teachTarget.relPath)}
                className="tactile rounded-xl bg-rose-500/15 px-3 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-40"
              >
                Forget Folder
              </button>
            ) : (
              <span className="text-[11px] text-slate-500">100% offline · Arctic-Embed-XS + local router</span>
            )}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={closeTeachFolderDialog}
                className="tactile rounded-xl bg-white/[0.07] px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-white/[0.14]"
              >
                Close
              </button>
              <button
                type="button"
                disabled={teachBusy || !teachTarget}
                onClick={() => void submitTeachFolder()}
                className="tactile flex items-center gap-1.5 rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-40"
              >
                <Sparkles className="h-3.5 w-3.5" strokeWidth={2} />
                {teachBusy ? 'Reading folder...' : 'Teach Folder'}
              </button>
            </div>
          </div>
        </div>
      </dialog>

      <dialog
        ref={previewDialogRef}
        aria-labelledby="file-preview-title"
        {...({ closedby: 'any' } as Record<string, string>)}
        className="preview-dialog"
      >
        <div className="flex items-start justify-between gap-3 bg-[#090c13] px-5 py-4">
          <div className="min-w-0 flex-1">
            <h1 id="file-preview-title" className="truncate text-base font-semibold text-white">
              {previewFile ? basename(previewFile.rel_path) : 'File Preview'}
            </h1>
            {previewFile && (
              <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                <span className="truncate font-mono text-sky-300/90">{previewFile.rel_path}</span>
                <span className="tabular-nums">· {formatBytes(previewFile.size_bytes)}</span>
                {previewFile.mtime_ns > 0 && <span>· {formatMtime(previewFile.mtime_ns)}</span>}
                {previewFile.ext && (
                  <span className="rounded bg-white/[0.08] px-1.5 py-0.5 uppercase text-slate-200">
                    {previewFile.ext}
                  </span>
                )}
                {previewFile.ocr_applied && (
                  <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-amber-200">
                    Windows OCR
                  </span>
                )}
                {previewFile.is_text_indexed && (
                  <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-emerald-200">
                    Indexed
                  </span>
                )}
              </div>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {previewFile && previewFile.content && (
              <button
                type="button"
                onClick={() => {
                  void navigator.clipboard?.writeText(previewFile.content);
                  setCopiedPreview(true);
                  window.setTimeout(() => setCopiedPreview(false), 1600);
                }}
                className="tactile rounded-lg bg-white/[0.07] px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.14]"
              >
                {copiedPreview ? 'Copied' : 'Copy Text'}
              </button>
            )}
            {previewFile && (
              <>
                <button
                  type="button"
                  onClick={() => void dispatchCommand({ RevealInExplorer: { rel_path: previewFile.rel_path } })}
                  className="tactile rounded-lg bg-white/[0.07] px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.14]"
                >
                  Explorer
                </button>
                <button
                  type="button"
                  onClick={() => void dispatchCommand({ OpenFile: { rel_path: previewFile.rel_path } })}
                  className="tactile flex items-center gap-1 rounded-lg bg-sky-500 px-2.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400"
                >
                  <ExternalLink className="h-3.5 w-3.5" strokeWidth={2} />
                  Open
                </button>
              </>
            )}
            <button
              type="button"
              autoFocus
              onClick={closeFilePreview}
              aria-label="Close file preview"
              className="tactile rounded-lg bg-white/[0.07] p-1.5 text-slate-300 hover:bg-white/[0.15] hover:text-white"
            >
              <X className="h-4 w-4" strokeWidth={2} />
            </button>
          </div>
        </div>

        <div className="scroller min-h-0 flex-1 space-y-4 overflow-y-auto p-5">
          {previewLoading && (
            <div className="flex items-center justify-center gap-2.5 py-16 text-sm text-slate-400">
              <RefreshCw className="h-4 w-4 animate-spin text-sky-400" strokeWidth={1.75} />
              <span>Reading file contents offline...</span>
            </div>
          )}

          {previewError && (
            <div className="rounded-xl bg-rose-500/12 p-4 text-xs text-rose-200">
              <div className="font-semibold text-rose-300">Could not preview this file</div>
              <p className="mt-1">{previewError}</p>
            </div>
          )}

          {previewFile && !previewLoading && (
            <>
              {previewFile.image_data_url && (
                <div className="flex justify-center rounded-xl bg-[#04060a] p-4">
                  <img
                    src={previewFile.image_data_url}
                    alt={basename(previewFile.rel_path)}
                    className="max-h-96 max-w-full rounded-lg object-contain"
                  />
                </div>
              )}

              {previewFile.summary_sentences.length > 0 && (
                <div className="rounded-xl bg-[#0e131e] p-3.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">
                    Key Points (Extracted Verbatim)
                  </div>
                  <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-slate-200">
                    {previewFile.summary_sentences.map((s, idx) => (
                      <li key={idx} className="rounded-lg bg-[#070a10] px-3 py-2">
                        {s}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {previewFile.content ? (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px] text-slate-400">
                    <span className="font-medium uppercase tracking-wider text-slate-500">
                      {previewFile.ocr_applied ? 'Extracted OCR Text' : 'File Contents'}
                    </span>
                    <span className="tabular-nums">
                      {previewFile.total_chars.toLocaleString()} chars
                      {previewFile.truncated ? ' (showing first 24,000)' : ''}
                    </span>
                  </div>
                  <pre className="whitespace-pre-wrap break-words rounded-xl bg-[#04060a] p-4 font-mono text-xs leading-relaxed text-slate-200">
                    {previewFile.content}
                  </pre>
                </div>
              ) : !previewFile.image_data_url ? (
                <div className="rounded-xl bg-[#0c1019] p-5 text-xs text-slate-300">
                  <div className="font-semibold text-white">Binary or non-text file</div>
                  <p className="mt-1 leading-relaxed text-slate-400">
                    This file has no readable plain text body. You can inspect its location in Explorer or open it in its default Windows app if it is a safe non-executable file.
                  </p>
                  <div className="mt-3 rounded-lg bg-[#05070b] px-3 py-2 font-mono text-[11px] text-slate-400">
                    {previewFile.abs_path}
                  </div>
                </div>
              ) : null}
            </>
          )}
        </div>
      </dialog>
    </div>
  );
}
