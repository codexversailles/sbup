import { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  FileSearch,
  FileText,
  Folder,
  FolderKanban,
  FolderOpen,
  HardDrive,
  History,
  Layers,
  Lock,
  PanelLeft,
  PanelRight,
  Plus,
  RefreshCw,
  RotateCcw,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { dispatchCommand, pickFolder } from './bridge';
import type {
  CommandPreviewState,
  DedupPreviewState,
  DriveMapState,
  DryRunManifestV2,
  ExtendedSortState,
  JournalTxView,
  PlannedOperationV2,
  SearchHitView,
  SortModeDto,
  UiPrefs,
  WorkspaceStatusView,
} from './types';

type InspectorTab = 'workspace' | 'undo' | 'settings';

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
  files: { name: string; fromPath: string; sizeBytes: number }[];
  totalBytes: number;
}

const DEFAULT_PREFS: UiPrefs = {
  turbo_ntfs_enabled: false,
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
    case 'ask_user':
      return 'Need a quick clarification';
    case 'cannot_answer':
      return 'Action blocked for safety';
    default:
      return tool || 'Command preview';
  }
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('workspace');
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
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});
  const [activeSummary, setActiveSummary] = useState<{ rel_path: string; sentences: string[] } | null>(null);
  const [sortMode, setSortMode] = useState<SortModeDto>('all');
  const [keepNames, setKeepNames] = useState(true);
  const [groupEvents, setGroupEvents] = useState(true);
  const [splitRaw, setSplitRaw] = useState(false);
  const [reviewTargets, setReviewTargets] = useState<Record<string, string>>({});
  const [journal, setJournal] = useState<JournalTxView[]>([]);

  const inputRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const msgRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const pushMsg = (msg: ChatMessage) => {
    setMessages((prev) => [...prev, msg]);
  };

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, busy]);

  useEffect(() => {
    void (async () => {
      const ev = await dispatchCommand('GetWorkspaceStatus');
      if ('WorkspaceStatus' in ev) {
        const st = ev.WorkspaceStatus as WorkspaceStatusView;
        setStatus(st);
        setPrefsDraft(st.prefs);
      }
      const j = await dispatchCommand({ ListJournal: { limit: 100 } });
      if ('JournalHistory' in j) {
        setJournal((j.JournalHistory as { entries: JournalTxView[] }).entries);
      }
    })();
  }, []);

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

  const handleChooseFolder = async () => {
    const picked = await pickFolder();
    if (!picked) return;
    setBusy('Opening folder...');
    try {
      const openEv = await dispatchCommand({
        OpenWorkspace: {
          root: picked,
          use_app_data_db: true,
          use_turbo_ntfs: status.prefs.turbo_ntfs_enabled,
        },
      });
      if ('WorkspaceStatus' in openEv) {
        const st = openEv.WorkspaceStatus as WorkspaceStatusView;
        setStatus(st);
        setPrefsDraft(st.prefs);
      }
      setBusy('Scanning folder...');
      const scanEv = await dispatchCommand({
        ScanRoot: { root: picked, use_turbo_ntfs: status.prefs.turbo_ntfs_enabled },
      });
      if ('ScanProgress' in scanEv) {
        const sp = scanEv.ScanProgress as { files_seen: number; mode: string; elapsed_ms: number };
        await refreshStatus();
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone: 'ok',
          title: `Workspace ready: ${basename(picked)}`,
          subtitle: `Scanned ${sp.files_seen.toLocaleString()} files (${sp.mode}) in ${sp.elapsed_ms.toFixed(1)} ms at ${picked}.`,
        });
      }
    } finally {
      setBusy(null);
    }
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
          top_level_only: false,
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

  const runTeachInChat = async () => {
    if (!status.root) return;
    pushMsg({ id: makeId(), role: 'user', text: 'Teach Sbup my folder layout', time: nowClock() });
    setBusy('Learning your folders...');
    try {
      const ev = await dispatchCommand({ TrainPersonalFolders: { root: status.root } });
      if ('PersonalTrainerReady' in ev) {
        const pt = ev.PersonalTrainerReady as { folder_count: number; file_count: number; elapsed_ms: number };
        await refreshStatus();
        pushMsg({
          id: makeId(),
          role: 'assistant',
          time: nowClock(),
          tone: 'ok',
          title: `Learned ${pt.folder_count} personal folder(s)`,
          subtitle: `Trained offline from ${pt.file_count} files in ${pt.elapsed_ms.toFixed(1)} ms.`,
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
        const tone = tool === 'cannot_answer' ? 'err' : tool === 'ask_user' ? 'warn' : 'default';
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
          const showAllKey = `${expandKey}_all`;
          const showAll = expandedGroups[showAllKey] ?? false;
          const visibleFiles = showAll ? grp.files : grp.files.slice(0, 25);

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
                  <div className="flex items-center justify-between pb-1.5 text-[10px] font-medium uppercase tracking-wider text-slate-500">
                    <span>
                      Files going into {grp.folderName} ({grp.files.length})
                    </span>
                    {grp.files.length > 25 && (
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedGroups((prev) => ({ ...prev, [showAllKey]: !showAll }))
                        }
                        className="tactile rounded bg-white/[0.06] px-2 py-0.5 text-[10px] normal-case text-sky-300 hover:bg-white/[0.12]"
                      >
                        {showAll ? 'Show fewer' : `Show all ${grp.files.length}`}
                      </button>
                    )}
                  </div>
                  <div className="scroller max-h-56 space-y-1 overflow-y-auto pr-1">
                    {visibleFiles.map((f, fIdx) => (
                      <div
                        key={`${f.name}_${fIdx}`}
                        className="flex items-center justify-between gap-2 rounded-lg bg-white/[0.03] px-2.5 py-1.5 text-xs"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <FileText className="h-3.5 w-3.5 shrink-0 text-sky-400/80" strokeWidth={1.75} />
                          <span className="truncate font-mono text-slate-200">{f.name}</span>
                          <span className="hidden truncate text-[11px] text-slate-500 sm:inline">
                            from {f.fromPath}/
                          </span>
                        </div>
                        <span className="shrink-0 tabular-nums text-[11px] text-slate-400">
                          {formatBytes(f.sizeBytes)}
                        </span>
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

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#090b10] text-[#eceef2]">
      {sidebarOpen && (
        <aside className="flex w-60 shrink-0 flex-col bg-[#0e1118]">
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
              title="New session"
            >
              <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
              New
            </button>
          </div>

          <div className="px-3 pb-3">
            <div className="rounded-xl bg-[#141824] p-2.5">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Workspace</span>
                <span className="tabular-nums text-slate-500">
                  {status.indexed_files.toLocaleString()} files
                </span>
              </div>
              <div
                className="mt-1 truncate text-xs font-medium text-white"
                title={status.root ?? 'No folder selected'}
              >
                {status.root ? basename(status.root) : 'Choose a folder'}
              </div>
              <div className="truncate font-mono text-[10px] text-slate-500">
                {status.root ?? 'AppData non-intrusive index'}
              </div>
              <div className="mt-2 flex gap-1.5">
                <button
                  onClick={handleChooseFolder}
                  className="tactile flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-white/[0.06] px-2 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.12]"
                >
                  <FolderOpen className="h-3.5 w-3.5" strokeWidth={1.75} />
                  Switch
                </button>
                <button
                  disabled={!status.root || !!busy}
                  onClick={() =>
                    status.root &&
                    void dispatchCommand({
                      ScanRoot: { root: status.root, use_turbo_ntfs: status.prefs.turbo_ntfs_enabled },
                    }).then(refreshStatus)
                  }
                  className="tactile flex items-center justify-center rounded-lg bg-white/[0.06] px-2.5 py-1.5 text-slate-300 hover:bg-white/[0.12] disabled:opacity-40"
                  title="Rescan folder"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} strokeWidth={1.75} />
                </button>
              </div>
            </div>
          </div>

          <div className="px-3.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            Session Timeline
          </div>
          <div className="scroller flex-1 space-y-0.5 overflow-y-auto px-2.5">
            {userMessages.length === 0 ? (
              <div className="px-2 py-3 text-xs text-slate-500">
                Commands in this session appear here so you can jump back anytime.
              </div>
            ) : (
              userMessages.map((um) => (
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

          <div className="space-y-1 p-2.5">
            <div className="px-1 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Tools
            </div>
            {[
              { label: 'Organize & Sort', icon: FolderKanban, action: () => void runSortInChat() },
              { label: 'Find Duplicates', icon: Copy, action: () => void runDedupInChat() },
              { label: 'Drive Size Map', icon: HardDrive, action: () => void runDriveMapInChat() },
              { label: 'Teach My Folders', icon: Sparkles, action: () => void runTeachInChat() },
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
                                      onClick={() => void handleSend(`move ${f} to Archive`)}
                                      className="tactile rounded-lg bg-white/[0.06] px-2.5 py-1 text-xs text-slate-200 hover:bg-sky-500/20"
                                    >
                                      {f}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            )}

                            {msg.search && (
                              <div className="mt-3 space-y-1.5">
                                {msg.search.hits.map((hit) => (
                                  <div
                                    key={hit.rel_path}
                                    className="flex items-start justify-between gap-3 rounded-xl bg-[#0c0f17] p-3"
                                  >
                                    <div className="min-w-0">
                                      <div className="truncate font-mono text-xs font-medium text-white">
                                        {hit.rel_path}
                                      </div>
                                      <p className="mt-0.5 line-clamp-2 text-xs text-slate-400">{hit.snippet}</p>
                                    </div>
                                    <div className="flex shrink-0 items-center gap-1">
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
                                </div>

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
                                      Needs Review (stayed untouched - teach Sbup where they go)
                                    </div>
                                    {msg.sort.rows
                                      .filter((r) => r.needs_review)
                                      .map((r) => (
                                        <div
                                          key={r.old_path}
                                          className="mt-1.5 flex items-center justify-between gap-2 text-xs"
                                        >
                                          <span className="truncate font-mono text-slate-300">{r.old_path}</span>
                                          <div className="flex items-center gap-1.5">
                                            <input
                                              value={reviewTargets[r.old_path] ?? ''}
                                              onChange={(e) =>
                                                setReviewTargets((prev) => ({
                                                  ...prev,
                                                  [r.old_path]: e.target.value,
                                                }))
                                              }
                                              placeholder="Folder..."
                                              className="w-32 rounded-lg bg-[#161b2a] px-2.5 py-1 text-xs text-white focus:outline-none focus:ring-1 focus:ring-sky-500/60"
                                            />
                                            <button
                                              disabled={!(reviewTargets[r.old_path] ?? '').trim()}
                                              onClick={() =>
                                                void dispatchCommand({
                                                  RecordFeedback: {
                                                    rel_path: r.old_path,
                                                    chosen_folder: reviewTargets[r.old_path].trim(),
                                                  },
                                                }).then(() =>
                                                  pushMsg({
                                                    id: makeId(),
                                                    role: 'assistant',
                                                    time: nowClock(),
                                                    tone: 'ok',
                                                    title: `Learned folder for ${basename(r.old_path)}`,
                                                    subtitle: `Future similar files will route to ${reviewTargets[r.old_path].trim()}.`,
                                                  })
                                                )
                                              }
                                              className="tactile rounded-lg bg-amber-500/80 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-amber-400 disabled:opacity-40"
                                            >
                                              Teach
                                            </button>
                                          </div>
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
                                    <div key={f.rel_path} className="space-y-1 text-xs">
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
                                    </div>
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

            <div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex justify-center bg-gradient-to-t from-[#090b10] via-[#090b10]/90 to-transparent px-5 pb-5 pt-10">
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
          </div>

          {inspectorOpen && (
            <aside className="scroller flex w-80 shrink-0 flex-col overflow-y-auto bg-[#0e1118] p-4">
              <div className="flex items-center justify-between pb-3">
                <div className="flex rounded-xl bg-[#151a27] p-1">
                  {(
                    [
                      ['workspace', 'Workspace'],
                      ['undo', 'Undo'],
                      ['settings', 'Settings'],
                    ] as [InspectorTab, string][]
                  ).map(([t, label]) => (
                    <button
                      key={t}
                      onClick={() => {
                        setInspectorTab(t);
                        if (t === 'undo') void refreshJournal();
                      }}
                      className={`tactile rounded-lg px-2.5 py-1 text-xs font-medium ${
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
                >
                  <X className="h-4 w-4" strokeWidth={1.75} />
                </button>
              </div>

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
                  <label className="flex items-start gap-2.5">
                    <input
                      type="checkbox"
                      className="mt-0.5"
                      checked={prefsDraft.turbo_ntfs_enabled}
                      onChange={(e) => setPrefsDraft({ ...prefsDraft, turbo_ntfs_enabled: e.target.checked })}
                    />
                    <div>
                      <div className="font-medium text-white">Instant NTFS Drive Scan</div>
                      <div className="text-slate-400">Optional read-only helper (default Off).</div>
                    </div>
                  </label>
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
                </div>
              )}
            </aside>
          )}
        </div>
      </div>
    </div>
  );
}
