use serde::{Deserialize, Serialize};

const SYSTEM_DIRS: &[&str] = &[
    "windows",
    "$recycle.bin",
    "system volume information",
    "program files",
    "program files (x86)",
    "programdata",
    "appdata",
    "recovery",
    "perflogs",
    "msocache",
    "winsxs",
    "drivers",
    "intel",
    "amd",
    "nvidia",
    "boot",
    "efi",
    "config.msi",
    "documents and settings",
];

const DEV_CACHE_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".cargo",
    ".rustup",
    ".gradle",
    ".m2",
    ".nuget",
    ".vs",
    ".vscode",
    ".idea",
    "bin",
    "obj",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".cache",
    "vendor",
    "packages",
    "bower_components",
    "site-packages",
    "cmake-build-debug",
    "cmake-build-release",
    ".gemini",
    ".agents",
    ".npm",
    ".pnpm-store",
    ".yarn",
    ".ollama",
    ".huggingface",
    ".docker",
    ".android",
    ".conda",
    ".pyenv",
    ".nvm",
    ".claude",
    ".cursor",
];

const MEDIA_GAME_EXACT: &[&str] = &[
    "steamapps",
    "epic games",
    "riot games",
    "xboxgames",
    "gog games",
    "ubisoft game launcher",
    "origin games",
    "ea games",
    "blizzard",
    "minecraft",
    "mods",
    "games",
    "videos",
    "audio",
    "music",
    "recordings",
    "obs",
    "captures",
    "wallpapers",
    "movies",
    "clips",
    "podcasts",
    "soundtracks",
    "roms",
    "isos",
];

const MEDIA_GAME_TOKENS: &[&str] = &[
    "games",
    "mods",
    "steamapps",
    "videos",
    "audio",
    "recordings",
    "soundtracks",
    "movies",
    "wallpapers",
    "1080p",
    "2160p",
    "720p",
    "bluray",
    "webrip",
    "x264",
    "x265",
    "repack",
    "ffmpeg",
];

const DOCUMENT_KEEP_TOKENS: &[&str] = &[
    "document",
    "documents",
    "doc",
    "docs",
    "school",
    "work",
    "finance",
    "invoice",
    "invoices",
    "paper",
    "papers",
    "note",
    "notes",
    "report",
    "reports",
    "resume",
    "resumes",
    "letter",
    "letters",
    "archive",
    "receipt",
    "receipts",
    "pdf",
    "inbox",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    SystemDir,
    DevCache,
    MediaOrGameDir,
    CustomRule,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExclusionPolicy {
    pub exclude_system_dirs: bool,
    pub exclude_dev_dirs: bool,
    pub exclude_media_game_dirs: bool,
    pub include_all: bool,
    pub extra_excluded_names: Vec<String>,
}

impl Default for ExclusionPolicy {
    fn default() -> Self {
        Self {
            exclude_system_dirs: true,
            exclude_dev_dirs: true,
            exclude_media_game_dirs: true,
            include_all: false,
            extra_excluded_names: Vec::new(),
        }
    }
}

impl ExclusionPolicy {
    pub fn include_everything() -> Self {
        Self {
            exclude_system_dirs: false,
            exclude_dev_dirs: false,
            exclude_media_game_dirs: false,
            include_all: true,
            extra_excluded_names: Vec::new(),
        }
    }
}

pub fn classify_excluded_dir_segment(
    segment: &str,
    policy: &ExclusionPolicy,
) -> Option<ExclusionReason> {
    if policy.include_all {
        return None;
    }
    let lower = segment.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    if policy
        .extra_excluded_names
        .iter()
        .any(|x| x.eq_ignore_ascii_case(&lower))
    {
        return Some(ExclusionReason::CustomRule);
    }
    if policy.exclude_system_dirs && SYSTEM_DIRS.contains(&lower.as_str()) {
        return Some(ExclusionReason::SystemDir);
    }
    if policy.exclude_dev_dirs && DEV_CACHE_DIRS.contains(&lower.as_str()) {
        return Some(ExclusionReason::DevCache);
    }
    if policy.exclude_media_game_dirs {
        if MEDIA_GAME_EXACT.contains(&lower.as_str()) {
            return Some(ExclusionReason::MediaOrGameDir);
        }
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        let has_media_game = tokens.iter().any(|t| MEDIA_GAME_TOKENS.contains(t))
            || lower.contains("games")
            || lower.contains("repack");
        let has_doc_keep = tokens.iter().any(|t| DOCUMENT_KEEP_TOKENS.contains(t));
        if has_media_game && !has_doc_keep {
            return Some(ExclusionReason::MediaOrGameDir);
        }
    }
    None
}

pub fn is_rel_path_excluded(
    rel_path: &str,
    is_dir: bool,
    policy: &ExclusionPolicy,
) -> Option<ExclusionReason> {
    if policy.include_all {
        return None;
    }
    let parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    let check_len = if is_dir {
        parts.len()
    } else {
        parts.len().saturating_sub(1)
    };
    for seg in &parts[..check_len] {
        if let Some(reason) = classify_excluded_dir_segment(seg, policy) {
            return Some(reason);
        }
    }
    None
}
