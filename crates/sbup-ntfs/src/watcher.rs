use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use notify::{Config, Event, RecommendedWatcher, RecursiveMode, Watcher};

use crate::{
    NtfsGuardError, ResolveOptions, canonicalize_root, is_office_lock_name, validate_relative_path,
};

pub struct FolderWatcher {
    _watcher: RecommendedWatcher,
    changed: Arc<Mutex<HashSet<String>>>,
}

impl FolderWatcher {
    pub fn start(root: impl AsRef<Path>) -> Result<Self, NtfsGuardError> {
        let canon_root = canonicalize_root(root)?;
        let changed: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
        let sink = Arc::clone(&changed);
        let root_clone = canon_root.clone();

        let mut watcher = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| {
                let Ok(event) = res else {
                    return;
                };
                let mut guard = sink
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for p in event.paths {
                    if let Some(rel) = relative_under_root(&root_clone, &p) {
                        if let Some(base) = rel.rsplit('/').next() {
                            if is_office_lock_name(base) {
                                continue;
                            }
                        }
                        if let Ok(norm) = validate_relative_path(&rel, ResolveOptions::default()) {
                            guard.insert(norm);
                        }
                    }
                }
            },
            Config::default(),
        )
        .map_err(|e| NtfsGuardError::Io(std::io::Error::other(e.to_string())))?;

        watcher
            .watch(&canon_root, RecursiveMode::Recursive)
            .map_err(|e| NtfsGuardError::Io(std::io::Error::other(e.to_string())))?;

        Ok(Self {
            _watcher: watcher,
            changed,
        })
    }

    pub fn drain_changed_paths(&self) -> Vec<String> {
        let mut guard = self
            .changed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut items: Vec<String> = guard.drain().collect();
        items.sort();
        items
    }
}

fn strip_extended_prefix(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    trimmed.replace('\\', "/")
}

fn relative_under_root(canon_root: &PathBuf, candidate: &Path) -> Option<String> {
    let root_s = strip_extended_prefix(canon_root);
    let cand_s = strip_extended_prefix(candidate);
    let root_cmp = root_s.to_ascii_lowercase();
    let cand_cmp = cand_s.to_ascii_lowercase();
    let prefix = if root_cmp.ends_with('/') {
        root_cmp
    } else {
        format!("{root_cmp}/")
    };
    if !cand_cmp.starts_with(&prefix) {
        return None;
    }
    let rel = &cand_s[prefix.len()..];
    if rel.is_empty() {
        None
    } else {
        Some(rel.to_string())
    }
}
