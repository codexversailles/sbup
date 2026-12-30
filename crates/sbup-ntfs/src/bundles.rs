use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const REPO_OR_BUILD_MARKERS: &[&str] = &[
    "cargo.toml",
    "package.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    "composer.json",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "cmakelists.txt",
    "makefile",
    "tsconfig.json",
    "vite.config.ts",
    "vite.config.js",
    "next.config.js",
    "next.config.mjs",
    "level.dat",
    "pack.mcmeta",
    "modinfo.xml",
    "fabric.mod.json",
    "mods.toml",
    "plugin.yml",
    "workshop.vdf",
    "previewimage.png",
];

const REPO_OR_BUILD_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "vendor",
    "resourcepacks",
    "shaderpacks",
    "datapacks",
    "behavior_packs",
    "resource_packs",
    "apkicon",
];

const APP_COMPANION_EXTS: &[&str] = &[
    "dll", "pak", "pck", "asi", "asar", "vpk", "bsa", "ba2", "esp", "esm", "esl", "bundle",
];

pub fn detect_protected_bundles(rel_paths: &[String]) -> BTreeSet<String> {
    let mut raw_bundles: BTreeSet<String> = BTreeSet::new();
    let mut dir_has_exe: BTreeSet<String> = BTreeSet::new();
    let mut dir_has_companion: BTreeSet<String> = BTreeSet::new();
    let mut top_has_exe: BTreeSet<String> = BTreeSet::new();
    let mut top_has_companion: BTreeSet<String> = BTreeSet::new();
    let mut dir_dll_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut dir_has_mod_meta: BTreeSet<String> = BTreeSet::new();

    for rel in rel_paths {
        let norm = rel.replace('\\', "/");
        let Some((parent, file_name)) = norm.rsplit_once('/') else {
            continue;
        };
        if parent.is_empty() {
            continue;
        }
        let top_seg = parent.split('/').next().unwrap_or(parent).to_string();
        let lower_file = file_name.to_ascii_lowercase();
        let ext = Path::new(&lower_file)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");

        let segments: Vec<&str> = parent.split('/').collect();
        for (idx, seg) in segments.iter().enumerate() {
            let sl = seg.to_ascii_lowercase();
            if (REPO_OR_BUILD_DIRS.contains(&sl.as_str()) || sl.starts_with("_tmp_icon_")) && idx > 0
            {
                raw_bundles.insert(segments[..idx].join("/"));
            }
        }

        if REPO_OR_BUILD_MARKERS.contains(&lower_file.as_str())
            || matches!(ext, "sln" | "csproj" | "vcxproj" | "fsproj" | "xcodeproj")
        {
            raw_bundles.insert(parent.to_string());
        }

        if ext == "exe" || lower_file == "unityplayer.dll" {
            dir_has_exe.insert(parent.to_string());
            top_has_exe.insert(top_seg.clone());
        }
        if ext == "dll" {
            *dir_dll_count.entry(parent.to_string()).or_insert(0) += 1;
        }
        if matches!(ext, "crp" | "xml" | "json" | "cfg" | "ini") {
            dir_has_mod_meta.insert(parent.to_string());
        }
        if APP_COMPANION_EXTS.contains(&ext) {
            dir_has_companion.insert(parent.to_string());
            top_has_companion.insert(top_seg);
        }
    }

    for (d, cnt) in &dir_dll_count {
        if *cnt >= 2 || dir_has_mod_meta.contains(d) {
            raw_bundles.insert(d.clone());
        }
    }

    for d in &dir_has_exe {
        if dir_has_companion.contains(d) {
            raw_bundles.insert(d.clone());
        }
    }
    for t in &top_has_exe {
        if top_has_companion.contains(t) {
            raw_bundles.insert(t.clone());
        }
    }

    let mut minimal_by_lower: BTreeMap<String, String> = BTreeMap::new();
    let sorted: Vec<String> = raw_bundles.into_iter().collect();
    for cand in sorted {
        let cl = cand.to_ascii_lowercase();
        let covered = minimal_by_lower
            .keys()
            .any(|existing| cl == *existing || cl.starts_with(&format!("{existing}/")));
        if !covered {
            minimal_by_lower.insert(cl, cand);
        }
    }
    minimal_by_lower.into_values().collect()
}

pub fn find_enclosing_bundle(rel_path: &str, bundles: &BTreeSet<String>) -> Option<String> {
    if bundles.is_empty() {
        return None;
    }
    let norm = rel_path.replace('\\', "/");
    let lower = norm.to_ascii_lowercase();
    for b in bundles {
        let bl = b.to_ascii_lowercase();
        if lower.starts_with(&format!("{bl}/")) {
            return Some(b.clone());
        }
    }
    None
}
