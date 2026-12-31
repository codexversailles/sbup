use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::{Connection, params};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use sbup_ntfs::{ResolveOptions, validate_relative_path};
use serde::{Deserialize, Serialize};

use crate::RouterError;
use crate::features::{STRUCT_DIM, extract_structural_features};

pub const PERSONAL_HASH_DIM: usize = 16_384;
pub const PERSONAL_TOTAL_DIM: usize = PERSONAL_HASH_DIM + STRUCT_DIM;

pub const DEFAULT_EXCLUDED_TRAIN_FOLDERS: &[&str] = &[
    ".sbup",
    ".sbup_quarantine",
    ".janitor",
    ".janitor_quarantine",
    "review_queue",
    "inbox",
    "unsorted",
    "temp",
    "tmp",
];

fn personal_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]{2,}").unwrap())
}

fn utc_now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

#[derive(Debug, Clone)]
pub struct PersonalTrainingSample {
    pub folder: String,
    pub rel_path: String,
    pub content_hash: String,
    pub text: String,
    pub paragraphs: Vec<String>,
    pub boxes: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct PersonalTrainConfig {
    pub min_docs_per_folder: usize,
    pub max_docs_per_folder: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub l2_lambda: f32,
}

impl Default for PersonalTrainConfig {
    fn default() -> Self {
        Self {
            min_docs_per_folder: 3,
            max_docs_per_folder: 250,
            epochs: 18,
            learning_rate: 0.45,
            l2_lambda: 2e-4,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalTrainReport {
    pub folder_count: usize,
    pub file_count: usize,
    pub folders: Vec<(String, usize)>,
    pub loo_accuracy: f32,
    pub artifact_bytes: u64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalPrediction {
    pub folder: String,
    pub confidence: f32,
    pub margin: f32,
    pub cosine: f32,
    pub from_exact_feedback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersonalRouterMeta {
    schema_version: String,
    hash_dim: usize,
    struct_dim: usize,
    folders: Vec<String>,
    doc_counts: Vec<u32>,
    bias: Vec<f32>,
    #[serde(default)]
    min_cos_floor: Vec<f32>,
    #[serde(default)]
    proto_mean_cos: Vec<f32>,
    temperature: f32,
    struct_mean: Vec<f32>,
    struct_std: Vec<f32>,
    exact_feedback: BTreeMap<String, String>,
    suppressed_feedback: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    folder_descriptions: BTreeMap<String, String>,
    #[serde(default)]
    folder_extensions: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    folder_sample_files: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    folder_semantic_embeddings: BTreeMap<String, Vec<f32>>,
}

#[derive(Debug, Clone)]
struct SparseSample {
    indices: Vec<usize>,
    values: Vec<f32>,
    struct_scaled: [f32; STRUCT_DIM],
    norm_sq: f32,
}

fn hash_feature_bucket(namespace: u8, term: &str) -> (usize, f32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[namespace]);
    hasher.update(term.as_bytes());
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    let h = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let idx = (h as usize) & (PERSONAL_HASH_DIM - 1);
    let sign = if (b[8] & 1) == 0 { 1.0f32 } else { -1.0f32 };
    (idx, sign)
}

fn collect_doc_buckets(rel_path: &str, text: &str) -> HashSet<usize> {
    let mut seen = HashSet::with_capacity(192);
    let words: Vec<String> = personal_word_re()
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    for w in &words {
        seen.insert(hash_feature_bucket(1, w).0);
    }
    if words.len() >= 2 {
        for pair in words.windows(2) {
            seen.insert(hash_feature_bucket(1, &format!("{} {}", pair[0], pair[1])).0);
        }
    }
    let lower_text = text.to_lowercase();
    for token in lower_text.split_whitespace().take(320) {
        let padded: Vec<char> = format!(" {token} ").chars().collect();
        let lp = padded.len();
        for n in 3..=5 {
            if lp >= n {
                for i in 0..=(lp - n) {
                    let s: String = padded[i..i + n].iter().collect();
                    seen.insert(hash_feature_bucket(2, &s).0);
                }
            }
        }
    }
    let file_name = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let fn_words: Vec<String> = personal_word_re()
        .find_iter(file_name)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    for w in &fn_words {
        seen.insert(hash_feature_bucket(3, w).0);
    }
    seen
}

fn add_l2_normalized_hashed(
    target: &mut HashMap<usize, f32>,
    counts: HashMap<String, u32>,
    namespace: u8,
    group_weight: f32,
    idf: &[f32],
) {
    if counts.is_empty() {
        return;
    }
    let mut bucket_vals: HashMap<usize, f32> = HashMap::with_capacity(counts.len());
    for (term, cnt) in counts {
        let tf = 1.0f32 + (cnt as f32).ln();
        let (idx, sign) = hash_feature_bucket(namespace, &term);
        let w_idf = idf.get(idx).copied().unwrap_or(1.0);
        *bucket_vals.entry(idx).or_insert(0.0) += sign * tf * w_idf;
    }
    let norm = bucket_vals
        .values()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    if norm <= 1e-12 {
        return;
    }
    let scale = group_weight / norm;
    for (idx, val) in bucket_vals {
        *target.entry(idx).or_insert(0.0) += val * scale;
    }
}

fn build_sparse_vector(
    rel_path: &str,
    text: &str,
    paragraphs: Option<&[String]>,
    boxes: Option<&[[f32; 4]]>,
    struct_mean: &[f32; STRUCT_DIM],
    struct_std: &[f32; STRUCT_DIM],
    idf: &[f32],
) -> SparseSample {
    let mut merged: HashMap<usize, f32> = HashMap::with_capacity(256);

    let words: Vec<String> = personal_word_re()
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    let mut w_counts: HashMap<String, u32> = HashMap::new();
    for w in &words {
        *w_counts.entry(w.clone()).or_insert(0) += 1;
    }
    if words.len() >= 2 {
        for pair in words.windows(2) {
            *w_counts.entry(format!("{} {}", pair[0], pair[1])).or_insert(0) += 1;
        }
    }
    add_l2_normalized_hashed(&mut merged, w_counts, 1, 1.0, idf);

    let mut c_counts: HashMap<String, u32> = HashMap::new();
    let lower_text = text.to_lowercase();
    for token in lower_text.split_whitespace().take(320) {
        let padded: Vec<char> = format!(" {token} ").chars().collect();
        let lp = padded.len();
        for n in 3..=5 {
            if lp >= n {
                for i in 0..=(lp - n) {
                    let s: String = padded[i..i + n].iter().collect();
                    *c_counts.entry(s).or_insert(0) += 1;
                }
            }
        }
    }
    add_l2_normalized_hashed(&mut merged, c_counts, 2, 0.72, idf);

    let file_name = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut fname_counts: HashMap<String, u32> = HashMap::new();
    let fn_words: Vec<String> = personal_word_re()
        .find_iter(file_name)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    for w in &fn_words {
        *fname_counts.entry(w.clone()).or_insert(0) += 1;
    }
    if fn_words.len() >= 2 {
        for pair in fn_words.windows(2) {
            *fname_counts
                .entry(format!("{} {}", pair[0], pair[1]))
                .or_insert(0) += 1;
        }
    }
    add_l2_normalized_hashed(&mut merged, fname_counts, 3, 0.45, idf);

    if let Some(ext) = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
    {
        if !ext.is_empty() {
            let mut ext_counts = HashMap::new();
            ext_counts.insert(format!("__ext_{ext}"), 1);
            add_l2_normalized_hashed(&mut merged, ext_counts, 4, 0.40, idf);
        }
    }

    let raw_struct = extract_structural_features(text, paragraphs, boxes);
    let mut struct_scaled = [0.0f32; STRUCT_DIM];
    let mut raw_s_norm_sq = 0.0f64;
    for i in 0..STRUCT_DIM {
        let v = ((raw_struct[i] - struct_mean[i]) / struct_std[i]).clamp(-6.0, 6.0);
        struct_scaled[i] = v;
        raw_s_norm_sq += (v as f64) * (v as f64);
    }
    let mut s_norm_sq = 0.0f64;
    if raw_s_norm_sq > 1e-12 {
        let scale = 0.25 / (raw_s_norm_sq.sqrt() as f32);
        for v in &mut struct_scaled {
            *v *= scale;
            s_norm_sq += (*v as f64) * (*v as f64);
        }
    }

    let mut pairs: Vec<(usize, f32)> = merged
        .into_iter()
        .filter(|(_, v)| v.abs() > 1e-8)
        .collect();
    pairs.sort_unstable_by_key(|(k, _)| *k);

    let mut h_norm_sq = 0.0f64;
    for (_, v) in &pairs {
        h_norm_sq += (*v as f64) * (*v as f64);
    }
    let total_norm = (h_norm_sq + s_norm_sq).sqrt().max(1e-12) as f32;

    let mut indices = Vec::with_capacity(pairs.len());
    let mut values = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        indices.push(k);
        values.push(v / total_norm);
    }
    for v in &mut struct_scaled {
        *v /= total_norm;
    }

    SparseSample {
        indices,
        values,
        struct_scaled,
        norm_sq: 1.0,
    }
}

pub fn is_excluded_training_folder(folder: &str) -> bool {
    let trimmed = folder.trim();
    if trimmed.is_empty() || trimmed == "." {
        return true;
    }
    trimmed.split('/').any(|seg| {
        let lower = seg.to_ascii_lowercase();
        DEFAULT_EXCLUDED_TRAIN_FOLDERS.contains(&lower.as_str())
    })
}

pub fn parent_folder_of_rel(rel_path: &str) -> Option<String> {
    let (parent, _) = rel_path.rsplit_once('/')?;
    if parent.is_empty() || is_excluded_training_folder(parent) {
        return None;
    }
    Some(parent.to_string())
}

#[derive(Debug, Clone)]
pub struct PersonalFolderRouter {
    folders: Vec<String>,
    doc_counts: Vec<u32>,
    weights: Vec<f32>,
    prototypes: Vec<f32>,
    idf: Vec<f32>,
    bias: Vec<f32>,
    min_cos_floor: Vec<f32>,
    proto_mean_cos: Vec<f32>,
    temperature: f32,
    struct_mean: [f32; STRUCT_DIM],
    struct_std: [f32; STRUCT_DIM],
    exact_feedback: BTreeMap<String, String>,
    suppressed_feedback: BTreeMap<String, HashSet<String>>,
    folder_descriptions: BTreeMap<String, String>,
    folder_extensions: BTreeMap<String, Vec<String>>,
    folder_sample_files: BTreeMap<String, Vec<String>>,
    folder_semantic_embeddings: BTreeMap<String, Vec<f32>>,
}

impl PersonalFolderRouter {
    pub fn empty() -> Self {
        Self {
            folders: Vec::new(),
            doc_counts: Vec::new(),
            weights: Vec::new(),
            prototypes: Vec::new(),
            idf: vec![1.0; PERSONAL_HASH_DIM],
            bias: Vec::new(),
            min_cos_floor: Vec::new(),
            proto_mean_cos: Vec::new(),
            temperature: 1.0,
            struct_mean: [0.0; STRUCT_DIM],
            struct_std: [1.0; STRUCT_DIM],
            exact_feedback: BTreeMap::new(),
            suppressed_feedback: BTreeMap::new(),
            folder_descriptions: BTreeMap::new(),
            folder_extensions: BTreeMap::new(),
            folder_sample_files: BTreeMap::new(),
            folder_semantic_embeddings: BTreeMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.folders.is_empty() && self.exact_feedback.is_empty()
    }

    pub fn folders(&self) -> &[String] {
        &self.folders
    }

    pub fn has_semantic_profiles(&self) -> bool {
        !self.folder_semantic_embeddings.is_empty() || !self.folder_descriptions.is_empty()
    }

    pub fn folder_description(&self, folder: &str) -> Option<&str> {
        self.folder_descriptions.get(folder).map(String::as_str)
    }

    pub fn taught_folder_profiles(&self) -> Vec<(String, String, usize, Vec<String>, Vec<String>)> {
        self.folders
            .iter()
            .enumerate()
            .map(|(idx, folder)| {
                let desc = self
                    .folder_descriptions
                    .get(folder)
                    .cloned()
                    .unwrap_or_default();
                let cnt = self.doc_counts.get(idx).copied().unwrap_or(0) as usize;
                let exts = self
                    .folder_extensions
                    .get(folder)
                    .cloned()
                    .unwrap_or_default();
                let samples = self
                    .folder_sample_files
                    .get(folder)
                    .cloned()
                    .unwrap_or_default();
                (folder.clone(), desc, cnt, exts, samples)
            })
            .collect()
    }

    fn dot_row(matrix: &[f32], row: usize, x: &SparseSample) -> f32 {
        let base = row * PERSONAL_TOTAL_DIM;
        let mut acc = 0.0f64;
        for (&idx, &val) in x.indices.iter().zip(x.values.iter()) {
            acc += (matrix[base + idx] as f64) * (val as f64);
        }
        let s_base = base + PERSONAL_HASH_DIM;
        for i in 0..STRUCT_DIM {
            acc += (matrix[s_base + i] as f64) * (x.struct_scaled[i] as f64);
        }
        acc as f32
    }

    fn add_scaled_row(matrix: &mut [f32], row: usize, x: &SparseSample, scale: f32) {
        let base = row * PERSONAL_TOTAL_DIM;
        for (&idx, &val) in x.indices.iter().zip(x.values.iter()) {
            matrix[base + idx] += scale * val;
        }
        let s_base = base + PERSONAL_HASH_DIM;
        for i in 0..STRUCT_DIM {
            matrix[s_base + i] += scale * x.struct_scaled[i];
        }
    }

    fn row_l2_norm(matrix: &[f32], row: usize) -> f32 {
        let base = row * PERSONAL_TOTAL_DIM;
        let slice = &matrix[base..base + PERSONAL_TOTAL_DIM];
        slice
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt() as f32
    }

    fn normalize_row(matrix: &mut [f32], row: usize) {
        let norm = Self::row_l2_norm(matrix, row);
        if norm > 1e-12 {
            let base = row * PERSONAL_TOTAL_DIM;
            for v in &mut matrix[base..base + PERSONAL_TOTAL_DIM] {
                *v /= norm;
            }
        }
    }

    pub fn train_from_samples(
        samples: &[PersonalTrainingSample],
        config: &PersonalTrainConfig,
    ) -> Result<(Self, PersonalTrainReport), RouterError> {
        Self::train_from_samples_with_background(samples, &[], config)
    }

    pub fn train_from_samples_with_background(
        samples: &[PersonalTrainingSample],
        background_docs: &[PersonalTrainingSample],
        config: &PersonalTrainConfig,
    ) -> Result<(Self, PersonalTrainReport), RouterError> {
        let t0 = Instant::now();
        let mut grouped: BTreeMap<String, Vec<&PersonalTrainingSample>> = BTreeMap::new();
        for s in samples {
            if is_excluded_training_folder(&s.folder) {
                continue;
            }
            if validate_relative_path(&s.folder, ResolveOptions::default()).is_err() {
                continue;
            }
            grouped.entry(s.folder.clone()).or_default().push(s);
        }

        let mut kept_folders: Vec<String> = Vec::new();
        let mut kept_counts: Vec<u32> = Vec::new();
        let mut flat_samples: Vec<(usize, &PersonalTrainingSample)> = Vec::new();

        for (folder, mut docs) in grouped {
            if docs.len() < config.min_docs_per_folder {
                continue;
            }
            docs.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
            if docs.len() > config.max_docs_per_folder {
                let stride = docs.len() as f64 / config.max_docs_per_folder as f64;
                let mut sub = Vec::with_capacity(config.max_docs_per_folder);
                for i in 0..config.max_docs_per_folder {
                    let pick = ((i as f64) * stride) as usize;
                    sub.push(docs[pick.min(docs.len() - 1)]);
                }
                docs = sub;
            }
            let cls_id = kept_folders.len();
            kept_folders.push(folder);
            kept_counts.push(docs.len() as u32);
            for d in docs {
                flat_samples.push((cls_id, d));
            }
        }

        if kept_folders.is_empty() {
            return Err(RouterError::InsufficientTrainingFolders(
                config.min_docs_per_folder,
            ));
        }

        let n_docs = flat_samples.len();
        let k = kept_folders.len();

        let mut df = vec![0u32; PERSONAL_HASH_DIM];
        let total_idf_docs = (n_docs + background_docs.len()).max(1);
        for (_, d) in &flat_samples {
            for b in collect_doc_buckets(&d.rel_path, &d.text) {
                df[b] = df[b].saturating_add(1);
            }
        }
        for d in background_docs {
            for b in collect_doc_buckets(&d.rel_path, &d.text) {
                df[b] = df[b].saturating_add(1);
            }
        }
        let idf: Vec<f32> = df
            .into_iter()
            .map(|cnt| {
                let ratio = (1.0 + total_idf_docs as f64) / (1.0 + cnt as f64);
                (ratio.ln() + 1.0) as f32
            })
            .collect();

        let mut raw_structs = Vec::with_capacity(n_docs);
        for (_, d) in &flat_samples {
            let p_opt = if d.paragraphs.is_empty() {
                None
            } else {
                Some(d.paragraphs.as_slice())
            };
            let b_opt = if d.boxes.is_empty() {
                None
            } else {
                Some(d.boxes.as_slice())
            };
            raw_structs.push(extract_structural_features(&d.text, p_opt, b_opt));
        }

        let mut struct_mean = [0.0f32; STRUCT_DIM];
        let mut struct_std = [1.0f32; STRUCT_DIM];
        for i in 0..STRUCT_DIM {
            let mean =
                raw_structs.iter().map(|r| r[i] as f64).sum::<f64>() / (n_docs.max(1) as f64);
            let var = raw_structs
                .iter()
                .map(|r| {
                    let d = r[i] as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / (n_docs.max(1) as f64);
            let sd = var.sqrt();
            struct_mean[i] = mean as f32;
            struct_std[i] = if sd > 1e-6 { sd as f32 } else { 1.0 };
        }

        let mut vecs: Vec<(usize, SparseSample)> = Vec::with_capacity(n_docs);
        for &(cls_id, d) in &flat_samples {
            let p_opt = if d.paragraphs.is_empty() {
                None
            } else {
                Some(d.paragraphs.as_slice())
            };
            let b_opt = if d.boxes.is_empty() {
                None
            } else {
                Some(d.boxes.as_slice())
            };
            vecs.push((
                cls_id,
                build_sparse_vector(
                    &d.rel_path,
                    &d.text,
                    p_opt,
                    b_opt,
                    &struct_mean,
                    &struct_std,
                    &idf,
                ),
            ));
        }

        let mut prototypes = vec![0.0f32; k * PERSONAL_TOTAL_DIM];
        for (cls_id, x) in &vecs {
            Self::add_scaled_row(&mut prototypes, *cls_id, x, 1.0);
        }
        let proto_sums = prototypes.clone();
        for c in 0..k {
            Self::normalize_row(&mut prototypes, c);
        }

        let mut cls_loo_sims: Vec<Vec<f32>> = vec![Vec::new(); k];
        let mut loo_correct = 0usize;
        for (cls_id, x) in &vecs {
            let base = *cls_id * PERSONAL_TOTAL_DIM;
            let mut sum_sq = 0.0f64;
            for v in &proto_sums[base..base + PERSONAL_TOTAL_DIM] {
                sum_sq += (*v as f64) * (*v as f64);
            }
            let mut raw_dot = 0.0f64;
            for (&idx, &val) in x.indices.iter().zip(x.values.iter()) {
                raw_dot += (proto_sums[base + idx] as f64) * (val as f64);
            }
            let sb = base + PERSONAL_HASH_DIM;
            for i in 0..STRUCT_DIM {
                raw_dot += (proto_sums[sb + i] as f64) * (x.struct_scaled[i] as f64);
            }
            let self_loo = if kept_counts[*cls_id] > 1 {
                let dot = raw_dot - x.norm_sq as f64;
                let norm_sq = (sum_sq - 2.0 * raw_dot + x.norm_sq as f64).max(1e-12);
                (dot / norm_sq.sqrt()) as f32
            } else {
                0.5
            };
            cls_loo_sims[*cls_id].push(self_loo);

            if k >= 2 {
                let mut best_c = *cls_id;
                let mut best_sim = self_loo;
                for c in 0..k {
                    if c == *cls_id {
                        continue;
                    }
                    let sim = Self::dot_row(&prototypes, c, x);
                    if sim > best_sim {
                        best_sim = sim;
                        best_c = c;
                    }
                }
                if best_c == *cls_id {
                    loo_correct += 1;
                }
            } else {
                loo_correct += 1;
            }
        }

        let mut min_cos_floor = vec![0.32f32; k];
        let mut proto_mean_cos = vec![0.55f32; k];
        for c in 0..k {
            let sims = &cls_loo_sims[c];
            if !sims.is_empty() {
                let mu = sims.iter().copied().sum::<f32>() / (sims.len() as f32);
                let var = sims
                    .iter()
                    .map(|&v| {
                        let d = v - mu;
                        d * d
                    })
                    .sum::<f32>()
                    / (sims.len() as f32);
                let sd = var.sqrt();
                proto_mean_cos[c] = mu.clamp(0.35, 0.95);
                if sims.len() <= 3 {
                    min_cos_floor[c] = (mu - 1.5 * sd.max(0.08)).clamp(0.28, 0.38);
                } else {
                    min_cos_floor[c] = (mu - 1.5 * sd).clamp(0.30, 0.44);
                }
            }
        }

        let mut weights = vec![0.0f32; k * PERSONAL_TOTAL_DIM];
        let mut bias = vec![-1.35f32; k];
        for c in 0..k {
            let base = c * PERSONAL_TOTAL_DIM;
            for i in 0..PERSONAL_TOTAL_DIM {
                weights[base + i] = prototypes[base + i] * 5.0;
            }
        }

        if k >= 2 {
            let mut order: Vec<usize> = (0..n_docs).collect();
            let mut step = 0usize;
            for ep in 0..config.epochs {
                let mut rng_state = 0x9E37_79B9_7F4A_7C15u64
                    ^ (ep as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                for i in (1..order.len()).rev() {
                    rng_state ^= rng_state >> 12;
                    rng_state ^= rng_state << 25;
                    rng_state ^= rng_state >> 27;
                    let j = (rng_state.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % (i + 1);
                    order.swap(i, j);
                }
                let lr = config.learning_rate / (1.0 + 0.12 * ep as f32);
                for &idx in &order {
                    step += 1;
                    let (y, ref x) = vecs[idx];
                    for c in 0..k {
                        let score = (Self::dot_row(&weights, c, x) + bias[c]).clamp(-15.0, 15.0);
                        let p = 1.0f32 / (1.0 + (-score).exp());
                        let is_pos = c == y;
                        let target = if is_pos { 1.0f32 } else { 0.0f32 };
                        let cls_w = if is_pos {
                            (n_docs as f32) / (2.0 * (kept_counts[c].max(1) as f32))
                        } else {
                            let neg_cnt = n_docs.saturating_sub(kept_counts[c] as usize).max(1);
                            (n_docs as f32) / (2.0 * (neg_cnt as f32))
                        };
                        let grad = (p - target) * cls_w.min(4.0);
                        if grad.abs() > 1e-6 {
                            Self::add_scaled_row(&mut weights, c, x, -lr * grad);
                            bias[c] = (bias[c] - lr * 0.12 * grad).clamp(-2.4, -0.35);
                        }
                    }
                    if step % 64 == 0 {
                        let decay = (1.0 - lr * config.l2_lambda * 64.0).clamp(0.85, 1.0);
                        for w in &mut weights {
                            *w *= decay;
                        }
                    }
                }
            }
        }

        let router = Self {
            folders: kept_folders.clone(),
            doc_counts: kept_counts.clone(),
            weights,
            prototypes,
            idf,
            bias,
            min_cos_floor,
            proto_mean_cos,
            temperature: 1.0,
            struct_mean,
            struct_std,
            exact_feedback: BTreeMap::new(),
            suppressed_feedback: BTreeMap::new(),
            folder_descriptions: BTreeMap::new(),
            folder_extensions: BTreeMap::new(),
            folder_sample_files: BTreeMap::new(),
            folder_semantic_embeddings: BTreeMap::new(),
        };

        let folder_summary: Vec<(String, usize)> = kept_folders
            .into_iter()
            .zip(kept_counts.into_iter().map(|c| c as usize))
            .collect();
        let report = PersonalTrainReport {
            folder_count: folder_summary.len(),
            file_count: n_docs,
            folders: folder_summary,
            loo_accuracy: if n_docs > 0 {
                loo_correct as f32 / n_docs as f32
            } else {
                0.0
            },
            artifact_bytes: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        Ok((router, report))
    }

    pub fn predict(
        &self,
        rel_path: &str,
        content_hash: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
    ) -> Option<PersonalPrediction> {
        self.predict_with_semantic(rel_path, content_hash, text, paragraphs, boxes, None)
    }

    pub fn predict_with_semantic(
        &self,
        rel_path: &str,
        content_hash: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
        file_embedding: Option<&[f32]>,
    ) -> Option<PersonalPrediction> {
        let suppressed = self.suppressed_feedback.get(content_hash);
        if !content_hash.is_empty() {
            if let Some(exact_folder) = self.exact_feedback.get(content_hash) {
                let is_suppressed = suppressed.map(|s| s.contains(exact_folder)).unwrap_or(false);
                if !is_suppressed {
                    return Some(PersonalPrediction {
                        folder: exact_folder.clone(),
                        confidence: 0.99,
                        margin: 5.0,
                        cosine: 1.0,
                        from_exact_feedback: true,
                    });
                }
            }
        }

        let k = self.folders.len();
        if k == 0 {
            return None;
        }
        let x = build_sparse_vector(
            rel_path,
            text,
            paragraphs,
            boxes,
            &self.struct_mean,
            &self.struct_std,
            &self.idf,
        );

        let mut best_idx: Option<usize> = None;
        let mut best_conf = -1.0f32;
        let mut best_score = f32::NEG_INFINITY;
        let mut second_score = f32::NEG_INFINITY;
        let mut best_cos = 0.0f32;

        for c in 0..k {
            if suppressed
                .map(|s| s.contains(&self.folders[c]))
                .unwrap_or(false)
            {
                continue;
            }
            let cos = Self::dot_row(&self.prototypes, c, &x);
            let floor = self.min_cos_floor.get(c).copied().unwrap_or(0.32);
            let mean_c = self.proto_mean_cos.get(c).copied().unwrap_or(0.55);
            let score = Self::dot_row(&self.weights, c, &x) + self.bias[c];
            if score > best_score {
                second_score = best_score;
                best_score = score;
            } else if score > second_score {
                second_score = score;
            }

            if cos < floor {
                continue;
            }
            let sig = 1.0f32 / (1.0 + (-score / self.temperature.max(0.1)).exp());
            let radial = ((cos - floor) / (mean_c - floor).max(0.12)).clamp(0.0, 1.0);
            let open_conf = (sig * (0.82 + 0.18 * radial)).clamp(0.0, 0.99);
            if open_conf > best_conf {
                best_conf = open_conf;
                best_idx = Some(c);
                best_cos = cos;
            }
        }

        let lexical_pred = best_idx.map(|winner| {
            let margin = if second_score.is_finite() {
                best_score - second_score
            } else {
                best_score
            };
            PersonalPrediction {
                folder: self.folders[winner].clone(),
                confidence: best_conf,
                margin,
                cosine: best_cos,
                from_exact_feedback: false,
            }
        });

        let mut semantic_pred: Option<PersonalPrediction> = None;
        if let Some(emb) = file_embedding {
            if !emb.is_empty() && !self.folder_semantic_embeddings.is_empty() {
                let file_ext = Path::new(rel_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                let mut hay_tokens: HashSet<String> = HashSet::new();
                for m in personal_word_re().find_iter(rel_path) {
                    hay_tokens.insert(m.as_str().to_ascii_lowercase());
                }
                for m in personal_word_re().find_iter(text).take(120) {
                    hay_tokens.insert(m.as_str().to_ascii_lowercase());
                }

                let mut sem_best: Option<(String, f32, f32)> = None;
                let mut sem_second = 0.0f32;
                for folder in &self.folders {
                    if suppressed.map(|s| s.contains(folder)).unwrap_or(false) {
                        continue;
                    }
                    let Some(centroid) = self.folder_semantic_embeddings.get(folder) else {
                        continue;
                    };
                    if centroid.len() != emb.len() {
                        continue;
                    }
                    let dot: f32 = emb
                        .iter()
                        .zip(centroid.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let ext_match = !file_ext.is_empty()
                        && self
                            .folder_extensions
                            .get(folder)
                            .map(|exts| exts.iter().any(|e| e == &file_ext))
                            .unwrap_or(false);
                    let desc_overlap = self
                        .folder_descriptions
                        .get(folder)
                        .map(|d| {
                            let d_words: Vec<String> = personal_word_re()
                                .find_iter(d)
                                .map(|m| m.as_str().to_ascii_lowercase())
                                .filter(|w| w.len() >= 3)
                                .collect();
                            if d_words.is_empty() {
                                0.0f32
                            } else {
                                let hits = d_words.iter().filter(|w| hay_tokens.contains(*w)).count();
                                (hits as f32 / d_words.len().min(6) as f32).min(1.0)
                            }
                        })
                        .unwrap_or(0.0);
                    let combined = dot
                        + if ext_match { 0.07 } else { 0.0 }
                        + (desc_overlap * 0.10);
                    let passes_floor =
                        dot >= 0.45 || (dot >= 0.36 && (ext_match || desc_overlap >= 0.33));
                    if !passes_floor {
                        continue;
                    }
                    let conf = (0.58 + (combined - 0.42).max(0.0) * 1.15).clamp(0.58, 0.96);
                    match &sem_best {
                        Some((_, b_comb, _)) if combined <= *b_comb => {
                            if combined > sem_second {
                                sem_second = combined;
                            }
                        }
                        Some((_, b_comb, _)) => {
                            sem_second = *b_comb;
                            sem_best = Some((folder.clone(), combined, conf));
                        }
                        None => {
                            sem_best = Some((folder.clone(), combined, conf));
                        }
                    }
                }
                if let Some((folder, combined, conf)) = sem_best {
                    semantic_pred = Some(PersonalPrediction {
                        folder,
                        confidence: conf,
                        margin: (combined - sem_second).max(0.0),
                        cosine: combined.min(1.0),
                        from_exact_feedback: false,
                    });
                }
            }
        }

        match (lexical_pred, semantic_pred) {
            (Some(lp), Some(sp)) => {
                if lp.folder == sp.folder {
                    Some(PersonalPrediction {
                        folder: lp.folder,
                        confidence: lp.confidence.max(sp.confidence).min(0.98),
                        margin: lp.margin.max(sp.margin),
                        cosine: lp.cosine.max(sp.cosine),
                        from_exact_feedback: false,
                    })
                } else if sp.confidence >= lp.confidence + 0.04 {
                    Some(sp)
                } else {
                    Some(lp)
                }
            }
            (Some(lp), None) => Some(lp),
            (None, Some(sp)) => Some(sp),
            (None, None) => None,
        }
    }

    pub fn teach_folder_profile(
        &mut self,
        folder: &str,
        description: &str,
        samples: &[PersonalTrainingSample],
        extensions: Vec<String>,
        sample_files: Vec<String>,
        semantic_centroid: Option<Vec<f32>>,
    ) -> Result<f64, RouterError> {
        let t0 = Instant::now();
        let norm_folder = validate_relative_path(folder, ResolveOptions::default())?;
        let clean_desc = description.trim().to_string();

        let idx = if let Some(pos) = self.folders.iter().position(|f| f == &norm_folder) {
            let base = pos * PERSONAL_TOTAL_DIM;
            for v in &mut self.weights[base..base + PERSONAL_TOTAL_DIM] {
                *v = 0.0;
            }
            for v in &mut self.prototypes[base..base + PERSONAL_TOTAL_DIM] {
                *v = 0.0;
            }
            self.doc_counts[pos] = 0;
            pos
        } else {
            let new_idx = self.folders.len();
            self.folders.push(norm_folder.clone());
            self.doc_counts.push(0);
            self.weights
                .extend(std::iter::repeat(0.0f32).take(PERSONAL_TOTAL_DIM));
            self.prototypes
                .extend(std::iter::repeat(0.0f32).take(PERSONAL_TOTAL_DIM));
            self.bias.push(-1.35);
            self.min_cos_floor.push(0.30);
            self.proto_mean_cos.push(0.62);
            new_idx
        };

        let mut vecs: Vec<SparseSample> = Vec::with_capacity(samples.len() + 1);
        let desc_blob = format!(
            "{} {} {} {}",
            norm_folder,
            clean_desc,
            extensions.join(" "),
            sample_files.join(" ")
        );
        if !desc_blob.trim().is_empty() {
            vecs.push(build_sparse_vector(
                &norm_folder,
                &desc_blob,
                None,
                None,
                &self.struct_mean,
                &self.struct_std,
                &self.idf,
            ));
        }
        for s in samples {
            let augmented = if clean_desc.is_empty() {
                s.text.clone()
            } else {
                format!("{clean_desc}\n{}", s.text)
            };
            let p_opt = (!s.paragraphs.is_empty()).then_some(s.paragraphs.as_slice());
            let b_opt = (!s.boxes.is_empty()).then_some(s.boxes.as_slice());
            vecs.push(build_sparse_vector(
                &s.rel_path,
                &augmented,
                p_opt,
                b_opt,
                &self.struct_mean,
                &self.struct_std,
                &self.idf,
            ));
        }

        for (i, x) in vecs.iter().enumerate() {
            let w = if i == 0 && !clean_desc.is_empty() {
                1.5
            } else {
                1.0
            };
            Self::add_scaled_row(&mut self.prototypes, idx, x, w);
        }
        Self::normalize_row(&mut self.prototypes, idx);

        let base = idx * PERSONAL_TOTAL_DIM;
        let existing_others = self.folders.len().saturating_sub(1);
        if existing_others > 0 {
            let mut mean_other = vec![0.0f32; PERSONAL_TOTAL_DIM];
            for c in 0..self.folders.len() {
                if c == idx {
                    continue;
                }
                let c_base = c * PERSONAL_TOTAL_DIM;
                for i in 0..PERSONAL_TOTAL_DIM {
                    mean_other[i] += self.prototypes[c_base + i];
                }
            }
            let inv = -0.40 * 5.2 / (existing_others as f32);
            for i in 0..PERSONAL_TOTAL_DIM {
                self.weights[base + i] = mean_other[i] * inv + self.prototypes[base + i] * 5.2;
            }
        } else {
            for i in 0..PERSONAL_TOTAL_DIM {
                self.weights[base + i] = self.prototypes[base + i] * 5.2;
            }
        }

        self.doc_counts[idx] = samples.len().max(1) as u32;
        self.bias[idx] = -1.35;
        self.min_cos_floor[idx] = 0.28;
        self.proto_mean_cos[idx] = 0.62;

        self.folder_descriptions
            .insert(norm_folder.clone(), clean_desc);
        self.folder_extensions
            .insert(norm_folder.clone(), extensions);
        self.folder_sample_files
            .insert(norm_folder.clone(), sample_files);
        if let Some(centroid) = semantic_centroid {
            if !centroid.is_empty() {
                self.folder_semantic_embeddings
                    .insert(norm_folder, centroid);
            }
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn forget_folder(&mut self, folder: &str) -> bool {
        let norm = folder.trim().replace('\\', "/").trim_matches('/').to_string();
        let mut removed = false;
        if let Some(idx) = self.folders.iter().position(|f| f == &norm) {
            self.folders.remove(idx);
            self.doc_counts.remove(idx);
            self.bias.remove(idx);
            self.min_cos_floor.remove(idx);
            self.proto_mean_cos.remove(idx);
            let start = idx * PERSONAL_TOTAL_DIM;
            let end = start + PERSONAL_TOTAL_DIM;
            self.weights.drain(start..end);
            self.prototypes.drain(start..end);
            removed = true;
        }
        if self.folder_descriptions.remove(&norm).is_some() {
            removed = true;
        }
        if self.folder_extensions.remove(&norm).is_some() {
            removed = true;
        }
        if self.folder_sample_files.remove(&norm).is_some() {
            removed = true;
        }
        if self.folder_semantic_embeddings.remove(&norm).is_some() {
            removed = true;
        }
        self.exact_feedback.retain(|_, v| v != &norm);
        removed
    }

    pub fn apply_feedback_update(
        &mut self,
        rel_path: &str,
        content_hash: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
        predicted_folder: &str,
        chosen_folder: &str,
        source: &str,
    ) -> Result<f64, RouterError> {
        let t0 = Instant::now();
        let x = build_sparse_vector(
            rel_path,
            text,
            paragraphs,
            boxes,
            &self.struct_mean,
            &self.struct_std,
            &self.idf,
        );

        if source == "undo_revert" {
            if !content_hash.is_empty() && !predicted_folder.is_empty() {
                self.suppressed_feedback
                    .entry(content_hash.to_string())
                    .or_default()
                    .insert(predicted_folder.to_string());
                if self.exact_feedback.get(content_hash).map(String::as_str)
                    == Some(predicted_folder)
                {
                    self.exact_feedback.remove(content_hash);
                }
            }
            if let Some(pred_idx) = self.folders.iter().position(|f| f == predicted_folder) {
                Self::add_scaled_row(&mut self.weights, pred_idx, &x, -2.5);
                self.bias[pred_idx] = (self.bias[pred_idx] - 0.4).clamp(-5.0, -0.35);
            }
            return Ok(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let norm_chosen = validate_relative_path(chosen_folder, ResolveOptions::default())?;
        if !content_hash.is_empty() {
            self.exact_feedback
                .insert(content_hash.to_string(), norm_chosen.clone());
            if let Some(set) = self.suppressed_feedback.get_mut(content_hash) {
                set.remove(&norm_chosen);
            }
        }

        let chosen_idx = if let Some(idx) = self.folders.iter().position(|f| f == &norm_chosen) {
            idx
        } else {
            let new_idx = self.folders.len();
            self.folders.push(norm_chosen.clone());
            self.doc_counts.push(0);
            self.weights
                .extend(std::iter::repeat(0.0f32).take(PERSONAL_TOTAL_DIM));
            self.prototypes
                .extend(std::iter::repeat(0.0f32).take(PERSONAL_TOTAL_DIM));
            self.bias.push(-1.5);
            self.min_cos_floor.push(0.34);
            self.proto_mean_cos.push(0.65);
            new_idx
        };

        let prev_cnt = self.doc_counts[chosen_idx];
        let base = chosen_idx * PERSONAL_TOTAL_DIM;
        if prev_cnt == 0 {
            Self::add_scaled_row(&mut self.prototypes, chosen_idx, &x, 1.0);
            Self::normalize_row(&mut self.prototypes, chosen_idx);
            let existing_others = self.folders.len().saturating_sub(1);
            if existing_others > 0 {
                let mut mean_proto = vec![0.0f32; PERSONAL_TOTAL_DIM];
                for c in 0..self.folders.len() {
                    if c == chosen_idx {
                        continue;
                    }
                    let c_base = c * PERSONAL_TOTAL_DIM;
                    for i in 0..PERSONAL_TOTAL_DIM {
                        mean_proto[i] += self.prototypes[c_base + i];
                    }
                }
                let inv = -0.45 * 5.5 / (existing_others as f32);
                for i in 0..PERSONAL_TOTAL_DIM {
                    self.weights[base + i] = mean_proto[i] * inv;
                }
            }
            Self::add_scaled_row(&mut self.weights, chosen_idx, &x, 5.5);
            self.bias[chosen_idx] = -1.5;
            self.min_cos_floor[chosen_idx] = 0.34;
            self.proto_mean_cos[chosen_idx] = 0.65;
            self.doc_counts[chosen_idx] = 1;
        } else {
            let old_w = prev_cnt as f32;
            let new_w = old_w + 1.0;
            for v in &mut self.prototypes[base..base + PERSONAL_TOTAL_DIM] {
                *v *= old_w / new_w;
            }
            Self::add_scaled_row(&mut self.prototypes, chosen_idx, &x, 1.0 / new_w);
            Self::normalize_row(&mut self.prototypes, chosen_idx);
            self.doc_counts[chosen_idx] = prev_cnt.saturating_add(1);

            let s_chosen = Self::dot_row(&self.weights, chosen_idx, &x) + self.bias[chosen_idx];
            let loss = (2.8 - s_chosen).max(0.0);
            let tau = (loss / (2.0 * x.norm_sq + 0.5)).clamp(0.6, 3.5);
            Self::add_scaled_row(&mut self.weights, chosen_idx, &x, tau);
            self.bias[chosen_idx] = (self.bias[chosen_idx] + 0.10 * tau).clamp(-4.0, -0.35);
        }

        if let Some(pred_idx) = self.folders.iter().position(|f| f == predicted_folder) {
            if pred_idx != chosen_idx {
                Self::add_scaled_row(&mut self.weights, pred_idx, &x, -1.6);
            }
        }

        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn save_artifacts(&self, dir: &Path) -> Result<u64, RouterError> {
        fs::create_dir_all(dir)?;
        let st_path = dir.join("personal_router.safetensors");
        let meta_path = dir.join("personal_router_meta.json");
        let k = self.folders.len();

        let w_bytes: Vec<u8> = self
            .weights
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let p_bytes: Vec<u8> = self
            .prototypes
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let idf_bytes: Vec<u8> = self.idf.iter().flat_map(|f| f.to_le_bytes()).collect();

        let tensors = vec![
            (
                "weights",
                TensorView::new(Dtype::F32, vec![k, PERSONAL_TOTAL_DIM], &w_bytes)
                    .map_err(|e| RouterError::ModelFormat(e.to_string()))?,
            ),
            (
                "prototypes",
                TensorView::new(Dtype::F32, vec![k, PERSONAL_TOTAL_DIM], &p_bytes)
                    .map_err(|e| RouterError::ModelFormat(e.to_string()))?,
            ),
            (
                "idf",
                TensorView::new(Dtype::F32, vec![PERSONAL_HASH_DIM], &idf_bytes)
                    .map_err(|e| RouterError::ModelFormat(e.to_string()))?,
            ),
        ];

        let st_tmp = dir.join("personal_router.safetensors.tmp");
        let raw_st = safetensors::serialize(tensors, &None)
            .map_err(|e| RouterError::ModelFormat(e.to_string()))?;
        fs::write(&st_tmp, &raw_st)?;
        fs::rename(&st_tmp, &st_path)?;

        let suppressed_vec: BTreeMap<String, Vec<String>> = self
            .suppressed_feedback
            .iter()
            .map(|(k, v)| {
                let mut list: Vec<String> = v.iter().cloned().collect();
                list.sort();
                (k.clone(), list)
            })
            .collect();
        let meta = PersonalRouterMeta {
            schema_version: "2.1.0".to_string(),
            hash_dim: PERSONAL_HASH_DIM,
            struct_dim: STRUCT_DIM,
            folders: self.folders.clone(),
            doc_counts: self.doc_counts.clone(),
            bias: self.bias.clone(),
            min_cos_floor: self.min_cos_floor.clone(),
            proto_mean_cos: self.proto_mean_cos.clone(),
            temperature: self.temperature,
            struct_mean: self.struct_mean.to_vec(),
            struct_std: self.struct_std.to_vec(),
            exact_feedback: self.exact_feedback.clone(),
            suppressed_feedback: suppressed_vec,
            folder_descriptions: self.folder_descriptions.clone(),
            folder_extensions: self.folder_extensions.clone(),
            folder_sample_files: self.folder_sample_files.clone(),
            folder_semantic_embeddings: self.folder_semantic_embeddings.clone(),
        };
        let meta_tmp = dir.join("personal_router_meta.json.tmp");
        let meta_bytes = serde_json::to_vec(&meta)?;
        fs::write(&meta_tmp, &meta_bytes)?;
        fs::rename(&meta_tmp, &meta_path)?;

        Ok((raw_st.len() + meta_bytes.len()) as u64)
    }

    pub fn load_artifacts(dir: &Path) -> Result<Option<Self>, RouterError> {
        let st_path = dir.join("personal_router.safetensors");
        let meta_path = dir.join("personal_router_meta.json");
        if !st_path.is_file() || !meta_path.is_file() {
            return Ok(None);
        }
        let meta: PersonalRouterMeta = serde_json::from_slice(&fs::read(&meta_path)?)?;
        if meta.hash_dim != PERSONAL_HASH_DIM || meta.struct_dim != STRUCT_DIM {
            return Err(RouterError::ModelFormat(
                "personal router dimension mismatch".to_string(),
            ));
        }
        let raw_st = fs::read(&st_path)?;
        let st = SafeTensors::deserialize(&raw_st)
            .map_err(|e| RouterError::ModelFormat(e.to_string()))?;
        let weights = bytes_to_f32_vec(
            st.tensor("weights")
                .map_err(|e| RouterError::ModelFormat(e.to_string()))?
                .data(),
        );
        let prototypes = bytes_to_f32_vec(
            st.tensor("prototypes")
                .map_err(|e| RouterError::ModelFormat(e.to_string()))?
                .data(),
        );
        let idf = match st.tensor("idf") {
            Ok(v) => {
                let arr = bytes_to_f32_vec(v.data());
                if arr.len() == PERSONAL_HASH_DIM {
                    arr
                } else {
                    vec![1.0; PERSONAL_HASH_DIM]
                }
            }
            Err(_) => vec![1.0; PERSONAL_HASH_DIM],
        };
        let expected_len = meta.folders.len() * PERSONAL_TOTAL_DIM;
        if weights.len() != expected_len || prototypes.len() != expected_len {
            return Err(RouterError::ModelFormat(
                "personal router weight shape mismatch".to_string(),
            ));
        }

        let mut struct_mean = [0.0f32; STRUCT_DIM];
        let mut struct_std = [1.0f32; STRUCT_DIM];
        if meta.struct_mean.len() == STRUCT_DIM {
            struct_mean.copy_from_slice(&meta.struct_mean);
        }
        if meta.struct_std.len() == STRUCT_DIM {
            struct_std.copy_from_slice(&meta.struct_std);
        }

        let k = meta.folders.len();
        let min_cos_floor = if meta.min_cos_floor.len() == k {
            meta.min_cos_floor
        } else {
            vec![0.32; k]
        };
        let proto_mean_cos = if meta.proto_mean_cos.len() == k {
            meta.proto_mean_cos
        } else {
            vec![0.55; k]
        };

        let suppressed_feedback: BTreeMap<String, HashSet<String>> = meta
            .suppressed_feedback
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();

        Ok(Some(Self {
            folders: meta.folders,
            doc_counts: meta.doc_counts,
            weights,
            prototypes,
            idf,
            bias: meta.bias,
            min_cos_floor,
            proto_mean_cos,
            temperature: meta.temperature,
            struct_mean,
            struct_std,
            exact_feedback: meta.exact_feedback,
            suppressed_feedback,
            folder_descriptions: meta.folder_descriptions,
            folder_extensions: meta.folder_extensions,
            folder_sample_files: meta.folder_sample_files,
            folder_semantic_embeddings: meta.folder_semantic_embeddings,
        }))
    }
}

fn bytes_to_f32_vec(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn insert_routing_feedback_row(
    db_path: &Path,
    rel_path: &str,
    content_hash: &str,
    predicted_folder: &str,
    chosen_folder: &str,
    source: &str,
) -> Result<(), RouterError> {
    let conn = Connection::open(db_path)?;
    conn.execute(
        "INSERT INTO routing_feedback (rel_path, content_hash, predicted_folder, chosen_folder, source, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            rel_path,
            content_hash,
            predicted_folder,
            chosen_folder,
            source,
            utc_now_iso(),
        ],
    )?;
    Ok(())
}

pub fn default_personal_model_dir(db_path: &Path) -> PathBuf {
    let parent = db_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = db_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("sbup_state");
    parent.join(format!("{stem}_personal_router"))
}
