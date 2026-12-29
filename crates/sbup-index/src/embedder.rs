use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct SvdVocabJson {
    dim: usize,
    ngram_range: [usize; 2],
    #[serde(default = "default_true")]
    sublinear_tf: bool,
    vocabulary: HashMap<String, usize>,
}

fn default_true() -> bool {
    true
}

fn word_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]{2,}").expect("word_token_re"))
}

fn tokenize_ngrams(text: &str, min_n: usize, max_n: usize) -> Vec<String> {
    let words: Vec<String> = word_token_re()
        .find_iter(text)
        .map(|m| m.as_str().to_ascii_lowercase())
        .collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let nw = words.len();
    for n in min_n..=max_n {
        if n == 1 {
            out.extend(words.iter().cloned());
        } else if nw >= n {
            for i in 0..=(nw - n) {
                out.push(words[i..i + n].join(" "));
            }
        }
    }
    out
}

fn l2_normalize_int8(vec: &[f32]) -> Vec<i8> {
    let norm_sq: f32 = vec.iter().map(|&v| v * v).sum();
    if norm_sq <= 1e-24 {
        return vec![0i8; vec.len()];
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    vec.iter()
        .map(|&v| ((v * inv_norm).clamp(-1.0, 1.0) * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

pub fn is_zero_vector(vec: &[i8]) -> bool {
    vec.iter().all(|&x| x == 0)
}

pub fn int8_to_bytes(vec: &[i8]) -> Vec<u8> {
    vec.iter().map(|&x| x as u8).collect()
}

fn read_f32_tensor(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct SvdWeights {
    vocab_size: usize,
    ngram_range: (usize, usize),
    sublinear_tf: bool,
    vocabulary: HashMap<String, usize>,
    idf: Vec<f32>,
    components: Vec<f32>,
}

pub struct CompactVectorEmbedder {
    dim: usize,
    mode: String,
    svd: Option<SvdWeights>,
}

impl CompactVectorEmbedder {
    pub fn from_svd_dir(svd_dir: Option<&Path>) -> Self {
        if let Some(dir) = svd_dir {
            if let Some(loaded) = Self::try_load_svd(dir) {
                return loaded;
            }
        }
        Self {
            dim: 128,
            mode: "hash_fallback_128d".to_string(),
            svd: None,
        }
    }

    fn try_load_svd(dir: &Path) -> Option<Self> {
        let vocab_path = dir.join("svd_vocab.json");
        let st_path = dir.join("svd_projector.safetensors");
        if !vocab_path.is_file() || !st_path.is_file() {
            return None;
        }
        let raw_meta = fs::read_to_string(&vocab_path).ok()?;
        let meta: SvdVocabJson =
            serde_json::from_str(raw_meta.trim_start_matches('\u{feff}')).ok()?;
        let raw_st = fs::read(&st_path).ok()?;
        let st = SafeTensors::deserialize(&raw_st).ok()?;
        let idf_view = st.tensor("idf").ok()?;
        let comp_view = st.tensor("components").ok()?;
        if idf_view.dtype() != Dtype::F32 || comp_view.dtype() != Dtype::F32 {
            return None;
        }
        let idf = read_f32_tensor(idf_view.data());
        let components = read_f32_tensor(comp_view.data());
        let vocab_size = idf.len();
        if vocab_size == 0 || meta.dim == 0 || components.len() != meta.dim * vocab_size {
            return None;
        }
        let mode = format!("stage3b_svd_{}d_int8", meta.dim);
        Some(Self {
            dim: meta.dim,
            mode,
            svd: Some(SvdWeights {
                vocab_size,
                ngram_range: (meta.ngram_range[0], meta.ngram_range[1]),
                sublinear_tf: meta.sublinear_tf,
                vocabulary: meta.vocabulary,
                idf,
                components,
            }),
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn mode(&self) -> &str {
        &self.mode
    }

    pub fn encode_int8(&self, text: &str) -> Vec<i8> {
        if let Some(ref svd) = self.svd {
            let terms = tokenize_ngrams(text, svd.ngram_range.0, svd.ngram_range.1);
            if terms.is_empty() {
                return vec![0i8; self.dim];
            }
            let mut counts: HashMap<usize, u32> = HashMap::new();
            for term in terms {
                if let Some(&col) = svd.vocabulary.get(&term) {
                    if col < svd.vocab_size {
                        *counts.entry(col).or_insert(0) += 1;
                    }
                }
            }
            if counts.is_empty() {
                return vec![0i8; self.dim];
            }
            let mut weighted: Vec<(usize, f32)> = Vec::with_capacity(counts.len());
            let mut w_norm_sq = 0.0f32;
            for (col, cnt) in counts {
                let tf = if svd.sublinear_tf {
                    1.0 + (cnt as f32).ln()
                } else {
                    cnt as f32
                };
                let w = tf * svd.idf[col];
                w_norm_sq += w * w;
                weighted.push((col, w));
            }
            if w_norm_sq <= 1e-24 {
                return vec![0i8; self.dim];
            }
            let inv_w = 1.0 / w_norm_sq.sqrt();
            let mut dense = vec![0.0f32; self.dim];
            for (r, out_val) in dense.iter_mut().enumerate() {
                let row_off = r * svd.vocab_size;
                let mut acc = 0.0f32;
                for &(col, w) in &weighted {
                    acc += svd.components[row_off + col] * (w * inv_w);
                }
                *out_val = acc;
            }
            l2_normalize_int8(&dense)
        } else {
            let terms = tokenize_ngrams(text, 1, 2);
            if terms.is_empty() {
                return vec![0i8; self.dim];
            }
            let mut dense = vec![0.0f32; self.dim];
            for term in terms {
                let hash = blake3::hash(term.as_bytes());
                let b = hash.as_bytes();
                let val = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                let bucket = (val as usize) % self.dim;
                let sign = if ((val >> 8) & 1) == 0 { 1.0f32 } else { -1.0f32 };
                dense[bucket] += sign;
            }
            l2_normalize_int8(&dense)
        }
    }
}
