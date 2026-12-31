use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use safetensors::SafeTensors;
use sbup_contracts::{BaseCategory, SharedBpeTokenizer};
use serde::Deserialize;

use crate::RouterError;
use crate::features::{STRUCT_DIM, extract_head_zone_text, extract_structural_features};

const EMBEDDED_VOCAB_JSON: &str = include_str!("../../../contracts/vocab.json");
const EMBEDDED_MERGES_TXT: &str = include_str!("../../../contracts/merges.txt");

fn word_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]{2,}").unwrap())
}

fn shared_bpe() -> Result<&'static SharedBpeTokenizer, RouterError> {
    static TOK: OnceLock<Result<SharedBpeTokenizer, String>> = OnceLock::new();
    let res = TOK.get_or_init(|| {
        SharedBpeTokenizer::from_str_contracts(EMBEDDED_VOCAB_JSON, EMBEDDED_MERGES_TXT)
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(t) => Ok(t),
        Err(e) => Err(RouterError::ModelFormat(e.clone())),
    }
}

pub fn parse_base_category(name: &str) -> BaseCategory {
    match name {
        "finance_receipts" => BaseCategory::FinanceReceipts,
        "forms_applications" => BaseCategory::FormsApplications,
        "letters_memos" => BaseCategory::LettersMemos,
        "emails_messages" => BaseCategory::EmailsMessages,
        "reports_academic" => BaseCategory::ReportsAcademic,
        "specs_manuals" => BaseCategory::SpecsManuals,
        "slides_media" => BaseCategory::SlidesMedia,
        "resumes_profiles" => BaseCategory::ResumesProfiles,
        "personal_folder" => BaseCategory::PersonalFolder,
        _ => BaseCategory::Other,
    }
}

pub fn discover_default_router_v2_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("SBUP_ROUTER_V2_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("tfidf_v2.safetensors").is_file() && p.join("tfidf_v2_vocab.json").is_file() {
            return Some(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            candidates.push(exe_dir.join("models/router_v2"));
            candidates.push(exe_dir.join("../../models/router_v2"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models/router_v2"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir.join("../../models/router_v2"));
    for cand in candidates {
        if cand.join("tfidf_v2.safetensors").is_file() && cand.join("tfidf_v2_vocab.json").is_file()
        {
            return Some(cand);
        }
    }
    None
}

fn tensor_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, RouterError> {
    let view = st
        .tensor(name)
        .map_err(|e| RouterError::ModelFormat(format!("missing tensor {name}: {e}")))?;
    Ok(view
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn softmax_with_temp(logits: &[f32], temperature: f32) -> Vec<f32> {
    let temp = (temperature as f64).max(1e-4);
    let scaled: Vec<f64> = logits.iter().map(|&v| (v as f64) / temp).collect();
    let max_v = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scaled.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

fn extract_word_ngrams(text: &str, min_n: usize, max_n: usize) -> Vec<String> {
    let words: Vec<String> = word_token_re()
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    if words.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(words.len() * (max_n - min_n + 1));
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

fn extract_char_wb_ngrams(text: &str, min_n: usize, max_n: usize) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for word in lower.split_whitespace() {
        let padded: Vec<char> = format!(" {word} ").chars().collect();
        let lw = padded.len();
        for n in min_n..=max_n {
            if lw >= n {
                for i in 0..=(lw - n) {
                    out.push(padded[i..i + n].iter().collect());
                }
            }
        }
    }
    out
}

fn tfidf_sparse_dot(
    terms: &[String],
    vocab: &HashMap<String, usize>,
    idf: &[f32],
    coef: &[f32],
    n_classes: usize,
) -> Vec<f32> {
    let mut counts: HashMap<usize, u32> = HashMap::new();
    for t in terms {
        if let Some(&col) = vocab.get(t) {
            *counts.entry(col).or_insert(0) += 1;
        }
    }
    let mut out = vec![0.0f32; n_classes];
    if counts.is_empty() {
        return out;
    }
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(counts.len());
    let mut norm_sq = 0.0f64;
    for (col, cnt) in counts {
        let tf = 1.0f32 + (cnt as f32).ln();
        let w = tf * idf[col];
        norm_sq += (w as f64) * (w as f64);
        pairs.push((col, w));
    }
    let norm = norm_sq.sqrt() as f32;
    let inv_norm = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
    let v_len = idf.len();
    for c in 0..n_classes {
        let row_base = c * v_len;
        let mut acc = 0.0f64;
        for &(col, w) in &pairs {
            acc += (coef[row_base + col] as f64) * ((w * inv_norm) as f64);
        }
        out[c] = acc as f32;
    }
    out
}

#[derive(Debug, Deserialize)]
struct TfidfVocabMeta {
    classes: Vec<String>,
    #[serde(default)]
    base_classes: Option<Vec<String>>,
    #[serde(default)]
    fine_to_base_idx: Option<Vec<usize>>,
    temperature: f32,
    struct_scale: f32,
    word_ngram_range: [usize; 2],
    char_ngram_range: [usize; 2],
    head_ngram_range: [usize; 2],
    word_vocab: HashMap<String, usize>,
    char_vocab: HashMap<String, usize>,
    head_vocab: HashMap<String, usize>,
}

pub struct TfidfLinearV2 {
    fine_classes: Vec<String>,
    base_classes: Vec<BaseCategory>,
    fine_to_base_idx: Vec<usize>,
    temperature: f32,
    struct_scale: f32,
    word_range: (usize, usize),
    char_range: (usize, usize),
    head_range: (usize, usize),
    word_vocab: HashMap<String, usize>,
    char_vocab: HashMap<String, usize>,
    head_vocab: HashMap<String, usize>,
    word_idf: Vec<f32>,
    char_idf: Vec<f32>,
    head_idf: Vec<f32>,
    word_coef: Vec<f32>,
    char_coef: Vec<f32>,
    head_coef: Vec<f32>,
    struct_coef: Vec<f32>,
    struct_mean: Vec<f32>,
    struct_std: Vec<f32>,
    intercept: Vec<f32>,
}

impl TfidfLinearV2 {
    pub fn load(model_dir: &Path) -> Result<Self, RouterError> {
        let meta: TfidfVocabMeta =
            serde_json::from_slice(&fs::read(model_dir.join("tfidf_v2_vocab.json"))?)?;
        let raw_st = fs::read(model_dir.join("tfidf_v2.safetensors"))?;
        let st = SafeTensors::deserialize(&raw_st)
            .map_err(|e| RouterError::ModelFormat(e.to_string()))?;

        let base_classes: Vec<BaseCategory> = match meta.base_classes {
            Some(ref b) => b.iter().map(|s| parse_base_category(s)).collect(),
            None => meta.classes.iter().map(|s| parse_base_category(s)).collect(),
        };
        let fine_to_base_idx: Vec<usize> = match meta.fine_to_base_idx {
            Some(v) => v,
            None => (0..meta.classes.len()).collect(),
        };

        Ok(Self {
            fine_classes: meta.classes,
            base_classes,
            fine_to_base_idx,
            temperature: meta.temperature,
            struct_scale: meta.struct_scale,
            word_range: (meta.word_ngram_range[0], meta.word_ngram_range[1]),
            char_range: (meta.char_ngram_range[0], meta.char_ngram_range[1]),
            head_range: (meta.head_ngram_range[0], meta.head_ngram_range[1]),
            word_vocab: meta.word_vocab,
            char_vocab: meta.char_vocab,
            head_vocab: meta.head_vocab,
            word_idf: tensor_f32(&st, "word_idf")?,
            char_idf: tensor_f32(&st, "char_idf")?,
            head_idf: tensor_f32(&st, "head_idf")?,
            word_coef: tensor_f32(&st, "word_coef")?,
            char_coef: tensor_f32(&st, "char_coef")?,
            head_coef: tensor_f32(&st, "head_coef")?,
            struct_coef: tensor_f32(&st, "struct_coef")?,
            struct_mean: tensor_f32(&st, "struct_mean")?,
            struct_std: tensor_f32(&st, "struct_std")?,
            intercept: tensor_f32(&st, "intercept")?,
        })
    }

    pub fn fine_classes(&self) -> &[String] {
        &self.fine_classes
    }

    pub fn base_classes(&self) -> &[BaseCategory] {
        &self.base_classes
    }

    pub fn fine_to_base_idx(&self) -> &[usize] {
        &self.fine_to_base_idx
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn predict_logits(
        &self,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
        precomputed_struct: Option<&[f32; STRUCT_DIM]>,
    ) -> Vec<f32> {
        let n_cls = self.fine_classes.len();
        let sf = match precomputed_struct {
            Some(s) => *s,
            None => extract_structural_features(text, paragraphs, boxes),
        };
        let mut s_scaled = [0.0f32; STRUCT_DIM];
        for i in 0..STRUCT_DIM {
            s_scaled[i] =
                (((sf[i] - self.struct_mean[i]) / self.struct_std[i]).clamp(-6.0, 6.0))
                    * self.struct_scale;
        }
        let mut logits = self.intercept.clone();
        for c in 0..n_cls {
            let base = c * STRUCT_DIM;
            let mut acc = 0.0f64;
            for i in 0..STRUCT_DIM {
                acc += (self.struct_coef[base + i] as f64) * (s_scaled[i] as f64);
            }
            logits[c] += acc as f32;
        }

        let w_terms = extract_word_ngrams(text, self.word_range.0, self.word_range.1);
        let w_add = tfidf_sparse_dot(&w_terms, &self.word_vocab, &self.word_idf, &self.word_coef, n_cls);
        let c_terms = extract_char_wb_ngrams(text, self.char_range.0, self.char_range.1);
        let c_add = tfidf_sparse_dot(&c_terms, &self.char_vocab, &self.char_idf, &self.char_coef, n_cls);
        let hz = extract_head_zone_text(text, paragraphs, boxes);
        let h_terms = extract_word_ngrams(&hz, self.head_range.0, self.head_range.1);
        let h_add = tfidf_sparse_dot(&h_terms, &self.head_vocab, &self.head_idf, &self.head_coef, n_cls);

        for c in 0..n_cls {
            logits[c] += w_add[c] + c_add[c] + h_add[c];
        }
        logits
    }
}

#[derive(Debug, Deserialize)]
struct EncoderConfigFile {
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    ffn_hidden: usize,
    max_seq_len: usize,
    head_tokens: usize,
    tail_tokens: usize,
    num_classes: usize,
    pad_id: u16,
    doc_token_id: u16,
    unknown_layout_id: usize,
    temperature: f32,
}

struct LinearWeights {
    w: Vec<f32>,
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl LinearWeights {
    fn load(st: &SafeTensors<'_>, prefix: &str, in_dim: usize, out_dim: usize) -> Result<Self, RouterError> {
        Ok(Self {
            w: tensor_f32(st, &format!("{prefix}.weight"))?,
            b: tensor_f32(st, &format!("{prefix}.bias"))?,
            in_dim,
            out_dim,
        })
    }

    fn apply_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = self.b.clone();
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] += acc;
        }
        out
    }

    fn apply_seq(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        for t in 0..seq_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let o_row = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w_row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.b[o];
                for i in 0..self.in_dim {
                    acc += w_row[i] * x_row[i];
                }
                o_row[o] = acc;
            }
        }
        out
    }
}

struct LayerNormWeights {
    w: Vec<f32>,
    b: Vec<f32>,
    dim: usize,
}

impl LayerNormWeights {
    fn load(st: &SafeTensors<'_>, prefix: &str, dim: usize) -> Result<Self, RouterError> {
        Ok(Self {
            w: tensor_f32(st, &format!("{prefix}.weight"))?,
            b: tensor_f32(st, &format!("{prefix}.bias"))?,
            dim,
        })
    }

    fn apply_vec(&self, x: &[f32]) -> Vec<f32> {
        let mean = x.iter().copied().sum::<f32>() / (self.dim as f32);
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (self.dim as f32);
        let inv_std = 1.0f32 / (var + 1e-5).sqrt();
        let mut out = vec![0.0f32; self.dim];
        for i in 0..self.dim {
            out[i] = (x[i] - mean) * inv_std * self.w[i] + self.b[i];
        }
        out
    }

    fn apply_seq(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * self.dim];
        for t in 0..seq_len {
            let src = &x[t * self.dim..(t + 1) * self.dim];
            let dst = &mut out[t * self.dim..(t + 1) * self.dim];
            let mean = src.iter().copied().sum::<f32>() / (self.dim as f32);
            let var = src
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (self.dim as f32);
            let inv_std = 1.0f32 / (var + 1e-5).sqrt();
            for i in 0..self.dim {
                dst[i] = (src[i] - mean) * inv_std * self.w[i] + self.b[i];
            }
        }
        out
    }
}

fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

struct EncoderBlock {
    norm1: LayerNormWeights,
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    o_proj: LinearWeights,
    norm2: LayerNormWeights,
    fc1: LinearWeights,
    fc2: LinearWeights,
}

pub struct LayoutEncoderV2 {
    cfg: EncoderConfigFile,
    token_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    layout_emb: Vec<f32>,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    blocks: Vec<EncoderBlock>,
    final_norm: LayerNormWeights,
    pool_attn: LinearWeights,
    struct_fc1: LinearWeights,
    struct_norm: LayerNormWeights,
    classifier: LinearWeights,
    struct_mean: Vec<f32>,
    struct_std: Vec<f32>,
}

impl LayoutEncoderV2 {
    pub fn load(model_dir: &Path) -> Result<Self, RouterError> {
        let cfg: EncoderConfigFile =
            serde_json::from_slice(&fs::read(model_dir.join("encoder_v2_config.json"))?)?;
        let raw_st = fs::read(model_dir.join("encoder_v2.safetensors"))?;
        let st = SafeTensors::deserialize(&raw_st)
            .map_err(|e| RouterError::ModelFormat(e.to_string()))?;

        let d = cfg.d_model;
        let ffn = cfg.ffn_hidden;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            blocks.push(EncoderBlock {
                norm1: LayerNormWeights::load(&st, &format!("blocks.{l}.norm1"), d)?,
                q_proj: LinearWeights::load(&st, &format!("blocks.{l}.attn.q_proj"), d, d)?,
                k_proj: LinearWeights::load(&st, &format!("blocks.{l}.attn.k_proj"), d, d)?,
                v_proj: LinearWeights::load(&st, &format!("blocks.{l}.attn.v_proj"), d, d)?,
                o_proj: LinearWeights::load(&st, &format!("blocks.{l}.attn.o_proj"), d, d)?,
                norm2: LayerNormWeights::load(&st, &format!("blocks.{l}.norm2"), d)?,
                fc1: LinearWeights::load(&st, &format!("blocks.{l}.fc1"), d, ffn)?,
                fc2: LinearWeights::load(&st, &format!("blocks.{l}.fc2"), ffn, d)?,
            });
        }

        Ok(Self {
            token_emb: tensor_f32(&st, "token_emb.weight")?,
            pos_emb: tensor_f32(&st, "pos_emb.weight")?,
            layout_emb: tensor_f32(&st, "layout_emb.weight")?,
            conv_w: tensor_f32(&st, "local_conv.weight")?,
            conv_b: tensor_f32(&st, "local_conv.bias")?,
            blocks,
            final_norm: LayerNormWeights::load(&st, "final_norm", d)?,
            pool_attn: LinearWeights::load(&st, "pool_attn", d, 1)?,
            struct_fc1: LinearWeights::load(&st, "struct_fc1", STRUCT_DIM, 64)?,
            struct_norm: LayerNormWeights::load(&st, "struct_norm", 64)?,
            classifier: LinearWeights::load(&st, "classifier", d + 64, cfg.num_classes)?,
            struct_mean: tensor_f32(&st, "struct_mean")?,
            struct_std: tensor_f32(&st, "struct_std")?,
            cfg,
        })
    }

    pub fn temperature(&self) -> f32 {
        self.cfg.temperature
    }

    pub fn predict_logits(
        &self,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
        precomputed_struct: Option<&[f32; STRUCT_DIM]>,
    ) -> Result<Vec<f32>, RouterError> {
        let tok = shared_bpe()?;
        let mut seq_ids: Vec<u16> = Vec::new();
        let mut seq_lay: Vec<usize> = Vec::new();

        if let (Some(ps), Some(bs)) = (paragraphs, boxes) {
            if !ps.is_empty() && ps.len() == bs.len() {
                for (p, b) in ps.iter().zip(bs.iter()) {
                    let pt = p.trim();
                    if pt.is_empty() {
                        continue;
                    }
                    let cx = (0.5 * (b[0] + b[2])).clamp(0.0, 0.9999);
                    let cy = (0.5 * (b[1] + b[3])).clamp(0.0, 0.9999);
                    let bucket = ((cy * 8.0) as usize).min(7) * 8 + ((cx * 8.0) as usize).min(7);
                    let encoded = tok.encode(&format!("{pt}\n"));
                    seq_lay.extend(std::iter::repeat(bucket).take(encoded.len()));
                    seq_ids.extend(encoded);
                }
            } else {
                let encoded = tok.encode(text);
                seq_lay.extend(std::iter::repeat(self.cfg.unknown_layout_id).take(encoded.len()));
                seq_ids.extend(encoded);
            }
        } else {
            let encoded = tok.encode(text);
            seq_lay.extend(std::iter::repeat(self.cfg.unknown_layout_id).take(encoded.len()));
            seq_ids.extend(encoded);
        }

        let cap = self.cfg.max_seq_len - 1;
        if seq_ids.len() > cap {
            let h = self.cfg.head_tokens.min(cap);
            let t = self.cfg.tail_tokens.min(cap - h);
            let n = seq_ids.len();
            let mut trimmed_ids = Vec::with_capacity(h + t);
            let mut trimmed_lay = Vec::with_capacity(h + t);
            trimmed_ids.extend_from_slice(&seq_ids[..h]);
            trimmed_lay.extend_from_slice(&seq_lay[..h]);
            if t > 0 {
                trimmed_ids.extend_from_slice(&seq_ids[n - t..]);
                trimmed_lay.extend_from_slice(&seq_lay[n - t..]);
            }
            seq_ids = trimmed_ids;
            seq_lay = trimmed_lay;
        }

        let seq_len = self.cfg.max_seq_len;
        let d = self.cfg.d_model;
        let mut input_ids = vec![self.cfg.pad_id; seq_len];
        let mut mask = vec![0.0f32; seq_len];
        let mut lay_ids = vec![self.cfg.unknown_layout_id; seq_len];
        input_ids[0] = self.cfg.doc_token_id;
        mask[0] = 1.0;
        let n_tok = seq_ids.len().min(cap);
        for i in 0..n_tok {
            input_ids[1 + i] = seq_ids[i];
            mask[1 + i] = 1.0;
            lay_ids[1 + i] = seq_lay[i];
        }

        let mut h = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            let tid = usize::from(input_ids[t]);
            let lid = lay_ids[t];
            let dst = &mut h[t * d..(t + 1) * d];
            let te = &self.token_emb[tid * d..(tid + 1) * d];
            let pe = &self.pos_emb[t * d..(t + 1) * d];
            let le = &self.layout_emb[lid * d..(lid + 1) * d];
            for c in 0..d {
                dst[c] = te[c] + pe[c] + le[c];
            }
        }

        let mut h_conv = vec![0.0f32; seq_len * d];
        for t in 0..seq_len {
            for c in 0..d {
                let mut acc = self.conv_b[c];
                let w_base = c * 3;
                if t > 0 {
                    acc += self.conv_w[w_base] * h[(t - 1) * d + c];
                }
                acc += self.conv_w[w_base + 1] * h[t * d + c];
                if t + 1 < seq_len {
                    acc += self.conv_w[w_base + 2] * h[(t + 1) * d + c];
                }
                h_conv[t * d + c] = h[t * d + c] + acc;
            }
        }
        h = h_conv;

        let n_heads = self.cfg.n_heads;
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for blk in &self.blocks {
            let xn = blk.norm1.apply_seq(&h, seq_len);
            let q = blk.q_proj.apply_seq(&xn, seq_len);
            let k = blk.k_proj.apply_seq(&xn, seq_len);
            let v = blk.v_proj.apply_seq(&xn, seq_len);

            let mut ctx = vec![0.0f32; seq_len * d];
            let mut scores = vec![0.0f32; seq_len];
            for hd in 0..n_heads {
                let h_off = hd * head_dim;
                for i in 0..seq_len {
                    let q_slice = &q[i * d + h_off..i * d + h_off + head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..seq_len {
                        let k_slice = &k[j * d + h_off..j * d + h_off + head_dim];
                        let mut dot = 0.0f32;
                        for m in 0..head_dim {
                            dot += q_slice[m] * k_slice[m];
                        }
                        let s = dot * scale + (1.0 - mask[j]) * -10_000.0;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let inv_e = 1.0 / sum_e;
                    let c_slice = &mut ctx[i * d + h_off..i * d + h_off + head_dim];
                    for j in 0..seq_len {
                        let w = scores[j] * inv_e;
                        let v_slice = &v[j * d + h_off..j * d + h_off + head_dim];
                        for m in 0..head_dim {
                            c_slice[m] += w * v_slice[m];
                        }
                    }
                }
            }
            let attn_out = blk.o_proj.apply_seq(&ctx, seq_len);
            for i in 0..h.len() {
                h[i] += attn_out[i];
            }

            let xn2 = blk.norm2.apply_seq(&h, seq_len);
            let mut mid = blk.fc1.apply_seq(&xn2, seq_len);
            for val in &mut mid {
                *val = gelu_tanh(*val);
            }
            let ffn_out = blk.fc2.apply_seq(&mid, seq_len);
            for i in 0..h.len() {
                h[i] += ffn_out[i];
            }
        }

        h = self.final_norm.apply_seq(&h, seq_len);

        let pool_raw = self.pool_attn.apply_seq(&h, seq_len);
        let mut p_scores = vec![0.0f32; seq_len];
        let mut max_p = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let s = pool_raw[t] + (1.0 - mask[t]) * -10_000.0;
            p_scores[t] = s;
            if s > max_p {
                max_p = s;
            }
        }
        let mut sum_p = 0.0f32;
        for s in &mut p_scores {
            *s = (*s - max_p).exp();
            sum_p += *s;
        }
        let mut text_repr = vec![0.0f32; d];
        for t in 0..seq_len {
            let w = p_scores[t] / sum_p;
            let row = &h[t * d..(t + 1) * d];
            for c in 0..d {
                text_repr[c] += w * row[c];
            }
        }
        for c in 0..d {
            text_repr[c] = 0.5 * (h[c] + text_repr[c]);
        }

        let sf = match precomputed_struct {
            Some(s) => *s,
            None => extract_structural_features(text, paragraphs, boxes),
        };
        let mut s_norm = vec![0.0f32; STRUCT_DIM];
        for i in 0..STRUCT_DIM {
            s_norm[i] = ((sf[i] - self.struct_mean[i]) / self.struct_std[i]).clamp(-6.0, 6.0);
        }
        let s_lin = self.struct_fc1.apply_vec(&s_norm);
        let mut s_repr = self.struct_norm.apply_vec(&s_lin);
        for v in &mut s_repr {
            *v = gelu_tanh(*v);
        }

        let mut fused = Vec::with_capacity(d + 64);
        fused.extend_from_slice(&text_repr);
        fused.extend_from_slice(&s_repr);
        Ok(self.classifier.apply_vec(&fused))
    }
}

#[derive(Debug, Deserialize)]
struct EnsembleConfigFile {
    linear_weight: f32,
    encoder_weight: f32,
    linear_temperature: f32,
    encoder_temperature: f32,
    ensemble_temperature: f32,
    confidence_threshold: f32,
    min_alpha_chars: usize,
}

#[derive(Debug, Clone)]
pub struct BasePrediction {
    pub category: BaseCategory,
    pub fine_category: Option<String>,
    pub confidence: f32,
    pub probs: Vec<f32>,
    pub linear_logits: Vec<f32>,
    pub encoder_logits: Option<Vec<f32>>,
}

pub struct BaseModernRouter {
    linear: TfidfLinearV2,
    encoder: Option<LayoutEncoderV2>,
    linear_weight: f32,
    encoder_weight: f32,
    linear_temp: f32,
    encoder_temp: f32,
    ensemble_temp: f32,
    pub default_confidence_threshold: f32,
    pub default_min_alpha_chars: usize,
}

impl BaseModernRouter {
    pub fn load(model_dir: &Path, enable_encoder: bool) -> Result<Self, RouterError> {
        let linear = TfidfLinearV2::load(model_dir)?;
        let ens_path = model_dir.join("ensemble_config.json");
        let ens_cfg: Option<EnsembleConfigFile> = if ens_path.is_file() {
            Some(serde_json::from_slice(&fs::read(ens_path)?)?)
        } else {
            None
        };
        let encoder = if enable_encoder
            && model_dir.join("encoder_v2.safetensors").is_file()
            && model_dir.join("encoder_v2_config.json").is_file()
        {
            Some(LayoutEncoderV2::load(model_dir)?)
        } else {
            None
        };

        let (lw, ew, lt, et, ent, thr, min_a) = match ens_cfg {
            Some(c) => (
                c.linear_weight,
                if encoder.is_some() { c.encoder_weight } else { 0.0 },
                c.linear_temperature,
                c.encoder_temperature,
                c.ensemble_temperature,
                c.confidence_threshold,
                c.min_alpha_chars,
            ),
            None => (1.0, 0.0, linear.temperature(), 1.0, 1.0, 0.70, 40),
        };

        Ok(Self {
            linear,
            encoder,
            linear_weight: lw,
            encoder_weight: ew,
            linear_temp: lt,
            encoder_temp: et,
            ensemble_temp: ent,
            default_confidence_threshold: thr,
            default_min_alpha_chars: min_a,
        })
    }

    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    pub fn predict_with_path(
        &self,
        old_path: &str,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
    ) -> Result<BasePrediction, RouterError> {
        let mut pred = self.predict(text, paragraphs, boxes)?;
        let prior = filename_and_head_prior(old_path, text, self.linear.base_classes());
        if prior.iter().all(|&v| v.abs() < 1e-6) {
            return Ok(pred);
        }
        let mut adj_logits = Vec::with_capacity(pred.probs.len());
        for (i, &p) in pred.probs.iter().enumerate() {
            adj_logits.push((p.max(1e-6)).ln() + prior[i]);
        }
        let adj_probs = softmax_with_temp(&adj_logits, 1.0);
        let mut best_base = 0usize;
        let mut best_prob = -1.0f32;
        for (i, &p) in adj_probs.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_base = i;
            }
        }
        pred.category = self.linear.base_classes()[best_base];
        pred.confidence = best_prob.clamp(0.0, 1.0);
        pred.probs = adj_probs;
        Ok(pred)
    }

    pub fn predict(
        &self,
        text: &str,
        paragraphs: Option<&[String]>,
        boxes: Option<&[[f32; 4]]>,
    ) -> Result<BasePrediction, RouterError> {
        let sf = extract_structural_features(text, paragraphs, boxes);
        let lin_logits = self.linear.predict_logits(text, paragraphs, boxes, Some(&sf));
        let enc_logits = if let Some(ref enc) = self.encoder {
            if self.encoder_weight > 0.0 {
                Some(enc.predict_logits(text, paragraphs, boxes, Some(&sf))?)
            } else {
                None
            }
        } else {
            None
        };

        let fine_probs = if let Some(ref el) = enc_logits {
            let mut fused = vec![0.0f32; lin_logits.len()];
            let lt = self.linear_temp.max(1e-4);
            let et = self.encoder_temp.max(1e-4);
            for i in 0..lin_logits.len() {
                fused[i] = self.linear_weight * (lin_logits[i] / lt)
                    + self.encoder_weight * (el[i] / et);
            }
            softmax_with_temp(&fused, self.ensemble_temp)
        } else {
            softmax_with_temp(&lin_logits, self.linear_temp)
        };

        let n_base = self.linear.base_classes().len();
        let map = self.linear.fine_to_base_idx();
        let mut base_probs = vec![0.0f32; n_base];
        for (fi, &p) in fine_probs.iter().enumerate() {
            if let Some(&bi) = map.get(fi) {
                if bi < n_base {
                    base_probs[bi] += p;
                }
            }
        }

        let mut best_base = 0usize;
        let mut best_prob = -1.0f32;
        for (i, &p) in base_probs.iter().enumerate() {
            if p > best_prob {
                best_prob = p;
                best_base = i;
            }
        }

        let mut best_fine: Option<String> = None;
        let mut best_fine_p = -1.0f32;
        for (fi, &p) in fine_probs.iter().enumerate() {
            if map.get(fi).copied() == Some(best_base) && p > best_fine_p {
                best_fine_p = p;
                best_fine = self.linear.fine_classes().get(fi).cloned();
            }
        }

        Ok(BasePrediction {
            category: self.linear.base_classes()[best_base],
            fine_category: best_fine,
            confidence: best_prob.clamp(0.0, 1.0),
            probs: base_probs,
            linear_logits: lin_logits,
            encoder_logits: enc_logits,
        })
    }
}

fn filename_and_head_prior(
    old_path: &str,
    text: &str,
    base_classes: &[BaseCategory],
) -> Vec<f32> {
    let mut prior = vec![0.0f32; base_classes.len()];
    if old_path.is_empty() && text.is_empty() {
        return prior;
    }
    let fname = Path::new(old_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ext = Path::new(old_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let norm_name = format!(
        " {} ",
        fname
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
            .collect::<String>()
    );
    let head_lower: String = text.chars().take(600).collect::<String>().to_ascii_lowercase();
    let add = |prior: &mut [f32], cat: BaseCategory, boost: f32| {
        if let Some(idx) = base_classes.iter().position(|&c| c == cat) {
            prior[idx] += boost;
        }
    };

    if norm_name.contains(" bio data ")
        || norm_name.contains(" biodata ")
        || norm_name.contains(" biotdata ")
        || norm_name.contains(" pds ")
        || norm_name.contains(" pbd ")
        || norm_name.contains(" personal data sheet ")
        || norm_name.contains(" resume ")
        || norm_name.contains(" cv ")
        || norm_name.contains(" curriculum vitae ")
    {
        add(&mut prior, BaseCategory::ResumesProfiles, 2.2);
    }
    if norm_name.contains(" request letter ")
        || norm_name.contains(" acceptance letter ")
        || norm_name.contains(" transmittal ")
        || norm_name.contains(" memo ")
        || norm_name.contains(" memorandum ")
        || norm_name.contains(" excuse ")
        || norm_name.contains(" exemption ")
        || norm_name.contains(" minutes ")
    {
        add(&mut prior, BaseCategory::LettersMemos, 1.8);
    }
    if norm_name.contains(" capstone ")
        || norm_name.contains(" thesis ")
        || norm_name.contains(" final paper ")
        || norm_name.contains(" concept paper ")
        || norm_name.contains(" course handout ")
        || norm_name.contains(" handout ")
        || norm_name.contains(" syllabus ")
        || norm_name.contains(" chapter ")
        || norm_name.contains(" counter argument ")
        || norm_name.contains(" research ")
        || norm_name.contains(" lab report ")
        || norm_name.contains(" assignment ")
        || norm_name.contains(" reviewer ")
    {
        add(&mut prior, BaseCategory::ReportsAcademic, 2.6);
    }
    if head_lower.contains("mini-capstone paper")
        || head_lower.contains("capstone project")
        || head_lower.contains("research paper")
        || head_lower.contains("course handout")
        || head_lower.contains("study guide")
        || head_lower.contains("in partial fulfillment")
    {
        add(&mut prior, BaseCategory::ReportsAcademic, 2.0);
    }
    if norm_name.contains(" invoice ")
        || norm_name.contains(" receipt ")
        || norm_name.contains(" budget ")
        || norm_name.contains(" payroll ")
        || norm_name.contains(" ledger ")
        || norm_name.contains(" material list ")
        || norm_name.contains(" expense ")
        || norm_name.contains(" quotation ")
        || ext == "csv"
        || ext == "xlsx"
    {
        add(&mut prior, BaseCategory::FinanceReceipts, 1.6);
    }
    if norm_name.contains(" application ")
        || norm_name.contains(" accreditation ")
        || norm_name.contains(" questionnaire ")
        || norm_name.contains(" survey ")
        || norm_name.contains(" checklist ")
        || norm_name.contains(" registration ")
        || norm_name.contains(" form ")
        || norm_name.contains(" cbl ")
        || norm_name.contains(" list of officers ")
        || norm_name.contains(" official list ")
        || norm_name.contains(" plans and targets ")
    {
        add(&mut prior, BaseCategory::FormsApplications, 1.6);
    }
    if norm_name.contains(" presentation ")
        || norm_name.contains(" slides ")
        || norm_name.contains(" copyread ")
        || norm_name.contains(" copyedited ")
        || norm_name.contains(" flyer ")
        || norm_name.contains(" poster ")
        || norm_name.contains(" news ")
        || ext == "pptx"
    {
        add(&mut prior, BaseCategory::SlidesMedia, 2.4);
    }
    if head_lower.contains("presented by") && head_lower.contains("learning objectives") {
        add(&mut prior, BaseCategory::SlidesMedia, 2.2);
    }
    if norm_name.contains(" specification ")
        || norm_name.contains(" manual ")
        || norm_name.contains(" topology ")
        || norm_name.contains(" architecture ")
        || norm_name.contains(" runbook ")
        || norm_name.contains(" guide ")
    {
        add(&mut prior, BaseCategory::SpecsManuals, 1.6);
    }
    if ext == "eml" {
        add(&mut prior, BaseCategory::EmailsMessages, 2.2);
    }
    prior
}
