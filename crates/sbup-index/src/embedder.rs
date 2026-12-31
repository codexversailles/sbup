use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Deserialize)]
struct SvdVocabJson {
    dim: usize,
    ngram_range: [usize; 2],
    #[serde(default = "default_true")]
    sublinear_tf: bool,
    vocabulary: HashMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct ArcticConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    #[serde(default = "default_ln_eps")]
    layer_norm_eps: f32,
    #[serde(default)]
    query_prefix: String,
    #[serde(default = "default_max_seq")]
    default_max_seq_len: usize,
}

fn default_true() -> bool {
    true
}

fn default_ln_eps() -> f32 {
    1e-12
}

fn default_max_seq() -> usize {
    128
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

fn l2_normalize_f32(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f32 = vec.iter().map(|&v| v * v).sum();
    if norm_sq <= 1e-24 {
        return vec![0.0f32; vec.len()];
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    vec.iter().map(|&v| v * inv_norm).collect()
}

fn l2_normalize_int8(vec: &[f32]) -> Vec<i8> {
    let norm_sq: f32 = vec.iter().map(|&v| v * v).sum();
    if norm_sq <= 1e-24 {
        return vec![0i8; vec.len()];
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    vec.iter()
        .map(|&v| {
            ((v * inv_norm).clamp(-1.0, 1.0) * 127.0)
                .round()
                .clamp(-127.0, 127.0) as i8
        })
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

fn read_i8_tensor(data: &[u8]) -> Vec<i8> {
    data.iter().map(|&b| b as i8).collect()
}

fn get_f32(st: &SafeTensors<'_>, name: &str) -> Option<Vec<f32>> {
    let v = st.tensor(name).ok()?;
    if v.dtype() != Dtype::F32 {
        return None;
    }
    Some(read_f32_tensor(v.data()))
}

fn get_i8(st: &SafeTensors<'_>, name: &str) -> Option<Vec<i8>> {
    let v = st.tensor(name).ok()?;
    if v.dtype() != Dtype::I8 {
        return None;
    }
    Some(read_i8_tensor(v.data()))
}

struct QuantLinear {
    q: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
}

impl QuantLinear {
    fn load(st: &SafeTensors<'_>, prefix: &str, out_dim: usize, in_dim: usize) -> Option<Self> {
        let q = get_i8(st, &format!("{prefix}.q"))?;
        let scale = get_f32(st, &format!("{prefix}.scale"))?;
        let bias = get_f32(st, &format!("{prefix}.bias"))?;
        if q.len() != out_dim * in_dim || scale.len() != out_dim || bias.len() != out_dim {
            return None;
        }
        Some(Self {
            q,
            scale,
            bias,
            out_dim,
            in_dim,
        })
    }

    fn forward_batch(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        for t in 0..seq_len {
            let x_row = &x[t * self.in_dim..(t + 1) * self.in_dim];
            let y_row = &mut out[t * self.out_dim..(t + 1) * self.out_dim];
            for (r, y_val) in y_row.iter_mut().enumerate() {
                let q_row = &self.q[r * self.in_dim..(r + 1) * self.in_dim];
                let dot = dot_i8_f32(q_row, x_row);
                *y_val = dot * self.scale[r] + self.bias[r];
            }
        }
        out
    }
}

struct LayerNormWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormWeights {
    fn load(st: &SafeTensors<'_>, prefix: &str, dim: usize) -> Option<Self> {
        let weight = get_f32(st, &format!("{prefix}.weight"))?;
        let bias = get_f32(st, &format!("{prefix}.bias"))?;
        if weight.len() != dim || bias.len() != dim {
            return None;
        }
        Some(Self { weight, bias })
    }

    fn apply_in_place(&self, x: &mut [f32], seq_len: usize, dim: usize, eps: f32) {
        let inv_n = 1.0 / (dim as f32);
        for t in 0..seq_len {
            let row = &mut x[t * dim..(t + 1) * dim];
            let mean = row.iter().copied().sum::<f32>() * inv_n;
            let var = row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_n;
            let inv_std = 1.0 / (var + eps).sqrt();
            for i in 0..dim {
                row[i] = (row[i] - mean) * inv_std * self.weight[i] + self.bias[i];
            }
        }
    }
}

struct BertLayer {
    query: QuantLinear,
    key: QuantLinear,
    value: QuantLinear,
    attn_out: QuantLinear,
    attn_ln: LayerNormWeights,
    ffn_up: QuantLinear,
    ffn_down: QuantLinear,
    ffn_ln: LayerNormWeights,
}

struct ArcticBertWeights {
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    max_pos: usize,
    max_seq: usize,
    ln_eps: f32,
    query_prefix: String,
    vocab: HashMap<String, usize>,
    cls_id: usize,
    sep_id: usize,
    unk_id: usize,
    word_q: Vec<i8>,
    word_scale: Vec<f32>,
    pos_emb: Vec<f32>,
    tt0_emb: Vec<f32>,
    emb_ln: LayerNormWeights,
    layers: Vec<BertLayer>,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_f32_avx2(q: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = q.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    while i + 8 <= n {
        let q64 = _mm_loadl_epi64(q.as_ptr().add(i) as *const __m128i);
        let q32 = _mm256_cvtepi8_epi32(q64);
        let qf = _mm256_cvtepi32_ps(q32);
        let xf = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(qf, xf, acc);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut sum = lanes.iter().sum::<f32>();
    while i < n {
        sum += (q[i] as f32) * x[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_i8_f32(q: &[i8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_i8_f32_avx2(q, x) };
        }
    }
    q.iter()
        .zip(x.iter())
        .map(|(&qv, &xv)| (qv as f32) * xv)
        .sum()
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    if (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
    {
        return true;
    }
    matches!(
        get_general_category(ch),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
    )
}

impl ArcticBertWeights {
    fn try_load(dir: &Path) -> Option<Self> {
        let cfg_path = dir.join("arctic_embed_config.json");
        let vocab_path = dir.join("vocab.txt");
        let st_path = dir.join("arctic_embed_xs_int8.safetensors");
        if !cfg_path.is_file() || !vocab_path.is_file() || !st_path.is_file() {
            return None;
        }
        let cfg_raw = fs::read_to_string(&cfg_path).ok()?;
        let cfg: ArcticConfigJson =
            serde_json::from_str(cfg_raw.trim_start_matches('\u{feff}')).ok()?;
        if cfg.hidden_size == 0
            || cfg.num_attention_heads == 0
            || cfg.hidden_size % cfg.num_attention_heads != 0
        {
            return None;
        }
        let vocab_raw = fs::read_to_string(&vocab_path).ok()?;
        let mut vocab = HashMap::with_capacity(cfg.vocab_size);
        for (idx, line) in vocab_raw.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            vocab.insert(tok.to_string(), idx);
        }
        let cls_id = *vocab.get("[CLS]")?;
        let sep_id = *vocab.get("[SEP]")?;
        let unk_id = *vocab.get("[UNK]")?;

        let st_bytes = fs::read(&st_path).ok()?;
        let st = SafeTensors::deserialize(&st_bytes).ok()?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let word_q = get_i8(&st, "embeddings.word_embeddings.q")?;
        let word_scale = get_f32(&st, "embeddings.word_embeddings.scale")?;
        if word_q.len() != cfg.vocab_size * h || word_scale.len() != cfg.vocab_size {
            return None;
        }
        let pos_emb = get_f32(&st, "embeddings.position_embeddings.weight")?;
        if pos_emb.len() < cfg.max_position_embeddings * h {
            return None;
        }
        let tt_emb = get_f32(&st, "embeddings.token_type_embeddings.weight")?;
        if tt_emb.len() < h {
            return None;
        }
        let tt0_emb = tt_emb[..h].to_vec();
        let emb_ln = LayerNormWeights::load(&st, "embeddings.LayerNorm", h)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{l}");
            layers.push(BertLayer {
                query: QuantLinear::load(&st, &format!("{p}.attention.self.query"), h, h)?,
                key: QuantLinear::load(&st, &format!("{p}.attention.self.key"), h, h)?,
                value: QuantLinear::load(&st, &format!("{p}.attention.self.value"), h, h)?,
                attn_out: QuantLinear::load(&st, &format!("{p}.attention.output.dense"), h, h)?,
                attn_ln: LayerNormWeights::load(&st, &format!("{p}.attention.output.LayerNorm"), h)?,
                ffn_up: QuantLinear::load(&st, &format!("{p}.intermediate.dense"), inter, h)?,
                ffn_down: QuantLinear::load(&st, &format!("{p}.output.dense"), h, inter)?,
                ffn_ln: LayerNormWeights::load(&st, &format!("{p}.output.LayerNorm"), h)?,
            });
        }

        Some(Self {
            hidden_size: h,
            num_heads: cfg.num_attention_heads,
            head_dim: h / cfg.num_attention_heads,
            max_pos: cfg.max_position_embeddings,
            max_seq: cfg.default_max_seq_len.clamp(32, cfg.max_position_embeddings),
            ln_eps: cfg.layer_norm_eps,
            query_prefix: cfg.query_prefix,
            vocab,
            cls_id,
            sep_id,
            unk_id,
            word_q,
            word_scale,
            pos_emb,
            tt0_emb,
            emb_ln,
            layers,
        })
    }

    fn tokenize_capped(&self, text: &str, cap_override: Option<usize>) -> Vec<usize> {
        let lower = text.to_lowercase();
        let mut cleaned = String::with_capacity(lower.len());
        for ch in lower.nfd() {
            if get_general_category(ch) != GeneralCategory::NonspacingMark {
                cleaned.push(ch);
            }
        }
        let mut basic_tokens: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in cleaned.chars() {
            let cp = ch as u32;
            if ch.is_whitespace() || cp == 0 || cp == 0xFFFD {
                if !cur.is_empty() {
                    basic_tokens.push(std::mem::take(&mut cur));
                }
            } else if is_bert_punctuation(ch) {
                if !cur.is_empty() {
                    basic_tokens.push(std::mem::take(&mut cur));
                }
                basic_tokens.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            basic_tokens.push(cur);
        }

        let max_len = cap_override.unwrap_or(self.max_seq).min(self.max_pos);
        let mut ids = Vec::with_capacity(max_len.min(basic_tokens.len() + 4));
        ids.push(self.cls_id);

        for tok in basic_tokens {
            if tok.chars().count() > 100 {
                ids.push(self.unk_id);
                if ids.len() >= max_len - 1 {
                    break;
                }
                continue;
            }
            let char_bounds: Vec<usize> = tok
                .char_indices()
                .map(|(i, _)| i)
                .chain(std::iter::once(tok.len()))
                .collect();
            let mut start_ci = 0usize;
            let mut sub_ids = Vec::new();
            let mut bad = false;
            let mut piece_buf = String::with_capacity(tok.len() + 2);
            while start_ci + 1 < char_bounds.len() {
                let mut end_ci = char_bounds.len() - 1;
                let mut found = None;
                while start_ci < end_ci {
                    let s_byte = char_bounds[start_ci];
                    let e_byte = char_bounds[end_ci];
                    piece_buf.clear();
                    if start_ci > 0 {
                        piece_buf.push_str("##");
                    }
                    piece_buf.push_str(&tok[s_byte..e_byte]);
                    if let Some(&vid) = self.vocab.get(&piece_buf) {
                        found = Some(vid);
                        break;
                    }
                    end_ci -= 1;
                }
                if let Some(vid) = found {
                    sub_ids.push(vid);
                    start_ci = end_ci;
                } else {
                    bad = true;
                    break;
                }
            }
            if bad {
                ids.push(self.unk_id);
            } else {
                ids.extend(sub_ids);
            }
            if ids.len() >= max_len - 1 {
                break;
            }
        }
        if ids.len() >= max_len {
            ids.truncate(max_len - 1);
        }
        ids.push(self.sep_id);
        ids
    }

    #[cfg(test)]
    fn tokenize(&self, text: &str) -> Vec<usize> {
        self.tokenize_capped(text, None)
    }

    fn encode_f32(&self, text: &str, is_query: bool) -> Vec<f32> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return vec![0.0f32; self.hidden_size];
        }
        let ids = if is_query && !self.query_prefix.is_empty() {
            let prefixed = format!("{}{trimmed}", self.query_prefix);
            self.tokenize_capped(&prefixed, Some(self.max_seq))
        } else {
            self.tokenize_capped(trimmed, Some(self.max_seq.min(96)))
        };
        let seq_len = ids.len();
        let h = self.hidden_size;
        let mut x = vec![0.0f32; seq_len * h];
        for (pos, &tid) in ids.iter().enumerate() {
            let safe_tid = tid.min(self.word_scale.len().saturating_sub(1));
            let w_scale = self.word_scale[safe_tid];
            let w_off = safe_tid * h;
            let p_off = pos * h;
            let x_off = pos * h;
            for i in 0..h {
                x[x_off + i] =
                    (self.word_q[w_off + i] as f32) * w_scale + self.pos_emb[p_off + i] + self.tt0_emb[i];
            }
        }
        self.emb_ln.apply_in_place(&mut x, seq_len, h, self.ln_eps);

        let inv_sqrt_d = 1.0 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; seq_len];

        let last_layer = self.layers.len().saturating_sub(1);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_last = layer_idx == last_layer;
            let q_tokens = if is_last { 1 } else { seq_len };
            let q = layer.query.forward_batch(&x[..q_tokens * h], q_tokens);
            let k = layer.key.forward_batch(&x, seq_len);
            let v = layer.value.forward_batch(&x, seq_len);

            let mut ctx = vec![0.0f32; q_tokens * h];
            for head in 0..self.num_heads {
                let h_off = head * self.head_dim;
                for i in 0..q_tokens {
                    let q_slice = &q[i * h + h_off..i * h + h_off + self.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..seq_len {
                        let k_slice = &k[j * h + h_off..j * h + h_off + self.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..self.head_dim {
                            dot += q_slice[d] * k_slice[d];
                        }
                        let s = dot * inv_sqrt_d;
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
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let out_slice = &mut ctx[i * h + h_off..i * h + h_off + self.head_dim];
                    for j in 0..seq_len {
                        let p = scores[j] * inv_sum;
                        let v_slice = &v[j * h + h_off..j * h + h_off + self.head_dim];
                        for d in 0..self.head_dim {
                            out_slice[d] += p * v_slice[d];
                        }
                    }
                }
            }

            let attn_proj = layer.attn_out.forward_batch(&ctx, q_tokens);
            let active_len = q_tokens * h;
            for i in 0..active_len {
                x[i] += attn_proj[i];
            }
            layer
                .attn_ln
                .apply_in_place(&mut x[..active_len], q_tokens, h, self.ln_eps);

            let mut inter = layer.ffn_up.forward_batch(&x[..active_len], q_tokens);
            for val in &mut inter {
                *val = gelu_f32(*val);
            }
            let ffn_proj = layer.ffn_down.forward_batch(&inter, q_tokens);
            for i in 0..active_len {
                x[i] += ffn_proj[i];
            }
            layer
                .ffn_ln
                .apply_in_place(&mut x[..active_len], q_tokens, h, self.ln_eps);
        }

        l2_normalize_f32(&x[..h])
    }
}

struct SvdWeights {
    vocab_size: usize,
    ngram_range: (usize, usize),
    sublinear_tf: bool,
    vocabulary: HashMap<String, usize>,
    idf: Vec<f32>,
    components: Vec<f32>,
}

enum EmbedderBackend {
    ArcticBert(ArcticBertWeights),
    Svd(SvdWeights),
    HashFallback,
}

pub struct CompactVectorEmbedder {
    dim: usize,
    mode: String,
    backend: EmbedderBackend,
}

impl CompactVectorEmbedder {
    pub fn from_svd_dir(model_dir: Option<&Path>) -> Self {
        if let Some(dir) = model_dir {
            if let Some(arctic) = ArcticBertWeights::try_load(dir) {
                let dim = arctic.hidden_size;
                return Self {
                    dim,
                    mode: format!("arctic_embed_xs_{dim}d_int8"),
                    backend: EmbedderBackend::ArcticBert(arctic),
                };
            }
            if let Some(loaded) = Self::try_load_svd(dir) {
                return loaded;
            }
        }
        Self {
            dim: 128,
            mode: "hash_fallback_128d".to_string(),
            backend: EmbedderBackend::HashFallback,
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
            backend: EmbedderBackend::Svd(SvdWeights {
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

    pub fn is_neural_semantic(&self) -> bool {
        matches!(self.backend, EmbedderBackend::ArcticBert(_))
    }

    pub fn encode_f32(&self, text: &str) -> Vec<f32> {
        self.encode_internal_f32(text, false)
    }

    pub fn encode_query_f32(&self, query: &str) -> Vec<f32> {
        self.encode_internal_f32(query, true)
    }

    pub fn encode_int8(&self, text: &str) -> Vec<i8> {
        let dense = self.encode_internal_f32(text, false);
        l2_normalize_int8(&dense)
    }

    pub fn encode_query_int8(&self, query: &str) -> Vec<i8> {
        let dense = self.encode_internal_f32(query, true);
        l2_normalize_int8(&dense)
    }

    fn encode_internal_f32(&self, text: &str, is_query: bool) -> Vec<f32> {
        match &self.backend {
            EmbedderBackend::ArcticBert(bert) => bert.encode_f32(text, is_query),
            EmbedderBackend::Svd(svd) => {
                let terms = tokenize_ngrams(text, svd.ngram_range.0, svd.ngram_range.1);
                if terms.is_empty() {
                    return vec![0.0f32; self.dim];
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
                    return vec![0.0f32; self.dim];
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
                    return vec![0.0f32; self.dim];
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
                l2_normalize_f32(&dense)
            }
            EmbedderBackend::HashFallback => {
                let terms = tokenize_ngrams(text, 1, 2);
                if terms.is_empty() {
                    return vec![0.0f32; self.dim];
                }
                let mut dense = vec![0.0f32; self.dim];
                for term in terms {
                    let hash = blake3::hash(term.as_bytes());
                    let b = hash.as_bytes();
                    let idx = (u16::from_le_bytes([b[0], b[1]]) as usize) % self.dim;
                    let sign = if (b[2] & 1) == 0 { 1.0f32 } else { -1.0f32 };
                    dense[idx] += sign;
                }
                l2_normalize_f32(&dense)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[derive(Deserialize)]
    struct GoldenVec {
        kind: String,
        text: String,
        token_ids: Vec<usize>,
        embedding_f32: Vec<f32>,
    }

    #[test]
    fn arctic_embed_xs_matches_python_fp32_golden_parity() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/arctic_embed_xs");
        let golden_path = dir.join("arctic_embed_golden.json");
        if !golden_path.is_file() {
            return;
        }
        let emb = CompactVectorEmbedder::from_svd_dir(Some(&dir));
        assert!(emb.is_neural_semantic());
        assert_eq!(emb.dim(), 384);

        let golden: Vec<GoldenVec> =
            serde_json::from_str(&fs::read_to_string(&golden_path).expect("golden")).expect("json");
        let EmbedderBackend::ArcticBert(ref bert) = emb.backend else {
            panic!("expected arctic bert backend");
        };
        for item in &golden {
            let ids = bert.tokenize(&item.text);
            assert_eq!(ids, item.token_ids, "token mismatch for {}", item.text);
            let pred = bert.encode_f32(&item.text, false);
            assert_eq!(pred.len(), item.embedding_f32.len());
            let cos: f32 = pred
                .iter()
                .zip(item.embedding_f32.iter())
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                cos > 0.992,
                "low cosine parity {cos:.4} for [{}] {}",
                item.kind,
                item.text
            );
        }

        let q = emb.encode_query_f32("electricity utility bill payment receipt");
        let d_rel = emb.encode_f32("Meralco Statement of Account kilowatt hours electricity charges");
        let d_irr = emb.encode_f32("Software engineer resume Rust distributed systems");
        let sim_rel: f32 = q.iter().zip(d_rel.iter()).map(|(a, b)| a * b).sum();
        let sim_irr: f32 = q.iter().zip(d_irr.iter()).map(|(a, b)| a * b).sum();
        assert!(sim_rel > sim_irr + 0.15, "rel={sim_rel:.4} irr={sim_irr:.4}");
    }
}
