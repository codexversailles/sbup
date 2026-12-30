use std::collections::HashMap;
use std::fs;
use std::path::Path;

use candle_core::{Device, Tensor};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("invalid tensor shape or dtype for {0}")]
    InvalidTensor(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderConfigV2 {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_hidden: usize,
    pub copy_dim: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_embeddings: bool,
    #[serde(default = "default_confidence_threshold")]
    pub confidence_threshold: f32,
}

fn default_confidence_threshold() -> f32 {
    0.45
}

impl Default for DecoderConfigV2 {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            d_model: 192,
            n_layers: 4,
            n_heads: 6,
            ffn_hidden: 512,
            copy_dim: 128,
            max_seq_len: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            tie_embeddings: true,
            confidence_threshold: 0.45,
        }
    }
}

impl DecoderConfigV2 {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

struct LayerWeights {
    norm1_w: Vec<f32>,
    q_proj_w: Vec<f32>,
    k_proj_w: Vec<f32>,
    v_proj_w: Vec<f32>,
    o_proj_w: Vec<f32>,
    match_bias: Vec<f32>,
    next_match_bias: Vec<f32>,
    norm2_w: Vec<f32>,
    w_gate_w: Vec<f32>,
    w_up_w: Vec<f32>,
    w_down_w: Vec<f32>,
}

pub struct DecodeCache {
    kv_layers: Vec<(Vec<f32>, Vec<f32>)>,
    cur_len: usize,
    k_prefix_flat: Vec<f32>,
    prefix_ids: Vec<u16>,
    prefix_lstrip_ids: Vec<u16>,
    prefix_match_ids: Vec<i32>,
    k_slots_flat: Vec<f32>,
    slot_digit_ids: Vec<u16>,
}

pub struct SlotPointerDecoderV2 {
    cfg: DecoderConfigV2,
    tok_emb: Vec<f32>,
    seg_emb: Vec<f32>,
    slot_type_emb: Vec<f32>,
    slot_feat_proj: Vec<f32>,
    match_emb: Vec<f32>,
    lm_head_w: Vec<f32>,
    layers: Vec<LayerWeights>,
    final_norm_w: Vec<f32>,
    copy_q_w: Vec<f32>,
    copy_q_lstrip_w: Vec<f32>,
    copy_k_w: Vec<f32>,
    slot_q_w: Vec<f32>,
    slot_k_w: Vec<f32>,
    copy_gate_w: Vec<f32>,
    copy_gate_b: Vec<f32>,
    copy_shift_bias: f32,
    copy_shift_bias_lstrip: f32,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    lstrip_map: Vec<u16>,
    match_map: Vec<i32>,
}

fn decode_f32_slice(raw: &[u8]) -> Result<Vec<f32>, ModelError> {
    if raw.len() % 4 != 0 {
        return Err(ModelError::InvalidTensor("f32 byte alignment".to_string()));
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn load_vec_f32(
    tensors: &HashMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>), ModelError> {
    let q_name = format!("{name}.qweight");
    let s_name = format!("{name}.scale");
    if let (Some((q_dt, q_shape, q_bytes)), Some((s_dt, s_shape, s_bytes))) =
        (tensors.get(&q_name), tensors.get(&s_name))
    {
        if *q_dt != Dtype::I8 || *s_dt != Dtype::F32 || q_shape.len() != 2 || s_shape.len() != 1 {
            return Err(ModelError::InvalidTensor(name.to_string()));
        }
        let rows = q_shape[0];
        let cols = q_shape[1];
        if s_shape[0] != rows || q_bytes.len() != rows * cols {
            return Err(ModelError::InvalidTensor(name.to_string()));
        }
        let scales = decode_f32_slice(s_bytes)?;
        let mut deq = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let sc = scales[r];
            let base = r * cols;
            for c in 0..cols {
                let q = q_bytes[base + c] as i8;
                deq.push((q as f32) * sc);
            }
        }
        return Ok((vec![rows, cols], deq));
    }

    let Some((dt, shape, bytes)) = tensors.get(name) else {
        return Err(ModelError::MissingTensor(name.to_string()));
    };
    if *dt != Dtype::F32 {
        return Err(ModelError::InvalidTensor(name.to_string()));
    }
    let vals = decode_f32_slice(bytes)?;
    Ok((shape.clone(), vals))
}

fn validate_candle_tensor_shape(vals: &[f32], shape: &[usize]) -> Result<(), ModelError> {
    let _t = Tensor::from_slice(vals, shape, &Device::Cpu)?;
    Ok(())
}

fn precompute_rope_tables(head_dim: usize, max_seq_len: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos_vals = Vec::with_capacity(max_seq_len * half);
    let mut sin_vals = Vec::with_capacity(max_seq_len * half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    for pos in 0..max_seq_len {
        let p = pos as f64;
        for &freq in &inv_freq {
            let ang = p * freq;
            cos_vals.push(ang.cos() as f32);
            sin_vals.push(ang.sin() as f32);
        }
    }
    (cos_vals, sin_vals)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    let n32 = n & !31;
    while i < n32 {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), acc3);
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n4 = n & !3;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_f32_avx2(x: &[f32], w: &[f32], n_out: usize, n_in: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let px = x.as_ptr();
    let pw = w.as_ptr();
    let n8 = n_in & !7;
    let mut r = 0usize;
    while r + 4 <= n_out {
        let r0 = pw.add(r * n_in);
        let r1 = pw.add((r + 1) * n_in);
        let r2 = pw.add((r + 2) * n_in);
        let r3 = pw.add((r + 3) * n_in);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < n8 {
            let vx = _mm256_loadu_ps(px.add(i));
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r0.add(i)), a0);
            a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r1.add(i)), a1);
            a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r2.add(i)), a2);
            a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(r3.add(i)), a3);
            i += 8;
        }
        let hsum = |v: __m256| -> f32 {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s128 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s128);
            let sm = _mm_add_ps(s128, sh);
            let sh2 = _mm_movehl_ps(sm, sm);
            _mm_cvtss_f32(_mm_add_ss(sm, sh2))
        };
        let mut s0 = hsum(a0);
        let mut s1 = hsum(a1);
        let mut s2 = hsum(a2);
        let mut s3 = hsum(a3);
        while i < n_in {
            let xv = *px.add(i);
            s0 += xv * *r0.add(i);
            s1 += xv * *r1.add(i);
            s2 += xv * *r2.add(i);
            s3 += xv * *r3.add(i);
            i += 1;
        }
        *out.get_unchecked_mut(r) = s0;
        *out.get_unchecked_mut(r + 1) = s1;
        *out.get_unchecked_mut(r + 2) = s2;
        *out.get_unchecked_mut(r + 3) = s3;
        r += 4;
    }
    while r < n_out {
        let row = w.get_unchecked(r * n_in..(r + 1) * n_in);
        *out.get_unchecked_mut(r) = dot_f32_avx2(x, row);
        r += 1;
    }
}

fn matmul_rows_par(x: &[f32], seq_len: usize, n_in: usize, w: &[f32], n_out: usize, out: &mut [f32]) {
    if seq_len < 16 {
        for s in 0..seq_len {
            matvec_f32(
                &x[s * n_in..(s + 1) * n_in],
                w,
                n_out,
                n_in,
                &mut out[s * n_out..(s + 1) * n_out],
            );
        }
        return;
    }
    let chunk_rows = (seq_len + 3) / 4;
    std::thread::scope(|scope| {
        for (c_idx, out_chunk) in out.chunks_mut(chunk_rows * n_out).enumerate() {
            let start_row = c_idx * chunk_rows;
            let rows = out_chunk.len() / n_out;
            let x_slice = &x[start_row * n_in..(start_row + rows) * n_in];
            scope.spawn(move || {
                for r in 0..rows {
                    matvec_f32(
                        &x_slice[r * n_in..(r + 1) * n_in],
                        w,
                        n_out,
                        n_in,
                        &mut out_chunk[r * n_out..(r + 1) * n_out],
                    );
                }
            });
        }
    });
}

#[inline]
fn matvec_f32(x: &[f32], w: &[f32], n_out: usize, n_in: usize, out: &mut [f32]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { matvec_f32_avx2(x, w, n_out, n_in, out) };
            return;
        }
    }
    for r in 0..n_out {
        let row = &w[r * n_in..(r + 1) * n_in];
        out[r] = dot_f32_scalar(x, row);
    }
}

#[inline]
fn rms_norm_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean_sq = dot_f32(x, x) / (n as f32);
    let inv = 1.0f32 / (mean_sq + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

fn rms_norm_rows(x: &[f32], seq_len: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    for s in 0..seq_len {
        let base = s * d;
        rms_norm_slice(&x[base..base + d], w, eps, &mut out[base..base + d]);
    }
}

#[inline]
fn apply_rope_inplace(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x1 * c - x2 * s;
        vec[i + half] = x1 * s + x2 * c;
    }
}

#[inline]
fn softmax_inplace(vals: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

fn softmax_slice(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let e = ((v - max_v) as f64).exp();
        sum += e;
        probs.push(e as f32);
    }
    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

impl SlotPointerDecoderV2 {
    pub fn load_safetensors(
        weights_path: &Path,
        cfg: DecoderConfigV2,
        lstrip_map: Vec<u16>,
        match_map: Vec<i32>,
    ) -> Result<Self, ModelError> {
        let raw_bytes = fs::read(weights_path)?;
        let st = SafeTensors::deserialize(&raw_bytes)?;
        let mut map: HashMap<String, (Dtype, Vec<usize>, Vec<u8>)> = HashMap::new();
        for (name, view) in st.tensors() {
            map.insert(
                name.to_string(),
                (view.dtype(), view.shape().to_vec(), view.data().to_vec()),
            );
        }

        let d = cfg.d_model;
        let f = cfg.ffn_hidden;
        let (_, tok_emb) = load_vec_f32(&map, "tok_emb.weight")?;
        validate_candle_tensor_shape(&tok_emb, &[cfg.vocab_size, d])?;
        let (_, seg_emb) = load_vec_f32(&map, "seg_emb.weight")?;
        let (_, slot_type_emb) = load_vec_f32(&map, "slot_type_emb.weight")?;
        let (_, slot_feat_proj) = load_vec_f32(&map, "slot_feat_proj.weight")?;
        let (_, match_emb) = load_vec_f32(&map, "match_emb")?;
        let lm_head_w = if cfg.tie_embeddings {
            tok_emb.clone()
        } else {
            load_vec_f32(&map, "lm_head.weight")?.1
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let (_, norm1_w) = load_vec_f32(&map, &format!("layers.{i}.norm1.weight"))?;
            let (_, q_proj_w) = load_vec_f32(&map, &format!("layers.{i}.attn.q_proj.weight"))?;
            let (_, k_proj_w) = load_vec_f32(&map, &format!("layers.{i}.attn.k_proj.weight"))?;
            let (_, v_proj_w) = load_vec_f32(&map, &format!("layers.{i}.attn.v_proj.weight"))?;
            let (_, o_proj_w) = load_vec_f32(&map, &format!("layers.{i}.attn.o_proj.weight"))?;
            let (_, match_bias) = load_vec_f32(&map, &format!("layers.{i}.attn.match_bias"))?;
            let (_, next_match_bias) =
                load_vec_f32(&map, &format!("layers.{i}.attn.next_match_bias"))?;
            let (_, norm2_w) = load_vec_f32(&map, &format!("layers.{i}.norm2.weight"))?;
            let (_, w_gate_w) = load_vec_f32(&map, &format!("layers.{i}.mlp.w_gate.weight"))?;
            let (_, w_up_w) = load_vec_f32(&map, &format!("layers.{i}.mlp.w_up.weight"))?;
            let (_, w_down_w) = load_vec_f32(&map, &format!("layers.{i}.mlp.w_down.weight"))?;
            validate_candle_tensor_shape(&q_proj_w, &[d, d])?;
            validate_candle_tensor_shape(&w_gate_w, &[f, d])?;
            layers.push(LayerWeights {
                norm1_w,
                q_proj_w,
                k_proj_w,
                v_proj_w,
                o_proj_w,
                match_bias,
                next_match_bias,
                norm2_w,
                w_gate_w,
                w_up_w,
                w_down_w,
            });
        }

        let (_, final_norm_w) = load_vec_f32(&map, "final_norm.weight")?;
        let (_, copy_q_w) = load_vec_f32(&map, "copy_q.weight")?;
        let (_, copy_q_lstrip_w) = load_vec_f32(&map, "copy_q_lstrip.weight")?;
        let (_, copy_k_w) = load_vec_f32(&map, "copy_k.weight")?;
        let (_, slot_q_w) = load_vec_f32(&map, "slot_q.weight")?;
        let (_, slot_k_w) = load_vec_f32(&map, "slot_k.weight")?;
        let (_, copy_gate_w) = load_vec_f32(&map, "copy_gate.weight")?;
        let (_, copy_gate_b) = load_vec_f32(&map, "copy_gate.bias")?;
        let (_, csb) = load_vec_f32(&map, "copy_shift_bias")?;
        let (_, csbl) = load_vec_f32(&map, "copy_shift_bias_lstrip")?;
        let copy_shift_bias = *csb
            .first()
            .ok_or_else(|| ModelError::InvalidTensor("copy_shift_bias".to_string()))?;
        let copy_shift_bias_lstrip = *csbl
            .first()
            .ok_or_else(|| ModelError::InvalidTensor("copy_shift_bias_lstrip".to_string()))?;
        let (rope_cos, rope_sin) =
            precompute_rope_tables(cfg.head_dim(), cfg.max_seq_len, cfg.rope_theta);

        Ok(Self {
            cfg,
            tok_emb,
            seg_emb,
            slot_type_emb,
            slot_feat_proj,
            match_emb,
            lm_head_w,
            layers,
            final_norm_w,
            copy_q_w,
            copy_q_lstrip_w,
            copy_k_w,
            slot_q_w,
            slot_k_w,
            copy_gate_w,
            copy_gate_b,
            copy_shift_bias,
            copy_shift_bias_lstrip,
            rope_cos,
            rope_sin,
            lstrip_map,
            match_map,
        })
    }

    pub fn new_zero_for_test(
        cfg: DecoderConfigV2,
        lstrip_map: Vec<u16>,
        match_map: Vec<i32>,
    ) -> Result<Self, ModelError> {
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let f = cfg.ffn_hidden;
        let c = cfg.copy_dim;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                norm1_w: vec![1.0f32; d],
                q_proj_w: vec![0.0f32; d * d],
                k_proj_w: vec![0.0f32; d * d],
                v_proj_w: vec![0.0f32; d * d],
                o_proj_w: vec![0.0f32; d * d],
                match_bias: vec![0.0f32; cfg.n_heads],
                next_match_bias: vec![0.0f32; cfg.n_heads],
                norm2_w: vec![1.0f32; d],
                w_gate_w: vec![0.0f32; f * d],
                w_up_w: vec![0.0f32; f * d],
                w_down_w: vec![0.0f32; d * f],
            });
        }
        let (rope_cos, rope_sin) =
            precompute_rope_tables(cfg.head_dim(), cfg.max_seq_len, cfg.rope_theta);
        Ok(Self {
            cfg,
            tok_emb: vec![0.0f32; v * d],
            seg_emb: vec![0.0f32; 2 * d],
            slot_type_emb: vec![0.0f32; 2 * d],
            slot_feat_proj: vec![0.0f32; d * 2],
            match_emb: vec![0.0f32; d],
            lm_head_w: vec![0.0f32; v * d],
            layers,
            final_norm_w: vec![1.0f32; d],
            copy_q_w: vec![0.0f32; c * d],
            copy_q_lstrip_w: vec![0.0f32; c * d],
            copy_k_w: vec![0.0f32; c * d],
            slot_q_w: vec![0.0f32; c * d],
            slot_k_w: vec![0.0f32; c * d],
            copy_gate_w: vec![0.0f32; 4 * d],
            copy_gate_b: vec![1.0f32, -0.5, -0.5, 0.5],
            copy_shift_bias: 2.0,
            copy_shift_bias_lstrip: 2.0,
            rope_cos,
            rope_sin,
            lstrip_map,
            match_map,
        })
    }

    pub fn config(&self) -> &DecoderConfigV2 {
        &self.cfg
    }

    #[inline]
    fn match_bucket(&self, tid: u16) -> i32 {
        self.match_map.get(usize::from(tid)).copied().unwrap_or(-1)
    }

    #[inline]
    fn lstrip_tok(&self, tid: u16) -> u16 {
        self.lstrip_map
            .get(usize::from(tid))
            .copied()
            .unwrap_or(tid)
    }

    fn extract_slot_spans(ids: &[u16], cpl: usize) -> Vec<(usize, usize, usize, u16, usize)> {
        let mut spans = Vec::new();
        let n = ids.len();
        let mut seg_start = cpl;
        let mut i = cpl;
        while i < n {
            let tok_i = ids[i];
            if tok_i == 4094 {
                break;
            }
            if tok_i == 10 || tok_i == 58 {
                seg_start = i + 1;
                i += 1;
                continue;
            }
            if i + 2 < n
                && tok_i == 61
                && (ids[i + 1] == 70 || ids[i + 1] == 68)
                && (48..=57).contains(&ids[i + 2])
                && ids[i + 2] != 4094
            {
                let s = seg_start;
                let e = i.max(s + 1);
                let is_file = if ids[i + 1] == 70 { 1usize } else { 0usize };
                spans.push((s, e, i + 2, ids[i + 2], is_file));
                seg_start = i + 3;
                i += 3;
                continue;
            }
            i += 1;
        }
        spans
    }

    fn pointer_log_probs_vec(
        &self,
        h_last: &[f32],
        k_prefix_flat: &[f32],
        prefix_ids: &[u16],
        prefix_lstrip_ids: &[u16],
        k_slots_flat: &[f32],
        slot_digit_ids: &[u16],
        next_match_prefix: &[f32],
        full_log_probs: bool,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let c = self.cfg.copy_dim;
        let v = self.cfg.vocab_size;
        let copy_scale = 1.0f32 / (c as f32).sqrt();

        let mut q_exact = vec![0.0f32; c];
        let mut q_lstrip = vec![0.0f32; c];
        matvec_f32(h_last, &self.copy_q_w, c, d, &mut q_exact);
        matvec_f32(h_last, &self.copy_q_lstrip_w, c, d, &mut q_lstrip);

        let cpl = prefix_ids.len();
        let mut sc_exact = vec![0.0f32; cpl];
        let mut sc_lstrip = vec![0.0f32; cpl];
        for j in 0..cpl {
            let kp = &k_prefix_flat[j * c..(j + 1) * c];
            let nm = next_match_prefix[j];
            sc_exact[j] = dot_f32(&q_exact, kp) * copy_scale + self.copy_shift_bias * nm;
            sc_lstrip[j] = dot_f32(&q_lstrip, kp) * copy_scale + self.copy_shift_bias_lstrip * nm;
        }
        softmax_inplace(&mut sc_exact);
        softmax_inplace(&mut sc_lstrip);

        let mut vocab_logits = vec![0.0f32; v];
        matvec_f32(h_last, &self.lm_head_w, v, d, &mut vocab_logits);
        softmax_inplace(&mut vocab_logits);

        let mut gate_logits = [0.0f32; 4];
        matvec_f32(h_last, &self.copy_gate_w, 4, d, &mut gate_logits);
        for g in 0..4 {
            gate_logits[g] += self.copy_gate_b[g];
        }
        let gates = softmax_slice(&gate_logits);

        let g0 = gates[0];
        let g1 = gates[1];
        let g2 = gates[2];
        let g3 = gates[3];
        let mut probs = vec![0.0f32; v];
        for i in 0..v {
            probs[i] = g0 * vocab_logits[i];
        }
        for (&tid, &a) in prefix_ids.iter().zip(sc_exact.iter()) {
            let idx = usize::from(tid);
            if idx < v {
                probs[idx] += g1 * a;
            }
        }
        for (&tid, &a) in prefix_lstrip_ids.iter().zip(sc_lstrip.iter()) {
            let idx = usize::from(tid);
            if idx < v {
                probs[idx] += g2 * a;
            }
        }

        if !slot_digit_ids.is_empty() {
            let mut q_slot = vec![0.0f32; c];
            matvec_f32(h_last, &self.slot_q_w, c, d, &mut q_slot);
            let mut sc_slot = vec![0.0f32; slot_digit_ids.len()];
            for s in 0..slot_digit_ids.len() {
                let ks = &k_slots_flat[s * c..(s + 1) * c];
                sc_slot[s] = dot_f32(&q_slot, ks) * copy_scale;
            }
            softmax_inplace(&mut sc_slot);
            for (&tid, &a) in slot_digit_ids.iter().zip(sc_slot.iter()) {
                let idx = usize::from(tid);
                if idx < v {
                    probs[idx] += g3 * a;
                }
            }
        }

        if full_log_probs {
            for p in &mut probs {
                *p = p.max(1e-9).ln();
            }
        } else {
            for p in &mut probs {
                *p = p.max(1e-9);
            }
        }
        probs
    }

    pub fn prefill(
        &self,
        prompt_ids: &[u16],
        copy_prefix_len: usize,
    ) -> Result<(Vec<f32>, DecodeCache), ModelError> {
        let seq_len = prompt_ids.len();
        if seq_len > self.cfg.max_seq_len {
            return Err(ModelError::InvalidTensor(format!(
                "sequence length {seq_len} exceeds max_seq_len {}",
                self.cfg.max_seq_len
            )));
        }
        let d = self.cfg.d_model;
        let c = self.cfg.copy_dim;
        let n_heads = self.cfg.n_heads;
        let head_dim = self.cfg.head_dim();
        let half = head_dim / 2;
        let eps = self.cfg.rms_norm_eps as f32;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let max_seq = self.cfg.max_seq_len;
        let head_stride = max_seq * head_dim;

        let cpl = copy_prefix_len.max(1).min(seq_len);
        let prefix_ids = prompt_ids[..cpl].to_vec();
        let prefix_match_ids: Vec<i32> = prefix_ids
            .iter()
            .map(|&id| self.match_bucket(id))
            .collect();
        let prefix_lstrip_ids: Vec<u16> = prefix_ids
            .iter()
            .map(|&id| self.lstrip_tok(id))
            .collect();
        let spans = Self::extract_slot_spans(prompt_ids, cpl);

        let mut cross_match = vec![0.0f32; seq_len * cpl];
        let mut next_match = vec![0.0f32; seq_len * cpl];
        let mut has_match = vec![0.0f32; seq_len];
        for i in cpl..seq_len {
            let row = i * cpl;
            let mi = self.match_bucket(prompt_ids[i]);
            if mi >= 0 {
                let mut any_m = false;
                for (j, &mj) in prefix_match_ids.iter().enumerate() {
                    if mj == mi {
                        cross_match[row + j] = 1.0;
                        any_m = true;
                    }
                }
                if any_m {
                    has_match[i] = 1.0;
                }
            }
            if prompt_ids[i] < 4088 && cpl > 1 {
                let ls_i = self.lstrip_tok(prompt_ids[i]);
                for j in 1..cpl {
                    if prefix_lstrip_ids[j - 1] == ls_i {
                        next_match[row + j] = 1.0;
                    }
                }
            }
        }

        let mut h = vec![0.0f32; seq_len * d];
        for i in 0..seq_len {
            let tid = usize::from(prompt_ids[i]);
            let seg = if i >= cpl { 1 } else { 0 };
            let hm = has_match[i];
            let dst = &mut h[i * d..(i + 1) * d];
            let te = &self.tok_emb[tid * d..(tid + 1) * d];
            let se = &self.seg_emb[seg * d..(seg + 1) * d];
            if hm != 0.0 {
                for j in 0..d {
                    dst[j] = te[j] + se[j] + self.match_emb[j];
                }
            } else {
                for j in 0..d {
                    dst[j] = te[j] + se[j];
                }
            }
        }

        for &(s, e, dpos, _tid, is_file) in &spans {
            let mut alnum_cnt = 0usize;
            let mut match_cnt = 0.0f32;
            for p in s..e {
                if self.match_bucket(prompt_ids[p]) >= 0 {
                    alnum_cnt += 1;
                }
                match_cnt += has_match[p];
            }
            let frac = if alnum_cnt > 0 {
                match_cnt / (alnum_cnt as f32)
            } else {
                0.0
            };
            let cnt_norm = (match_cnt / 6.0).min(1.0);
            let dst = &mut h[dpos * d..(dpos + 1) * d];
            let st_row = &self.slot_type_emb[is_file * d..(is_file + 1) * d];
            for j in 0..d {
                let p_val = self.slot_feat_proj[j * 2] * frac
                    + self.slot_feat_proj[j * 2 + 1] * cnt_norm;
                dst[j] += p_val + st_row[j];
            }
        }

        let mut kv_layers = Vec::with_capacity(self.layers.len());
        let mut norm_buf = vec![0.0f32; seq_len * d];
        let mut q_flat = vec![0.0f32; seq_len * d];
        let mut k_flat = vec![0.0f32; seq_len * d];
        let mut v_flat = vec![0.0f32; seq_len * d];
        let mut attn_merged = vec![0.0f32; seq_len * d];
        let mut o_out = vec![0.0f32; seq_len * d];
        let f = self.cfg.ffn_hidden;
        let mut gate_buf = vec![0.0f32; seq_len * f];
        let mut up_buf = vec![0.0f32; seq_len * f];
        let mut mlp_out = vec![0.0f32; seq_len * d];
        let mut scores_buf = vec![0.0f32; seq_len];

        for layer in &self.layers {
            rms_norm_rows(&h, seq_len, d, &layer.norm1_w, eps, &mut norm_buf);
            matmul_rows_par(&norm_buf, seq_len, d, &layer.q_proj_w, d, &mut q_flat);
            matmul_rows_par(&norm_buf, seq_len, d, &layer.k_proj_w, d, &mut k_flat);
            matmul_rows_par(&norm_buf, seq_len, d, &layer.v_proj_w, d, &mut v_flat);

            let mut k_cache = vec![0.0f32; n_heads * head_stride];
            let mut v_cache = vec![0.0f32; n_heads * head_stride];
            for pos in 0..seq_len {
                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                for hd in 0..n_heads {
                    let src_off = pos * d + hd * head_dim;
                    apply_rope_inplace(&mut q_flat[src_off..src_off + head_dim], cos, sin);
                    apply_rope_inplace(&mut k_flat[src_off..src_off + head_dim], cos, sin);
                    let dst_off = hd * head_stride + pos * head_dim;
                    k_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&k_flat[src_off..src_off + head_dim]);
                    v_cache[dst_off..dst_off + head_dim]
                        .copy_from_slice(&v_flat[src_off..src_off + head_dim]);
                }
            }

            attn_merged.fill(0.0);
            for hd in 0..n_heads {
                let mb = layer.match_bias[hd];
                let nb = layer.next_match_bias[hd];
                let k_head = &k_cache[hd * head_stride..hd * head_stride + seq_len * head_dim];
                let v_head = &v_cache[hd * head_stride..hd * head_stride + seq_len * head_dim];
                for i in 0..seq_len {
                    let q_vec = &q_flat[i * d + hd * head_dim..i * d + (hd + 1) * head_dim];
                    let sc = &mut scores_buf[..=i];
                    let cm_row = i * cpl;
                    let cpl_lim = cpl.min(i + 1);
                    for j in 0..=i {
                        let k_vec = &k_head[j * head_dim..(j + 1) * head_dim];
                        let mut s = dot_f32(q_vec, k_vec) * attn_scale;
                        if j < cpl_lim {
                            s += mb * cross_match[cm_row + j] + nb * next_match[cm_row + j];
                        }
                        sc[j] = s;
                    }
                    softmax_inplace(sc);
                    let out_vec =
                        &mut attn_merged[i * d + hd * head_dim..i * d + (hd + 1) * head_dim];
                    for j in 0..=i {
                        let w_j = sc[j];
                        let v_vec = &v_head[j * head_dim..(j + 1) * head_dim];
                        for dim in 0..head_dim {
                            out_vec[dim] += w_j * v_vec[dim];
                        }
                    }
                }
            }

            matmul_rows_par(&attn_merged, seq_len, d, &layer.o_proj_w, d, &mut o_out);
            for idx in 0..h.len() {
                h[idx] += o_out[idx];
            }

            rms_norm_rows(&h, seq_len, d, &layer.norm2_w, eps, &mut norm_buf);
            matmul_rows_par(&norm_buf, seq_len, d, &layer.w_gate_w, f, &mut gate_buf);
            matmul_rows_par(&norm_buf, seq_len, d, &layer.w_up_w, f, &mut up_buf);
            for idx in 0..gate_buf.len() {
                let g = gate_buf[idx];
                gate_buf[idx] = (g / (1.0f32 + (-g).exp())) * up_buf[idx];
            }
            matmul_rows_par(&gate_buf, seq_len, f, &layer.w_down_w, d, &mut mlp_out);
            for idx in 0..h.len() {
                h[idx] += mlp_out[idx];
            }

            kv_layers.push((k_cache, v_cache));
        }

        let mut h_final = vec![0.0f32; seq_len * d];
        rms_norm_rows(&h, seq_len, d, &self.final_norm_w, eps, &mut h_final);

        let mut k_prefix_flat = vec![0.0f32; cpl * c];
        for j in 0..cpl {
            matvec_f32(
                &h_final[j * d..(j + 1) * d],
                &self.copy_k_w,
                c,
                d,
                &mut k_prefix_flat[j * c..(j + 1) * c],
            );
        }

        let mut k_slots_flat = Vec::with_capacity(spans.len() * c);
        let mut slot_digit_ids = Vec::with_capacity(spans.len());
        if !spans.is_empty() {
            let mut pooled = vec![0.0f32; d];
            let mut slot_k_row = vec![0.0f32; c];
            for &(s, e, dpos, tid, is_file) in &spans {
                pooled.fill(0.0);
                let inv_len = 1.0f32 / ((e - s) as f32);
                for p in s..e {
                    let row = &h_final[p * d..(p + 1) * d];
                    for dim in 0..d {
                        pooled[dim] += row[dim] * inv_len;
                    }
                }
                let d_row = &h_final[dpos * d..(dpos + 1) * d];
                let t_row = &self.slot_type_emb[is_file * d..(is_file + 1) * d];
                for dim in 0..d {
                    pooled[dim] += d_row[dim] + t_row[dim];
                }
                matvec_f32(&pooled, &self.slot_k_w, c, d, &mut slot_k_row);
                k_slots_flat.extend_from_slice(&slot_k_row);
                slot_digit_ids.push(tid);
            }
        }

        let last_next = &next_match[(seq_len - 1) * cpl..seq_len * cpl];
        let h_last = &h_final[(seq_len - 1) * d..seq_len * d];
        let lp = self.pointer_log_probs_vec(
            h_last,
            &k_prefix_flat,
            &prefix_ids,
            &prefix_lstrip_ids,
            &k_slots_flat,
            &slot_digit_ids,
            last_next,
            true,
        );

        Ok((
            lp,
            DecodeCache {
                kv_layers,
                cur_len: seq_len,
                k_prefix_flat,
                prefix_ids,
                prefix_lstrip_ids,
                prefix_match_ids,
                k_slots_flat,
                slot_digit_ids,
            },
        ))
    }

    pub fn decode_step(
        &self,
        next_tid: u16,
        cache: &mut DecodeCache,
    ) -> Result<Vec<f32>, ModelError> {
        self.decode_step_ex(next_tid, cache, true)
    }

    pub fn decode_step_ex(
        &self,
        next_tid: u16,
        cache: &mut DecodeCache,
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let pos = cache.cur_len;
        if pos >= self.cfg.max_seq_len {
            return Err(ModelError::InvalidTensor(format!(
                "sequence length {} exceeds max_seq_len {}",
                pos + 1,
                self.cfg.max_seq_len
            )));
        }
        let d = self.cfg.d_model;
        let f = self.cfg.ffn_hidden;
        let n_heads = self.cfg.n_heads;
        let head_dim = self.cfg.head_dim();
        let half = head_dim / 2;
        let eps = self.cfg.rms_norm_eps as f32;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let head_stride = self.cfg.max_seq_len * head_dim;
        let cpl = cache.prefix_ids.len();
        let total_k = pos + 1;

        let mut cross_row = vec![0.0f32; cpl];
        let mut next_row = vec![0.0f32; cpl];
        let mut any_m = false;
        let mi = self.match_bucket(next_tid);
        if mi >= 0 {
            for (j, &mj) in cache.prefix_match_ids.iter().enumerate() {
                if mj == mi {
                    cross_row[j] = 1.0;
                    any_m = true;
                }
            }
        }
        if next_tid < 4088 && cpl > 1 {
            let ls_i = self.lstrip_tok(next_tid);
            for j in 1..cpl {
                if cache.prefix_lstrip_ids[j - 1] == ls_i {
                    next_row[j] = 1.0;
                }
            }
        }

        let tid = usize::from(next_tid);
        let mut h = vec![0.0f32; d];
        let te = &self.tok_emb[tid * d..(tid + 1) * d];
        let se = &self.seg_emb[d..2 * d];
        if any_m {
            for j in 0..d {
                h[j] = te[j] + se[j] + self.match_emb[j];
            }
        } else {
            for j in 0..d {
                h[j] = te[j] + se[j];
            }
        }

        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];

        let mut x_norm = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k_new = vec![0.0f32; d];
        let mut v_new = vec![0.0f32; d];
        let mut attn_merged = vec![0.0f32; d];
        let mut o_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; f];
        let mut up = vec![0.0f32; f];
        let mut mlp_out = vec![0.0f32; d];
        let mut scores = vec![0.0f32; total_k];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm_slice(&h, &layer.norm1_w, eps, &mut x_norm);
            matvec_f32(&x_norm, &layer.q_proj_w, d, d, &mut q);
            matvec_f32(&x_norm, &layer.k_proj_w, d, d, &mut k_new);
            matvec_f32(&x_norm, &layer.v_proj_w, d, d, &mut v_new);

            let (ref mut k_cache, ref mut v_cache) = cache.kv_layers[layer_idx];
            attn_merged.fill(0.0);

            for hd in 0..n_heads {
                let off = hd * head_dim;
                apply_rope_inplace(&mut q[off..off + head_dim], cos, sin);
                apply_rope_inplace(&mut k_new[off..off + head_dim], cos, sin);
                let dst = hd * head_stride + pos * head_dim;
                k_cache[dst..dst + head_dim].copy_from_slice(&k_new[off..off + head_dim]);
                v_cache[dst..dst + head_dim].copy_from_slice(&v_new[off..off + head_dim]);

                let mb = layer.match_bias[hd];
                let nb = layer.next_match_bias[hd];
                let q_vec = &q[off..off + head_dim];
                let k_head = &k_cache[hd * head_stride..hd * head_stride + total_k * head_dim];
                let v_head = &v_cache[hd * head_stride..hd * head_stride + total_k * head_dim];
                for j in 0..total_k {
                    let k_vec = &k_head[j * head_dim..(j + 1) * head_dim];
                    let mut s = dot_f32(q_vec, k_vec) * attn_scale;
                    if j < cpl {
                        s += mb * cross_row[j] + nb * next_row[j];
                    }
                    scores[j] = s;
                }
                softmax_inplace(&mut scores);
                let out_vec = &mut attn_merged[off..off + head_dim];
                for j in 0..total_k {
                    let w_j = scores[j];
                    let v_vec = &v_head[j * head_dim..(j + 1) * head_dim];
                    for dim in 0..head_dim {
                        out_vec[dim] += w_j * v_vec[dim];
                    }
                }
            }

            matvec_f32(&attn_merged, &layer.o_proj_w, d, d, &mut o_out);
            for j in 0..d {
                h[j] += o_out[j];
            }

            rms_norm_slice(&h, &layer.norm2_w, eps, &mut x_norm);
            matvec_f32(&x_norm, &layer.w_gate_w, f, d, &mut gate);
            matvec_f32(&x_norm, &layer.w_up_w, f, d, &mut up);
            for j in 0..f {
                let g = gate[j];
                gate[j] = (g / (1.0f32 + (-g).exp())) * up[j];
            }
            matvec_f32(&gate, &layer.w_down_w, d, f, &mut mlp_out);
            for j in 0..d {
                h[j] += mlp_out[j];
            }
        }

        cache.cur_len = total_k;
        if !compute_logits {
            return Ok(Vec::new());
        }
        rms_norm_slice(&h, &self.final_norm_w, eps, &mut x_norm);
        Ok(self.pointer_log_probs_vec(
            &x_norm,
            &cache.k_prefix_flat,
            &cache.prefix_ids,
            &cache.prefix_lstrip_ids,
            &cache.k_slots_flat,
            &cache.slot_digit_ids,
            &next_row,
            false,
        ))
    }
}
