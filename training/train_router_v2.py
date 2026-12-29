from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import regex as uni_re
from safetensors.numpy import save_file as save_safetensors_np
from safetensors.torch import save_file as save_safetensors_torch
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix, csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
import torch
from torch import nn
import torch.nn.functional as F

SBUP_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = SBUP_ROOT / ".cache" / "modern_corpus_v2"
CONTRACTS_DIR = SBUP_ROOT / "contracts"
OUT_MODEL_DIR = SBUP_ROOT / "models" / "router_v2"
BENCH_OUT_PATH = SBUP_ROOT / "docs" / "sprint2_router_benchmark.json"
GOLDEN_OUT_PATH = CONTRACTS_DIR / "router_v2_golden.json"

BASE_8_CLASSES = (
    "finance_receipts",
    "forms_applications",
    "letters_memos",
    "emails_messages",
    "reports_academic",
    "specs_manuals",
    "slides_media",
    "resumes_profiles",
)

FINE_14_CLASSES = (
    "invoice",
    "budget",
    "form",
    "questionnaire",
    "letter",
    "memo",
    "handwritten",
    "email",
    "scientific_report",
    "specification",
    "presentation",
    "news_article",
    "advertisement",
    "resume",
)

FINE14_TO_BASE8 = {
    "invoice": "finance_receipts",
    "budget": "finance_receipts",
    "form": "forms_applications",
    "questionnaire": "forms_applications",
    "letter": "letters_memos",
    "memo": "letters_memos",
    "handwritten": "letters_memos",
    "email": "emails_messages",
    "scientific_report": "reports_academic",
    "specification": "specs_manuals",
    "presentation": "slides_media",
    "news_article": "slides_media",
    "advertisement": "slides_media",
    "resume": "resumes_profiles",
}

FINE_TO_BASE_IDX = [BASE_8_CLASSES.index(FINE14_TO_BASE8[f]) for f in FINE_14_CLASSES]

STRUCT_DIM = 88
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
WS_COLLAPSE_RE = re.compile(r"\s+")
STRUCT_WORD_RE = re.compile(r"[A-Za-z0-9]+")
CURRENCY_RE = re.compile(
    r"(?:\$|€|£|¥|\b(?:usd|eur|gbp|total|subtotal|amount|balance)\b)", re.IGNORECASE
)
DATE_LIKE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_ZIP_RE = re.compile(r"\b(?:\d{3}[-.\s]\d{3}[-.\s]\d{4}|\d{5}(?:-\d{4})?)\b")
UNDERSCORE_RE = re.compile(r"_{3,}")
CHECKBOX_RE = re.compile(r"(?:\[\s*[xX0-9 ]?\s*\]|\(\s*[xX0-9 ]?\s*\))")
HEADER_KEY_RE = re.compile(r"^[ \t]*[A-Za-z][A-Za-z0-9 /#.\-]{1,24}:")
BULLET_RE = re.compile(r"^[ \t]*(?:[-*•·]|\d+[.)])[ \t]+")


def merge_id_sequence(
    ids: tuple[int, ...], left: int, right: int, new_id: int
) -> tuple[int, ...]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == left and ids[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class FastSharedBpe:
    def __init__(self, vocab_path: Path, merges_path: Path) -> None:
        payload = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.vocab_size = int(payload["vocab_size"])
        self._regex = uni_re.compile(str(payload["pretokenize_pattern"]))
        special = {str(k): int(v) for k, v in payload.get("special_tokens", {}).items()}
        self.pad_id = special.get("<|pad|>", 4088)
        self.doc_id = special.get("<|doc|>", 4092)
        self.unknown_layout_id = 64

        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        rank = 0
        for raw_line in merges_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            left, right, new_id = int(parts[0]), int(parts[1]), int(parts[2])
            self.merge_ranks[(left, right)] = (rank, new_id)
            rank += 1
        self._chunk_cache: dict[str, tuple[int, ...]] = {}

    def _bpe_word(self, token: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(token)
        if cached is not None:
            return cached
        ids = tuple(token.encode("utf-8"))
        ranks = self.merge_ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_new_id = None
            for idx in range(len(ids) - 1):
                pair = (ids[idx], ids[idx + 1])
                info = ranks.get(pair)
                if info is not None:
                    r, nid = info
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_pair = pair
                        best_new_id = nid
            if best_pair is None or best_new_id is None:
                break
            ids = merge_id_sequence(ids, best_pair[0], best_pair[1], best_new_id)
        if len(self._chunk_cache) < 250_000:
            self._chunk_cache[token] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for chunk in self._regex.findall(text):
            out.extend(self._bpe_word(chunk))
        return out

    def encode_with_layout(
        self,
        text: str,
        paragraphs: Sequence[str] | None,
        boxes: Sequence[Sequence[float]] | None,
        max_seq_len: int = 192,
        head_tokens: int = 144,
        tail_tokens: int = 47,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seq_ids: list[int] = []
        seq_lay: list[int] = []
        if paragraphs and boxes and len(paragraphs) == len(boxes):
            for p, b in zip(paragraphs, boxes):
                pt = str(p).strip()
                if not pt:
                    continue
                if len(b) >= 4:
                    cx = max(0.0, min(0.9999, 0.5 * (float(b[0]) + float(b[2]))))
                    cy = max(0.0, min(0.9999, 0.5 * (float(b[1]) + float(b[3]))))
                    bucket = min(7, int(cy * 8)) * 8 + min(7, int(cx * 8))
                else:
                    bucket = self.unknown_layout_id
                toks = self.encode(pt + "\n")
                seq_ids.extend(toks)
                seq_lay.extend([bucket] * len(toks))
        else:
            toks = self.encode(text)
            seq_ids.extend(toks)
            seq_lay.extend([self.unknown_layout_id] * len(toks))

        cap = max_seq_len - 1
        if len(seq_ids) > cap:
            h = min(head_tokens, cap)
            t = min(tail_tokens, cap - h)
            if t > 0:
                seq_ids = seq_ids[:h] + seq_ids[-t:]
                seq_lay = seq_lay[:h] + seq_lay[-t:]
            else:
                seq_ids = seq_ids[:h]
                seq_lay = seq_lay[:h]

        ids_arr = np.full(max_seq_len, self.pad_id, dtype=np.int64)
        mask_arr = np.zeros(max_seq_len, dtype=np.float32)
        lay_arr = np.full(max_seq_len, self.unknown_layout_id, dtype=np.int64)
        ids_arr[0] = self.doc_id
        mask_arr[0] = 1.0
        n_tok = len(seq_ids)
        if n_tok > 0:
            ids_arr[1 : 1 + n_tok] = seq_ids
            mask_arr[1 : 1 + n_tok] = 1.0
            lay_arr[1 : 1 + n_tok] = seq_lay
        return ids_arr, mask_arr, lay_arr


def extract_head_zone_text(
    text: str,
    paragraphs: Sequence[str] | None = None,
    boxes: Sequence[Sequence[float]] | None = None,
) -> str:
    if paragraphs and boxes and len(paragraphs) == len(boxes):
        top = [
            (float(b[1]), str(p).strip())
            for p, b in zip(paragraphs, boxes)
            if len(b) >= 4 and float(b[1]) <= 0.28 and str(p).strip()
        ]
        if top:
            top.sort(key=lambda x: x[0])
            return "\n".join(t for _, t in top)[:500]
    n = len(text)
    if n == 0:
        return ""
    cutoff = max(240, min(500, n // 4))
    return text[:cutoff]


def extract_structural_features(
    text: str,
    paragraphs: Sequence[str] | None = None,
    boxes: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    feats = np.zeros(STRUCT_DIM, dtype=np.float32)
    raw = text or ""
    n_chars = len(raw)
    denom_chars = float(max(n_chars, 1))
    words = STRUCT_WORD_RE.findall(raw)
    n_words = len(words)
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    n_lines = len(lines)
    n_paras = len(paragraphs) if paragraphs else n_lines

    alpha_cnt = sum(1 for ch in raw if ch.isalpha())
    digit_cnt = sum(1 for ch in raw if ch.isdigit())
    upper_cnt = sum(1 for ch in raw if ch.isupper())
    punct_cnt = sum(1 for ch in raw if not ch.isalnum() and not ch.isspace())
    space_cnt = sum(1 for ch in raw if ch.isspace())

    feats[0] = math.log1p(n_chars)
    feats[1] = math.log1p(n_words)
    feats[2] = math.log1p(n_lines)
    feats[3] = math.log1p(n_paras)
    feats[4] = (sum(len(w) for w in words) / max(n_words, 1)) if n_words else 0.0
    feats[5] = math.log1p(n_chars / max(n_lines, 1)) if n_lines else 0.0
    feats[6] = alpha_cnt / denom_chars
    feats[7] = digit_cnt / denom_chars
    feats[8] = upper_cnt / float(max(alpha_cnt, 1))
    feats[9] = punct_cnt / denom_chars
    feats[10] = space_cnt / denom_chars
    feats[11] = math.log1p(len(CURRENCY_RE.findall(raw)))
    feats[12] = math.log1p(raw.count("%"))
    feats[13] = math.log1p(len(DATE_LIKE_RE.findall(raw)))
    feats[14] = math.log1p(len(EMAIL_RE.findall(raw)))
    feats[15] = math.log1p(len(PHONE_ZIP_RE.findall(raw)))
    feats[16] = math.log1p(len(UNDERSCORE_RE.findall(raw)))
    feats[17] = math.log1p(len(CHECKBOX_RE.findall(raw)))

    if n_lines > 0:
        header_lines = sum(1 for ln in lines if HEADER_KEY_RE.match(ln))
        bullet_lines = sum(1 for ln in lines if BULLET_RE.match(ln))
        numeric_lines = sum(
            1
            for ln in lines
            if sum(1 for ch in ln if ch.isdigit()) >= max(3, int(len(ln) * 0.25))
        )
        feats[18] = header_lines / float(n_lines)
        feats[19] = bullet_lines / float(n_lines)
        feats[20] = numeric_lines / float(n_lines)

    if paragraphs and boxes and len(paragraphs) == len(boxes):
        total_box_chars = 0.0
        top_chars = 0.0
        bot_chars = 0.0
        grid = np.zeros(64, dtype=np.float32)
        for para, box in zip(paragraphs, boxes):
            if len(box) < 4:
                continue
            plen = float(len(str(para).strip()))
            if plen <= 0.0:
                continue
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            cx = max(0.0, min(0.9999, 0.5 * (x0 + x1)))
            cy = max(0.0, min(0.9999, 0.5 * (y0 + y1)))
            bx = min(7, int(cx * 8))
            by = min(7, int(cy * 8))
            grid[by * 8 + bx] += plen
            total_box_chars += plen
            if cy < 0.25:
                top_chars += plen
            if cy > 0.75:
                bot_chars += plen
        if total_box_chars > 0.0:
            feats[21] = 1.0
            feats[22] = top_chars / total_box_chars
            feats[23] = bot_chars / total_box_chars
            feats[24:88] = grid / total_box_chars
    return feats


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)


def sum_fine_probs_to_base8(fine_probs: np.ndarray) -> np.ndarray:
    n = fine_probs.shape[0]
    out = np.zeros((n, len(BASE_8_CLASSES)), dtype=np.float32)
    for fi, bi in enumerate(FINE_TO_BASE_IDX):
        out[:, bi] += fine_probs[:, fi]
    return out


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    confs = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accs = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[in_bin])) - float(np.mean(confs[in_bin])))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> tuple[float, float, float]:
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    ece_before = compute_ece(softmax_np(logits, 1.0), labels)

    def nll(temp: float) -> float:
        scaled = logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_z = np.log(np.sum(np.exp(shifted), axis=1))
        chosen = shifted[np.arange(len(labels)), labels]
        return float(np.mean(log_z - chosen))

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    best_t = float(res.x) if res.success else 1.0
    ece_after = compute_ece(softmax_np(logits, best_t), labels)
    return best_t, ece_before, ece_after


def extract_word_ngrams(text: str, min_n: int, max_n: int) -> list[str]:
    words = [tok.lower() for tok in WORD_TOKEN_RE.findall(text)]
    if not words:
        return []
    out: list[str] = []
    nw = len(words)
    for n in range(min_n, max_n + 1):
        if n == 1:
            out.extend(words)
        elif nw >= n:
            for i in range(nw - n + 1):
                out.append(" ".join(words[i : i + n]))
    return out


def extract_char_wb_ngrams(text: str, min_n: int, max_n: int) -> list[str]:
    collapsed = WS_COLLAPSE_RE.sub(" ", text.lower())
    out: list[str] = []
    for word in collapsed.split():
        padded = f" {word} "
        lw = len(padded)
        for n in range(min_n, max_n + 1):
            if lw >= n:
                for i in range(lw - n + 1):
                    out.append(padded[i : i + n])
    return out


def tfidf_sparse_dot_single(
    terms: Sequence[str],
    vocab: dict[str, int],
    idf: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    counts: dict[int, int] = {}
    for term in terms:
        col = vocab.get(term)
        if col is not None:
            counts[col] = counts.get(col, 0) + 1
    if not counts:
        return np.zeros(coef.shape[0], dtype=np.float32)
    cols = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    tfs = 1.0 + np.log(np.fromiter(counts.values(), dtype=np.float32, count=len(counts)))
    weights = tfs * idf[cols]
    norm = float(np.linalg.norm(weights))
    if norm > 1e-12:
        weights = weights / norm
    return (coef[:, cols] @ weights).astype(np.float32)


def fit_nbsvm_ovr(
    x_text: csr_matrix,
    x_struct: csr_matrix,
    y_idx: np.ndarray,
    n_classes: int,
    c_val: float = 0.55,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_text = x_text.shape[1]
    n_struct = x_struct.shape[1]
    coef_out = np.zeros((n_classes, n_text + n_struct), dtype=np.float32)
    inter_out = np.zeros(n_classes, dtype=np.float32)
    for c in range(n_classes):
        pos_mask = y_idx == c
        neg_mask = ~pos_mask
        p = np.asarray(x_text[pos_mask].sum(axis=0)).ravel().astype(np.float64) + alpha
        q = np.asarray(x_text[neg_mask].sum(axis=0)).ravel().astype(np.float64) + alpha
        r = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
        x_scaled_text = x_text.multiply(r).tocsr()
        x_comb = hstack([x_scaled_text, x_struct], format="csr")
        y_bin = pos_mask.astype(np.int64)
        clf = LinearSVC(C=c_val, class_weight="balanced", max_iter=2500, random_state=42 + c)
        clf.fit(x_comb, y_bin)
        w = clf.coef_.ravel().astype(np.float32)
        coef_out[c, :n_text] = w[:n_text] * r
        coef_out[c, n_text:] = w[n_text:]
        inter_out[c] = float(clf.intercept_[0])
    return coef_out, inter_out


@dataclass(frozen=True)
class LayoutEncoderV2Config:
    vocab_size: int = 4096
    d_model: int = 96
    n_layers: int = 4
    n_heads: int = 4
    ffn_hidden: int = 192
    max_seq_len: int = 192
    head_tokens: int = 144
    tail_tokens: int = 47
    num_layout_buckets: int = 65
    struct_dim: int = STRUCT_DIM
    num_classes: int = 14
    dropout: float = 0.20
    label_smoothing: float = 0.05
    pad_id: int = 4088
    doc_token_id: int = 4092
    unknown_layout_id: int = 64
    classes: tuple[str, ...] = FINE_14_CLASSES
    temperature: float = 1.0


class TractAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.use_sdpa = True

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        mask_bias = (1.0 - attention_mask).unsqueeze(1).unsqueeze(2) * -10000.0
        if self.use_sdpa and not torch.onnx.is_in_onnx_export():
            drop_p = self.attn_drop.p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bias, dropout_p=drop_p)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            weights = self.attn_drop(torch.softmax(scores + mask_bias, dim=-1))
            ctx = torch.matmul(weights, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(ctx)


class TractBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = TractAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_hidden)
        self.act = nn.GELU(approximate="tanh")
        self.drop_mid = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attention_mask))
        ffn = self.fc2(self.drop_mid(self.act(self.fc1(self.norm2(x)))))
        return x + self.drop2(ffn)


class ScratchLayoutEncoderV2(nn.Module):
    def __init__(self, config: LayoutEncoderV2Config) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.layout_emb = nn.Embedding(
            config.num_layout_buckets, config.d_model, padding_idx=config.unknown_layout_id
        )
        self.local_conv = nn.Conv1d(
            config.d_model, config.d_model, kernel_size=3, padding=1, groups=config.d_model
        )
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TractBlock(config.d_model, config.n_heads, config.ffn_hidden, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.pool_attn = nn.Linear(config.d_model, 1)
        struct_hidden = 64
        self.struct_fc1 = nn.Linear(config.struct_dim, struct_hidden)
        self.struct_norm = nn.LayerNorm(struct_hidden)
        self.struct_act = nn.GELU(approximate="tanh")
        self.struct_drop = nn.Dropout(config.dropout)
        self.head_drop = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.d_model + struct_hidden, config.num_classes)
        self.register_buffer(
            "pos_ids", torch.arange(config.max_seq_len, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self.register_buffer("struct_mean", torch.zeros(config.struct_dim, dtype=torch.float32))
        self.register_buffer("struct_std", torch.ones(config.struct_dim, dtype=torch.float32))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.layout_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.config.pad_id].zero_()
            self.layout_emb.weight[self.config.unknown_layout_id].zero_()
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        layout_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        pos = self.pos_ids[:, :seq_len]
        h = self.token_emb(input_ids) + self.pos_emb(pos) + self.layout_emb(layout_ids)
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.emb_drop(h)
        for blk in self.blocks:
            h = blk(h, attention_mask)
        h = self.final_norm(h)
        pool_scores = self.pool_attn(h).squeeze(-1) + (1.0 - attention_mask) * -10000.0
        pool_weights = torch.softmax(pool_scores, dim=-1).unsqueeze(-1)
        attn_pool = torch.sum(h * pool_weights, dim=1)
        doc_vec = h[:, 0, :]
        text_repr = 0.5 * (doc_vec + attn_pool)

        s_norm = torch.clamp((struct_feats - self.struct_mean) / self.struct_std, -6.0, 6.0)
        s_repr = self.struct_drop(self.struct_act(self.struct_norm(self.struct_fc1(s_norm))))
        fused = self.head_drop(torch.cat([text_repr, s_repr], dim=-1))
        return self.classifier(fused)


def build_ppmi_svd_init(
    token_seqs: list[list[int]], vocab_size: int, d_model: int, pad_id: int, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    init = rng.normal(0.0, 0.04, size=(vocab_size, d_model)).astype(np.float32)
    init[pad_id] = 0.0
    unigram: Counter[int] = Counter()
    cooc: Counter[tuple[int, int]] = Counter()
    total_pairs = 0
    for seq in token_seqs:
        usable = [t for t in seq if t != pad_id and t < vocab_size]
        L = len(usable)
        for i, wi in enumerate(usable):
            unigram[wi] += 1
            for j in range(max(0, i - 2), min(L, i + 3)):
                if i != j:
                    cooc[(wi, usable[j])] += 1
                    total_pairs += 1
    if total_pairs == 0:
        return init
    total_tok = float(sum(unigram.values()))
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (u, v), cnt in cooc.items():
        if cnt < 3:
            continue
        p_uv = cnt / float(total_pairs)
        p_u = unigram[u] / total_tok
        p_v = unigram[v] / total_tok
        pmi = math.log(max(p_uv / max(p_u * p_v, 1e-12), 1e-12))
        if pmi > 0.0:
            rows.append(u)
            cols.append(v)
            vals.append(pmi)
    if len(vals) < d_model * 2:
        return init
    mat = coo_matrix((vals, (rows, cols)), shape=(vocab_size, vocab_size)).tocsr()
    svd = TruncatedSVD(n_components=min(d_model, vocab_size - 2), n_iter=5, random_state=seed)
    emb = svd.fit_transform(mat).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    active = norms[:, 0] > 1e-8
    emb[active] = (emb[active] / norms[active]) * 0.35
    init[active, : emb.shape[1]] = emb[active]
    init[pad_id] = 0.0
    return init


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_slice(
    probs: np.ndarray, y_true: np.ndarray, threshold: float = 0.70
) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    ece = compute_ece(probs, y_true)
    conf_mask = confs >= threshold
    conf_count = int(np.sum(conf_mask))
    conf_acc = float(np.mean(preds[conf_mask] == y_true[conf_mask])) if conf_count > 0 else 0.0
    review_rate = float(1.0 - (conf_count / max(len(y_true), 1)))
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "ece": round(ece, 4),
        "confident_count": conf_count,
        "confident_auto_route_acc": round(conf_acc, 4),
        "review_rate_pct": round(review_rate * 100.0, 2),
    }


def run_training() -> None:
    t_total = time.perf_counter()
    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    train_docs = load_jsonl(CORPUS_DIR / "train.jsonl")
    val_docs = load_jsonl(CORPUS_DIR / "val.jsonl")
    test_docs = load_jsonl(CORPUS_DIR / "test.jsonl")
    print(f"Loaded corpus: train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}", flush=True)

    fine_to_idx = {c: i for i, c in enumerate(FINE_14_CLASSES)}
    base_to_idx = {c: i for i, c in enumerate(BASE_8_CLASSES)}
    y_train_fine = np.asarray([fine_to_idx[d["fine_category"]] for d in train_docs], dtype=np.int64)
    y_val_fine = np.asarray([fine_to_idx[d["fine_category"]] for d in val_docs], dtype=np.int64)
    y_test_fine = np.asarray([fine_to_idx[d["fine_category"]] for d in test_docs], dtype=np.int64)
    y_val_base = np.asarray([base_to_idx[d["base_category"]] for d in val_docs], dtype=np.int64)
    y_test_base = np.asarray([base_to_idx[d["base_category"]] for d in test_docs], dtype=np.int64)

    tr_texts = [d["text"] for d in train_docs]
    va_texts = [d["text"] for d in val_docs]
    te_texts = [d["text"] for d in test_docs]
    tr_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in train_docs]
    va_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in val_docs]
    te_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in test_docs]

    t0 = time.perf_counter()
    s_tr_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in train_docs])
    s_va_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in val_docs])
    s_te_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in test_docs])
    s_mean = np.mean(s_tr_raw, axis=0).astype(np.float32)
    raw_std = np.std(s_tr_raw, axis=0).astype(np.float32)
    s_std = np.where(raw_std > 1e-6, raw_std, 1.0).astype(np.float32)
    struct_scale = 0.35

    def scale_struct(arr: np.ndarray) -> np.ndarray:
        return (np.clip((arr - s_mean) / s_std, -6.0, 6.0) * struct_scale).astype(np.float32)

    xs_tr = csr_matrix(scale_struct(s_tr_raw))
    xs_va = csr_matrix(scale_struct(s_va_raw))
    xs_te = csr_matrix(scale_struct(s_te_raw))

    word_vec = TfidfVectorizer(
        max_features=36000,
        min_df=2,
        ngram_range=(1, 3),
        sublinear_tf=True,
        token_pattern=r"(?u)[A-Za-z0-9]{2,}",
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        max_features=36000,
        min_df=2,
        ngram_range=(3, 5),
        sublinear_tf=True,
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )
    head_vec = TfidfVectorizer(
        max_features=12000,
        min_df=2,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)[A-Za-z0-9]{2,}",
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )

    xw_tr = word_vec.fit_transform(tr_texts)
    xc_tr = char_vec.fit_transform(tr_texts)
    xh_tr = head_vec.fit_transform(tr_heads)
    x_text_tr = hstack([xw_tr, xc_tr, xh_tr], format="csr")
    x_all_tr = hstack([x_text_tr, xs_tr], format="csr")

    xw_va = word_vec.transform(va_texts)
    xc_va = char_vec.transform(va_texts)
    xh_va = head_vec.transform(va_heads)
    x_all_va = hstack([xw_va, xc_va, xh_va, xs_va], format="csr")

    xw_te = word_vec.transform(te_texts)
    xc_te = char_vec.transform(te_texts)
    xh_te = head_vec.transform(te_heads)
    x_all_te = hstack([xw_te, xc_te, xh_te, xs_te], format="csr")

    print(f"Vectorized TF-IDF+Head+Spatial ({x_all_tr.shape[1]} dims) in {time.perf_counter()-t0:.1f}s", flush=True)

    t_lin = time.perf_counter()
    svc = LinearSVC(C=0.65, class_weight="balanced", max_iter=2500, random_state=42)
    svc.fit(x_all_tr, y_train_fine)
    svc_coef = np.asarray(svc.coef_, dtype=np.float32)
    svc_inter = np.asarray(svc.intercept_, dtype=np.float32)
    svc_va_logits = np.asarray(x_all_va @ svc_coef.T + svc_inter, dtype=np.float32)
    svc_t, _, _ = fit_temperature(svc_va_logits, y_val_fine)

    lr = LogisticRegression(C=4.0, max_iter=600, class_weight="balanced", random_state=42)
    lr.fit(x_all_tr, y_train_fine)
    lr_coef = np.asarray(lr.coef_, dtype=np.float32)
    lr_inter = np.asarray(lr.intercept_, dtype=np.float32)
    lr_va_logits = np.asarray(x_all_va @ lr_coef.T + lr_inter, dtype=np.float32)
    lr_t, _, _ = fit_temperature(lr_va_logits, y_val_fine)

    nbsvm_coef, nbsvm_inter = fit_nbsvm_ovr(
        x_text_tr, xs_tr, y_train_fine, len(FINE_14_CLASSES), c_val=0.55
    )
    nbsvm_va_logits = np.asarray(x_all_va @ nbsvm_coef.T + nbsvm_inter, dtype=np.float32)
    nbsvm_t, _, _ = fit_temperature(nbsvm_va_logits, y_val_fine)

    w_svc, w_lr, w_nb = 0.42, 0.23, 0.35
    fused_coef = (
        w_svc * (svc_coef / svc_t)
        + w_lr * (lr_coef / lr_t)
        + w_nb * (nbsvm_coef / nbsvm_t)
    ).astype(np.float32)
    fused_inter = (
        w_svc * (svc_inter / svc_t)
        + w_lr * (lr_inter / lr_t)
        + w_nb * (nbsvm_inter / nbsvm_t)
    ).astype(np.float32)

    lin_va_logits = np.asarray(x_all_va @ fused_coef.T + fused_inter, dtype=np.float32)
    lin_t, lin_ece_b, lin_ece_a = fit_temperature(lin_va_logits, y_val_fine)
    lin_te_logits = np.asarray(x_all_te @ fused_coef.T + fused_inter, dtype=np.float32)
    lin_te_probs_base = sum_fine_probs_to_base8(softmax_np(lin_te_logits, lin_t))
    lin_train_s = time.perf_counter() - t_lin

    era_arr = np.array([d["domain_era"] for d in test_docs])
    arch_mask = era_arr == "archival_ocr"
    mod_mask = era_arr == "modern_digital"

    print(
        f"Linear 14->8 trained in {lin_train_s:.1f}s | all={evaluate_slice(lin_te_probs_base, y_test_base)} "
        f"| archival={evaluate_slice(lin_te_probs_base[arch_mask], y_test_base[arch_mask])} "
        f"| modern={evaluate_slice(lin_te_probs_base[mod_mask], y_test_base[mod_mask])}",
        flush=True,
    )

    nw = len(word_vec.idf_)
    nc = len(char_vec.idf_)
    nh = len(head_vec.idf_)
    word_vocab = {str(k): int(v) for k, v in word_vec.vocabulary_.items()}
    char_vocab = {str(k): int(v) for k, v in char_vec.vocabulary_.items()}
    head_vocab = {str(k): int(v) for k, v in head_vec.vocabulary_.items()}
    word_idf = word_vec.idf_.astype(np.float32)
    char_idf = char_vec.idf_.astype(np.float32)
    head_idf = head_vec.idf_.astype(np.float32)
    word_coef = np.ascontiguousarray(fused_coef[:, :nw], dtype=np.float32)
    char_coef = np.ascontiguousarray(fused_coef[:, nw : nw + nc], dtype=np.float32)
    head_coef = np.ascontiguousarray(fused_coef[:, nw + nc : nw + nc + nh], dtype=np.float32)
    struct_coef = np.ascontiguousarray(fused_coef[:, nw + nc + nh :], dtype=np.float32)

    def predict_linear_single(doc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        sf = extract_structural_features(doc["text"], doc["paragraphs"], doc["boxes"])
        s_scaled = (np.clip((sf - s_mean) / s_std, -6.0, 6.0) * struct_scale).astype(np.float32)
        logits = (struct_coef @ s_scaled + fused_inter).astype(np.float32)
        logits += tfidf_sparse_dot_single(extract_word_ngrams(doc["text"], 1, 3), word_vocab, word_idf, word_coef)
        logits += tfidf_sparse_dot_single(extract_char_wb_ngrams(doc["text"], 3, 5), char_vocab, char_idf, char_coef)
        hz = extract_head_zone_text(doc["text"], doc["paragraphs"], doc["boxes"])
        logits += tfidf_sparse_dot_single(extract_word_ngrams(hz, 1, 2), head_vocab, head_idf, head_coef)
        return sf, logits

    max_lin_diff = 0.0
    for idx in range(min(32, len(test_docs))):
        _, lg = predict_linear_single(test_docs[idx])
        max_lin_diff = max(max_lin_diff, float(np.max(np.abs(lg - lin_te_logits[idx]))))
    print(f"Linear manual-vs-scipy max abs diff: {max_lin_diff:.2e}", flush=True)

    t_tok = time.perf_counter()
    bpe = FastSharedBpe(CONTRACTS_DIR / "vocab.json", CONTRACTS_DIR / "merges.txt")
    enc_cfg = LayoutEncoderV2Config()

    def encode_split(docs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(docs)
        ids = np.empty((n, enc_cfg.max_seq_len), dtype=np.int64)
        msk = np.empty((n, enc_cfg.max_seq_len), dtype=np.float32)
        lay = np.empty((n, enc_cfg.max_seq_len), dtype=np.int64)
        for i, d in enumerate(docs):
            a, m, l = bpe.encode_with_layout(
                d["text"],
                d["paragraphs"],
                d["boxes"],
                max_seq_len=enc_cfg.max_seq_len,
                head_tokens=enc_cfg.head_tokens,
                tail_tokens=enc_cfg.tail_tokens,
            )
            ids[i] = a
            msk[i] = m
            lay[i] = l
        return ids, msk, lay

    tr_ids, tr_msk, tr_lay = encode_split(train_docs)
    va_ids, va_msk, va_lay = encode_split(val_docs)
    te_ids, te_msk, te_lay = encode_split(test_docs)
    print(f"BPE tokenized all splits (192 head+tail) in {time.perf_counter()-t_tok:.1f}s", flush=True)

    t_enc = time.perf_counter()
    model = ScratchLayoutEncoderV2(enc_cfg)
    with torch.no_grad():
        model.struct_mean.copy_(torch.from_numpy(s_mean))
        model.struct_std.copy_(torch.from_numpy(s_std))
    ppmi_seqs = [tr_ids[i, tr_msk[i] > 0.5].tolist() for i in range(len(train_docs))]
    init_mat = build_ppmi_svd_init(ppmi_seqs, enc_cfg.vocab_size, enc_cfg.d_model, enc_cfg.pad_id)
    with torch.no_grad():
        model.token_emb.weight.copy_(torch.from_numpy(init_mat))
    print(f"PPMI-SVD init finished in {time.perf_counter()-t_enc:.1f}s", flush=True)

    counts = np.bincount(y_train_fine, minlength=enc_cfg.num_classes).astype(np.float32)
    cls_w = torch.from_numpy((len(y_train_fine) / (enc_cfg.num_classes * np.maximum(counts, 1.0))).astype(np.float32))
    epochs = 5
    batch_size = 128
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=0.02)
    total_steps = math.ceil(len(y_train_fine) / batch_size) * epochs
    warmup_steps = max(1, int(total_steps * 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = np.random.default_rng(42)

    def eval_torch(ids_a: np.ndarray, msk_a: np.ndarray, lay_a: np.ndarray, sf_a: np.ndarray) -> np.ndarray:
        model.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, len(ids_a), 192):
                out = model(
                    torch.from_numpy(ids_a[st : st + 192]),
                    torch.from_numpy(msk_a[st : st + 192]),
                    torch.from_numpy(lay_a[st : st + 192]),
                    torch.from_numpy(sf_a[st : st + 192]),
                )
                chunks.append(out.cpu().numpy())
        return np.vstack(chunks).astype(np.float32)

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    seq_lens = tr_msk.sum(axis=1)
    for ep in range(1, epochs + 1):
        model.train()
        order = np.argsort(seq_lens + rng.uniform(-12.0, 12.0, size=len(y_train_fine)))
        batches = [order[i : i + batch_size] for i in range(0, len(y_train_fine), batch_size)]
        rng.shuffle(batches)
        ep_loss = 0.0
        for idx in batches:
            bm = tr_msk[idx]
            eff_len = max(24, int(bm.sum(axis=1).max()))
            logits = model(
                torch.from_numpy(tr_ids[idx, :eff_len]),
                torch.from_numpy(bm[:, :eff_len]),
                torch.from_numpy(tr_lay[idx, :eff_len]),
                torch.from_numpy(s_tr_raw[idx]),
            )
            loss = F.cross_entropy(
                logits,
                torch.from_numpy(y_train_fine[idx]),
                weight=cls_w,
                label_smoothing=enc_cfg.label_smoothing,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
        va_logits = eval_torch(va_ids, va_msk, va_lay, s_va_raw)
        va_base_probs = sum_fine_probs_to_base8(softmax_np(va_logits, 1.0))
        va_acc = float(np.mean(np.argmax(va_base_probs, axis=1) == y_val_base))
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  encoder epoch {ep}/{epochs} | loss={ep_loss/max(len(batches),1):.4f} | val_8type_acc={va_acc:.4f} | elapsed={time.perf_counter()-t_enc:.1f}s",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    enc_va_logits = eval_torch(va_ids, va_msk, va_lay, s_va_raw)
    enc_t, enc_ece_b, enc_ece_a = fit_temperature(enc_va_logits, y_val_fine)
    enc_te_logits = eval_torch(te_ids, te_msk, te_lay, s_te_raw)
    enc_te_probs_base = sum_fine_probs_to_base8(softmax_np(enc_te_logits, enc_t))
    enc_train_s = time.perf_counter() - t_enc
    print(f"Encoder 4L trained in {enc_train_s:.1f}s | test={evaluate_slice(enc_te_probs_base, y_test_base)}", flush=True)

    best_w_enc = 0.0
    best_ens_acc = -1.0
    for cand_w in (0.0, 0.08, 0.12, 0.16, 0.20, 0.25):
        blend_va = (1.0 - cand_w) * (lin_va_logits / lin_t) + cand_w * (enc_va_logits / enc_t)
        p8 = sum_fine_probs_to_base8(softmax_np(blend_va, 1.0))
        acc = float(np.mean(np.argmax(p8, axis=1) == y_val_base))
        if acc > best_ens_acc:
            best_ens_acc = acc
            best_w_enc = cand_w
    w_lin = round(1.0 - best_w_enc, 4)
    w_enc = round(best_w_enc, 4)
    ens_va_logits = w_lin * (lin_va_logits / lin_t) + w_enc * (enc_va_logits / enc_t)
    ens_t, ens_ece_b, ens_ece_a = fit_temperature(ens_va_logits, y_val_fine)
    ens_te_logits = w_lin * (lin_te_logits / lin_t) + w_enc * (enc_te_logits / enc_t)
    ens_te_probs_fine = softmax_np(ens_te_logits, ens_t)
    ens_te_probs_base = sum_fine_probs_to_base8(ens_te_probs_fine)

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_safetensors_np(
        {
            "word_idf": word_idf,
            "char_idf": char_idf,
            "head_idf": head_idf,
            "word_coef": word_coef,
            "char_coef": char_coef,
            "head_coef": head_coef,
            "struct_coef": struct_coef,
            "struct_mean": s_mean,
            "struct_std": s_std,
            "intercept": fused_inter,
            "temperature": np.asarray([lin_t], dtype=np.float32),
        },
        str(OUT_MODEL_DIR / "tfidf_v2.safetensors"),
    )
    (OUT_MODEL_DIR / "tfidf_v2_vocab.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "classes": list(FINE_14_CLASSES),
                "base_classes": list(BASE_8_CLASSES),
                "fine_to_base_idx": FINE_TO_BASE_IDX,
                "temperature": lin_t,
                "struct_scale": struct_scale,
                "word_ngram_range": [1, 3],
                "char_ngram_range": [3, 5],
                "head_ngram_range": [1, 2],
                "word_vocab": word_vocab,
                "char_vocab": char_vocab,
                "head_vocab": head_vocab,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    updated_enc_cfg = LayoutEncoderV2Config(**{**asdict(enc_cfg), "temperature": enc_t})
    model.config = updated_enc_cfg
    save_safetensors_torch(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(OUT_MODEL_DIR / "encoder_v2.safetensors"),
    )
    enc_cfg_dict = asdict(updated_enc_cfg)
    enc_cfg_dict["classes"] = list(updated_enc_cfg.classes)
    (OUT_MODEL_DIR / "encoder_v2_config.json").write_text(
        json.dumps(enc_cfg_dict, indent=2), encoding="utf-8"
    )

    onnx_path = OUT_MODEL_DIR / "router_v2_fp32.onnx"
    for blk in model.blocks:
        blk.attn.use_sdpa = False
    torch.onnx.export(
        model,
        (
            torch.from_numpy(te_ids[:1]),
            torch.from_numpy(te_msk[:1]),
            torch.from_numpy(te_lay[:1]),
            torch.from_numpy(s_te_raw[:1]),
        ),
        str(onnx_path),
        input_names=["input_ids", "attention_mask", "layout_ids", "struct_feats"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_diffs: list[float] = []
    for idx in range(min(24, len(test_docs))):
        out = sess.run(
            ["logits"],
            {
                "input_ids": te_ids[idx : idx + 1],
                "attention_mask": te_msk[idx : idx + 1],
                "layout_ids": te_lay[idx : idx + 1],
                "struct_feats": s_te_raw[idx : idx + 1],
            },
        )[0][0]
        ort_diffs.append(float(np.max(np.abs(out - enc_te_logits[idx]))))
    onnx_max_diff = max(ort_diffs) if ort_diffs else 0.0

    (OUT_MODEL_DIR / "ensemble_config.json").write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "fine_classes": list(FINE_14_CLASSES),
                "base_classes": list(BASE_8_CLASSES),
                "fine_to_base_idx": FINE_TO_BASE_IDX,
                "linear_weight": w_lin,
                "encoder_weight": w_enc,
                "linear_temperature": lin_t,
                "encoder_temperature": enc_t,
                "ensemble_temperature": ens_t,
                "confidence_threshold": 0.70,
                "min_alpha_chars": 40,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    per_class = []
    ens_preds = np.argmax(ens_te_probs_base, axis=1)
    for idx, cls_name in enumerate(BASE_8_CLASSES):
        mask = y_test_base == idx
        sup = int(np.sum(mask))
        rec = float(np.mean(ens_preds[mask] == idx)) if sup else 0.0
        f1 = float(f1_score((y_test_base == idx).astype(int), (ens_preds == idx).astype(int), zero_division=0))
        per_class.append({"category": cls_name, "support": sup, "recall": round(rec, 4), "f1": round(f1, 4)})

    golden_cases = []
    picked_per_cls: Counter[str] = Counter()
    for i, d in enumerate(test_docs):
        c = d["base_category"]
        if picked_per_cls[c] >= 2:
            continue
        if picked_per_cls[c] == 0 and d["domain_era"] != "modern_digital":
            continue
        sf, lg_lin = predict_linear_single(d)
        lg_enc = enc_te_logits[i]
        lg_ens = w_lin * (lg_lin / lin_t) + w_enc * (lg_enc / enc_t)
        p_fine = softmax_np(lg_ens.reshape(1, -1), ens_t)[0]
        p_base = sum_fine_probs_to_base8(p_fine.reshape(1, -1))[0]
        pred_idx = int(np.argmax(p_base))
        golden_cases.append(
            {
                "doc_id": d["doc_id"],
                "expected_category": c,
                "domain_era": d["domain_era"],
                "text": d["text"],
                "paragraphs": d["paragraphs"],
                "boxes": d["boxes"],
                "struct_88d": [round(float(v), 6) for v in sf],
                "linear_logits": [round(float(v), 6) for v in lg_lin],
                "encoder_logits": [round(float(v), 6) for v in lg_enc],
                "fused_probs": [round(float(v), 6) for v in p_base],
                "predicted_category": BASE_8_CLASSES[pred_idx],
                "confidence": round(float(p_base[pred_idx]), 6),
            }
        )
        picked_per_cls[c] += 1
        if len(golden_cases) >= 16:
            break
    GOLDEN_OUT_PATH.write_text(json.dumps(golden_cases, separators=(",", ":")), encoding="utf-8")

    artifact_sizes = {
        p.name: round(p.stat().st_size / (1024 * 1024), 3)
        for p in sorted(OUT_MODEL_DIR.iterdir())
        if p.is_file()
    }
    summary = {
        "zero_pretrained_weights": True,
        "threads": 4,
        "total_elapsed_s": round(time.perf_counter() - t_total, 2),
        "dataset": {
            "train": len(train_docs),
            "val": len(val_docs),
            "test": len(test_docs),
            "test_archival_ocr": int(np.sum(arch_mask)),
            "test_modern_digital": int(np.sum(mod_mask)),
            "sources": sorted({d["source"].split(":")[0] for d in train_docs}),
        },
        "linear_v2": {
            "train_s": round(lin_train_s, 2),
            "temperature": round(lin_t, 4),
            "val_ece_before": round(lin_ece_b, 4),
            "val_ece_after": round(lin_ece_a, 4),
            "manual_vs_scipy_max_diff": max_lin_diff,
            "test_all": evaluate_slice(lin_te_probs_base, y_test_base),
            "test_archival_ocr": evaluate_slice(lin_te_probs_base[arch_mask], y_test_base[arch_mask]),
            "test_modern_digital": evaluate_slice(lin_te_probs_base[mod_mask], y_test_base[mod_mask]),
        },
        "encoder_4l_v2": {
            "param_count": sum(p.numel() for p in model.parameters()),
            "d_model": enc_cfg.d_model,
            "n_layers": enc_cfg.n_layers,
            "max_seq_len": enc_cfg.max_seq_len,
            "head_tail_window": [enc_cfg.head_tokens, enc_cfg.tail_tokens],
            "train_s": round(enc_train_s, 2),
            "best_val_8type_acc": round(best_val_acc, 4),
            "temperature": round(enc_t, 4),
            "val_ece_before": round(enc_ece_b, 4),
            "val_ece_after": round(enc_ece_a, 4),
            "onnx_fp32_max_abs_diff": onnx_max_diff,
            "test_all": evaluate_slice(enc_te_probs_base, y_test_base),
            "test_archival_ocr": evaluate_slice(enc_te_probs_base[arch_mask], y_test_base[arch_mask]),
            "test_modern_digital": evaluate_slice(enc_te_probs_base[mod_mask], y_test_base[mod_mask]),
        },
        "ensemble_v2": {
            "linear_weight": w_lin,
            "encoder_weight": w_enc,
            "temperature": round(ens_t, 4),
            "test_all": evaluate_slice(ens_te_probs_base, y_test_base),
            "test_archival_ocr": evaluate_slice(ens_te_probs_base[arch_mask], y_test_base[arch_mask]),
            "test_modern_digital": evaluate_slice(ens_te_probs_base[mod_mask], y_test_base[mod_mask]),
            "per_class": per_class,
        },
        "artifact_sizes_mb": artifact_sizes,
        "golden_parity_cases": len(golden_cases),
    }
    BENCH_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCH_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run_training()
