from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
from safetensors.numpy import save_file as save_safetensors_np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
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
    r"(?:\$|€|£|¥|\b(?:usd|eur|gbp|php|total|subtotal|amount|balance)\b)", re.IGNORECASE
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


def extract_head_zone_text(
    text: str,
    paragraphs: Sequence[str] | None = None,
    boxes: Sequence[Sequence[float]] | None = None,
) -> str:
    head_part = ""
    tail_part = ""
    if paragraphs and boxes and len(paragraphs) == len(boxes):
        top = [
            (float(b[1]), str(p).strip())
            for p, b in zip(paragraphs, boxes)
            if len(b) >= 4 and float(b[1]) <= 0.28 and str(p).strip()
        ]
        bot = [
            (float(b[1]), str(p).strip())
            for p, b in zip(paragraphs, boxes)
            if len(b) >= 4 and float(b[1]) >= 0.72 and str(p).strip()
        ]
        if top:
            top.sort(key=lambda x: x[0])
            head_part = "\n".join(t for _, t in top)[:420]
        if bot:
            bot.sort(key=lambda x: x[0])
            tail_part = "\n".join(t for _, t in bot)[:280]
    if not head_part:
        n = len(text)
        if n > 0:
            cutoff = max(240, min(420, n // 4))
            head_part = text[:cutoff]
            if n > cutoff + 120:
                tail_part = text[-min(280, n // 5) :]
    if tail_part:
        return f"{head_part}\n{tail_part}"
    return head_part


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

    feats[21] = 0.0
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


class SupConDocHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 192, emb_dim: int = 128, n_classes: int = 14) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(hidden_dim, emb_dim)
        self.classifier = nn.Linear(emb_dim, n_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm1(self.fc1(x)), approximate="tanh"))
        return F.normalize(self.fc2(h), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        return emb, self.classifier(emb)


def supcon_loss(embs: torch.Tensor, labels: torch.Tensor, temperature: float = 0.12) -> torch.Tensor:
    sim = torch.matmul(embs, embs.T) / temperature
    bsz = labels.shape[0]
    eye = torch.eye(bsz, device=embs.device, dtype=torch.bool)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return torch.tensor(0.0, device=embs.device)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_cnt[valid].float()
    return -mean_log_pos.mean()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def filter_ag_news_short(docs: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    ag_count = 0
    for d in docs:
        if d["source"].startswith("fancyzhx/ag_news"):
            if len(d["text"]) < 180 or ag_count >= cap:
                continue
            ag_count += 1
        out.append(d)
    return out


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
    rng = np.random.default_rng(42)

    train_docs_raw = filter_ag_news_short(load_jsonl(CORPUS_DIR / "train.jsonl"), cap=260)
    val_docs = filter_ag_news_short(load_jsonl(CORPUS_DIR / "val.jsonl"), cap=120)
    test_docs = filter_ag_news_short(load_jsonl(CORPUS_DIR / "test.jsonl"), cap=140)

    train_docs: list[dict[str, Any]] = []
    for d in train_docs_raw:
        has_b = bool(d.get("boxes"))
        if has_b and rng.random() < 0.65:
            stripped = dict(d)
            stripped["paragraphs"] = []
            stripped["boxes"] = []
            train_docs.append(stripped)
        else:
            train_docs.append(d)

    print(
        f"Loaded modality-dropout corpus: train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}",
        flush=True,
    )

    fine_to_idx = {c: i for i, c in enumerate(FINE_14_CLASSES)}
    base_to_idx = {c: i for i, c in enumerate(BASE_8_CLASSES)}
    y_train_fine = np.asarray([fine_to_idx[d["fine_category"]] for d in train_docs], dtype=np.int64)
    y_val_fine = np.asarray([fine_to_idx[d["fine_category"]] for d in val_docs], dtype=np.int64)
    y_val_base = np.asarray([base_to_idx[d["base_category"]] for d in val_docs], dtype=np.int64)
    y_test_base = np.asarray([base_to_idx[d["base_category"]] for d in test_docs], dtype=np.int64)

    tr_texts = [d["text"] for d in train_docs]
    va_texts = [d["text"] for d in val_docs]
    te_texts = [d["text"] for d in test_docs]

    tr_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in train_docs]
    va_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in val_docs]
    te_heads = [extract_head_zone_text(d["text"], d["paragraphs"], d["boxes"]) for d in test_docs]
    va_heads_plain = [extract_head_zone_text(d["text"], None, None) for d in val_docs]
    te_heads_plain = [extract_head_zone_text(d["text"], None, None) for d in test_docs]

    t0 = time.perf_counter()
    s_tr_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in train_docs])
    s_va_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in val_docs])
    s_te_raw = np.vstack([extract_structural_features(d["text"], d["paragraphs"], d["boxes"]) for d in test_docs])
    s_va_plain = np.vstack([extract_structural_features(d["text"], None, None) for d in val_docs])
    s_te_plain = np.vstack([extract_structural_features(d["text"], None, None) for d in test_docs])

    s_mean = np.mean(s_tr_raw, axis=0).astype(np.float32)
    raw_std = np.std(s_tr_raw, axis=0).astype(np.float32)
    s_std = np.where(raw_std > 1e-6, raw_std, 1.0).astype(np.float32)
    struct_scale = 0.25

    def scale_struct(arr: np.ndarray) -> np.ndarray:
        return (np.clip((arr - s_mean) / s_std, -6.0, 6.0) * struct_scale).astype(np.float32)

    xs_tr = csr_matrix(scale_struct(s_tr_raw))
    xs_va = csr_matrix(scale_struct(s_va_raw))
    xs_te = csr_matrix(scale_struct(s_te_raw))
    xs_va_plain = csr_matrix(scale_struct(s_va_plain))
    xs_te_plain = csr_matrix(scale_struct(s_te_plain))

    word_vec = TfidfVectorizer(
        max_features=38000,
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
        max_features=38000,
        min_df=2,
        ngram_range=(3, 5),
        sublinear_tf=True,
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )
    head_vec = TfidfVectorizer(
        max_features=14000,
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
    xh_va_plain = head_vec.transform(va_heads_plain)
    x_all_va = hstack([xw_va, xc_va, xh_va, xs_va], format="csr")
    x_all_va_plain = hstack([xw_va, xc_va, xh_va_plain, xs_va_plain], format="csr")

    xw_te = word_vec.transform(te_texts)
    xc_te = char_vec.transform(te_texts)
    xh_te = head_vec.transform(te_heads)
    xh_te_plain = head_vec.transform(te_heads_plain)
    x_all_te = hstack([xw_te, xc_te, xh_te, xs_te], format="csr")
    x_all_te_plain = hstack([xw_te, xc_te, xh_te_plain, xs_te_plain], format="csr")

    print(f"Vectorized ({x_all_tr.shape[1]} dims) in {time.perf_counter()-t0:.1f}s", flush=True)

    t_lin = time.perf_counter()
    svc = LinearSVC(C=0.65, class_weight="balanced", max_iter=2500, random_state=42)
    svc.fit(x_all_tr, y_train_fine)
    svc_coef = np.asarray(svc.coef_, dtype=np.float32)
    svc_inter = np.asarray(svc.intercept_, dtype=np.float32)
    svc_va_logits = np.asarray(x_all_va_plain @ svc_coef.T + svc_inter, dtype=np.float32)
    svc_t, _, _ = fit_temperature(svc_va_logits, y_val_fine)

    lr = LogisticRegression(C=4.0, max_iter=600, class_weight="balanced", random_state=42)
    lr.fit(x_all_tr, y_train_fine)
    lr_coef = np.asarray(lr.coef_, dtype=np.float32)
    lr_inter = np.asarray(lr.intercept_, dtype=np.float32)
    lr_va_logits = np.asarray(x_all_va_plain @ lr_coef.T + lr_inter, dtype=np.float32)
    lr_t, _, _ = fit_temperature(lr_va_logits, y_val_fine)

    nbsvm_coef, nbsvm_inter = fit_nbsvm_ovr(
        x_text_tr, xs_tr, y_train_fine, len(FINE_14_CLASSES), c_val=0.55
    )
    nbsvm_va_logits = np.asarray(x_all_va_plain @ nbsvm_coef.T + nbsvm_inter, dtype=np.float32)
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

    lin_va_logits = np.asarray(x_all_va_plain @ fused_coef.T + fused_inter, dtype=np.float32)
    lin_t, lin_ece_b, lin_ece_a = fit_temperature(lin_va_logits, y_val_fine)
    lin_te_logits_boxed = np.asarray(x_all_te @ fused_coef.T + fused_inter, dtype=np.float32)
    lin_te_logits_plain = np.asarray(x_all_te_plain @ fused_coef.T + fused_inter, dtype=np.float32)
    lin_te_probs_boxed = sum_fine_probs_to_base8(softmax_np(lin_te_logits_boxed, lin_t))
    lin_te_probs_plain = sum_fine_probs_to_base8(softmax_np(lin_te_logits_plain, lin_t))
    lin_train_s = time.perf_counter() - t_lin

    era_arr = np.array([d["domain_era"] for d in test_docs])
    arch_mask = era_arr == "archival_ocr"
    mod_mask = era_arr == "modern_digital"

    print(
        f"Shortcut-free Linear 14->8 ({lin_train_s:.1f}s)\n"
        f"  PLAIN-TEXT ALL   : {evaluate_slice(lin_te_probs_plain, y_test_base)}\n"
        f"  PLAIN-TEXT MODERN: {evaluate_slice(lin_te_probs_plain[mod_mask], y_test_base[mod_mask])}\n"
        f"  BOXED ALL        : {evaluate_slice(lin_te_probs_boxed, y_test_base)}",
        flush=True,
    )

    t_sup = time.perf_counter()
    svd = TruncatedSVD(n_components=192, n_iter=5, random_state=42)
    z_tr = np.hstack([svd.fit_transform(xw_tr).astype(np.float32), scale_struct(s_tr_raw)])
    z_va = np.hstack([svd.transform(xw_va).astype(np.float32), scale_struct(s_va_plain)])
    z_te_plain = np.hstack([svd.transform(xw_te).astype(np.float32), scale_struct(s_te_plain)])

    sup_model = SupConDocHead(in_dim=z_tr.shape[1], hidden_dim=192, emb_dim=128, n_classes=len(FINE_14_CLASSES))
    opt = torch.optim.AdamW(sup_model.parameters(), lr=3e-3, weight_decay=0.01)
    bsz = 256
    for ep in range(10):
        sup_model.train()
        perm = rng.permutation(len(y_train_fine))
        for st in range(0, len(perm), bsz):
            idx = perm[st : st + bsz]
            bx = torch.from_numpy(z_tr[idx])
            by = torch.from_numpy(y_train_fine[idx])
            embs, lg = sup_model(bx)
            loss = F.cross_entropy(lg, by, label_smoothing=0.05) + 0.35 * supcon_loss(embs, by)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    sup_model.eval()
    with torch.no_grad():
        sup_va_embs, sup_va_logits = sup_model(torch.from_numpy(z_va))
        sup_te_embs, sup_te_logits = sup_model(torch.from_numpy(z_te_plain))
        sup_va_logits_np = sup_va_logits.numpy()
        sup_te_logits_np = sup_te_logits.numpy()
    sup_t, _, _ = fit_temperature(sup_va_logits_np, y_val_fine)
    sup_te_probs = sum_fine_probs_to_base8(softmax_np(sup_te_logits_np, sup_t))
    sup_train_s = time.perf_counter() - t_sup
    print(f"SupCon 128d head ({sup_train_s:.1f}s) plain-text test: {evaluate_slice(sup_te_probs, y_test_base)}", flush=True)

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

    def predict_linear_single(doc: dict[str, Any], plain: bool = False) -> tuple[np.ndarray, np.ndarray]:
        ps = None if plain else doc["paragraphs"]
        bs = None if plain else doc["boxes"]
        sf = extract_structural_features(doc["text"], ps, bs)
        s_scaled = (np.clip((sf - s_mean) / s_std, -6.0, 6.0) * struct_scale).astype(np.float32)
        logits = (struct_coef @ s_scaled + fused_inter).astype(np.float32)
        logits += tfidf_sparse_dot_single(extract_word_ngrams(doc["text"], 1, 3), word_vocab, word_idf, word_coef)
        logits += tfidf_sparse_dot_single(extract_char_wb_ngrams(doc["text"], 3, 5), char_vocab, char_idf, char_coef)
        hz = extract_head_zone_text(doc["text"], ps, bs)
        logits += tfidf_sparse_dot_single(extract_word_ngrams(hz, 1, 2), head_vocab, head_idf, head_coef)
        return sf, logits

    max_lin_diff = 0.0
    for idx in range(min(32, len(test_docs))):
        _, lg = predict_linear_single(test_docs[idx], plain=True)
        max_lin_diff = max(max_lin_diff, float(np.max(np.abs(lg - lin_te_logits_plain[idx]))))
    print(f"Linear manual-vs-scipy max abs diff: {max_lin_diff:.2e}", flush=True)

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for stale in ("encoder_v2.safetensors", "encoder_v2_config.json", "router_v2_fp32.onnx"):
        p = OUT_MODEL_DIR / stale
        if p.exists():
            p.unlink()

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
                "schema_version": "2.1.0",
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

    save_safetensors_np(
        {
            "svd_components": np.ascontiguousarray(svd.components_, dtype=np.float32),
            "fc1_weight": sup_model.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "fc1_bias": sup_model.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "norm1_weight": sup_model.norm1.weight.detach().cpu().numpy().astype(np.float32),
            "norm1_bias": sup_model.norm1.bias.detach().cpu().numpy().astype(np.float32),
            "fc2_weight": sup_model.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "fc2_bias": sup_model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        },
        str(OUT_MODEL_DIR / "supcon_v2.safetensors"),
    )

    (OUT_MODEL_DIR / "ensemble_config.json").write_text(
        json.dumps(
            {
                "schema_version": "2.1.0",
                "fine_classes": list(FINE_14_CLASSES),
                "base_classes": list(BASE_8_CLASSES),
                "fine_to_base_idx": FINE_TO_BASE_IDX,
                "linear_weight": 1.0,
                "encoder_weight": 0.0,
                "linear_temperature": lin_t,
                "encoder_temperature": 1.0,
                "ensemble_temperature": lin_t,
                "confidence_threshold": 0.70,
                "min_alpha_chars": 40,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    per_class_plain = []
    plain_preds = np.argmax(lin_te_probs_plain, axis=1)
    for idx, cls_name in enumerate(BASE_8_CLASSES):
        mask = y_test_base == idx
        sup = int(np.sum(mask))
        rec = float(np.mean(plain_preds[mask] == idx)) if sup else 0.0
        f1 = float(f1_score((y_test_base == idx).astype(int), (plain_preds == idx).astype(int), zero_division=0))
        per_class_plain.append({"category": cls_name, "support": sup, "recall": round(rec, 4), "f1": round(f1, 4)})

    golden_cases = []
    picked_per_cls: Counter[str] = Counter()
    for d in test_docs:
        c = d["base_category"]
        if picked_per_cls[c] >= 2:
            continue
        plain_mode = picked_per_cls[c] == 0
        sf, lg_lin = predict_linear_single(d, plain=plain_mode)
        p_fine = softmax_np(lg_lin.reshape(1, -1), lin_t)[0]
        p_base = sum_fine_probs_to_base8(p_fine.reshape(1, -1))[0]
        pred_idx = int(np.argmax(p_base))
        golden_cases.append(
            {
                "doc_id": d["doc_id"],
                "expected_category": c,
                "domain_era": d["domain_era"],
                "text": d["text"],
                "paragraphs": [] if plain_mode else d["paragraphs"],
                "boxes": [] if plain_mode else d["boxes"],
                "struct_88d": [round(float(v), 6) for v in sf],
                "linear_logits": [round(float(v), 6) for v in lg_lin],
                "encoder_logits": [],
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
        "modality_dropout_rate": 0.65,
        "has_boxes_flag_removed": True,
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
        "linear_v2_plain_text_only": {
            "train_s": round(lin_train_s, 2),
            "temperature": round(lin_t, 4),
            "val_ece_before": round(lin_ece_b, 4),
            "val_ece_after": round(lin_ece_a, 4),
            "manual_vs_scipy_max_diff": max_lin_diff,
            "test_all": evaluate_slice(lin_te_probs_plain, y_test_base),
            "test_archival_ocr": evaluate_slice(lin_te_probs_plain[arch_mask], y_test_base[arch_mask]),
            "test_modern_digital": evaluate_slice(lin_te_probs_plain[mod_mask], y_test_base[mod_mask]),
            "per_class": per_class_plain,
        },
        "linear_v2_with_boxes": {
            "test_all": evaluate_slice(lin_te_probs_boxed, y_test_base),
            "test_archival_ocr": evaluate_slice(lin_te_probs_boxed[arch_mask], y_test_base[arch_mask]),
            "test_modern_digital": evaluate_slice(lin_te_probs_boxed[mod_mask], y_test_base[mod_mask]),
        },
        "supcon_128d_v2": {
            "train_s": round(sup_train_s, 2),
            "test_plain_text_all": evaluate_slice(sup_te_probs, y_test_base),
        },
        "artifact_sizes_mb": artifact_sizes,
        "golden_parity_cases": len(golden_cases),
    }
    BENCH_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCH_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run_training()
