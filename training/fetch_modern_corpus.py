from __future__ import annotations

import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

SBUP_ROOT = Path(__file__).resolve().parents[1]
RVL_CACHE_DIR = SBUP_ROOT.parent / "tiny-doc-router-scratch" / ".cache" / "hf_slices"
OUT_CACHE_DIR = SBUP_ROOT / ".cache" / "modern_corpus_v2"
HF_PARQUET_API = "https://datasets-server.huggingface.co/parquet"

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

RVL16_TO_BASE8 = {
    "invoice": "finance_receipts",
    "budget": "finance_receipts",
    "form": "forms_applications",
    "questionnaire": "forms_applications",
    "letter": "letters_memos",
    "memo": "letters_memos",
    "handwritten": "letters_memos",
    "file_folder": "letters_memos",
    "email": "emails_messages",
    "scientific_report": "reports_academic",
    "scientific_publication": "reports_academic",
    "specification": "specs_manuals",
    "presentation": "slides_media",
    "news_article": "slides_media",
    "advertisement": "slides_media",
    "resume": "resumes_profiles",
}

DOCLAYNET_FINE = {
    "financial_reports": "budget",
    "government_tenders": "form",
    "laws_and_regulations": "letter",
    "scientific_articles": "scientific_report",
    "manuals": "specification",
    "patents": "specification",
}

RVL16_TO_FINE14 = {
    "invoice": "invoice",
    "budget": "budget",
    "form": "form",
    "questionnaire": "questionnaire",
    "letter": "letter",
    "memo": "memo",
    "handwritten": "handwritten",
    "file_folder": "handwritten",
    "email": "email",
    "scientific_report": "scientific_report",
    "scientific_publication": "scientific_report",
    "specification": "specification",
    "presentation": "presentation",
    "news_article": "news_article",
    "advertisement": "advertisement",
    "resume": "resume",
}


DOCLAYNET_TO_BASE8 = {
    "financial_reports": "finance_receipts",
    "government_tenders": "forms_applications",
    "laws_and_regulations": "letters_memos",
    "scientific_articles": "reports_academic",
    "manuals": "specs_manuals",
    "patents": "specs_manuals",
}


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = int(size)
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = (
            self.size - 1
            if size is None or size < 0
            else min(self.size - 1, self.pos + size - 1)
        )
        if end < self.pos:
            return b""
        last_err: Exception | None = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url,
                    headers={
                        "Range": f"bytes={self.pos}-{end}",
                        "User-Agent": "sbup-router-v2/0.1",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        assert last_err is not None
        raise last_err


def fetch_json(url: str) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "sbup-router-v2/0.1"}
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def list_shards(dataset: str, split: str) -> list[dict[str, Any]]:
    url = f"{HF_PARQUET_API}?dataset={urllib.parse.quote(dataset, safe='')}"
    meta = fetch_json(url)
    shards = [f for f in meta.get("parquet_files", []) if f.get("split") == split]
    shards.sort(key=lambda x: str(x.get("filename", "")))
    return shards


def alpha_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


def stable_split(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 85:
        return "val"
    return "test"


def clamp_box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    a0 = max(0.0, min(1.0, x0))
    b0 = max(0.0, min(1.0, y0))
    a1 = max(a0, min(1.0, x1))
    b1 = max(b0, min(1.0, y1))
    return [round(a0, 4), round(b0, 4), round(a1, 4), round(b1, 4)]


def make_record(
    doc_id: str,
    base_category: str,
    fine_category: str | None,
    source: str,
    domain_era: str,
    text: str,
    paragraphs: list[str],
    boxes: list[list[float]],
) -> dict[str, Any] | None:
    clean_text = text.strip()[:8000]
    if alpha_count(clean_text) < 40:
        return None
    if len(paragraphs) > 160:
        paragraphs = paragraphs[:160]
        boxes = boxes[:160]
    return {
        "doc_id": doc_id,
        "base_category": base_category,
        "fine_category": fine_category,
        "source": source,
        "domain_era": domain_era,
        "text": clean_text,
        "paragraphs": paragraphs,
        "boxes": boxes,
    }


def load_rvl_splits() -> dict[str, list[dict[str, Any]]]:
    mapping = {"train": "train", "validation": "val", "test": "test"}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rvl_split, target_split in mapping.items():
        src_file = RVL_CACHE_DIR / f"rvl_ocr_full_{rvl_split}.jsonl"
        if not src_file.is_file():
            raise FileNotFoundError(f"missing cached RVL-CDIP split: {src_file}")
        for line in src_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            fine_raw = str(obj.get("category", "")).strip()
            base = RVL16_TO_BASE8.get(fine_raw)
            fine = RVL16_TO_FINE14.get(fine_raw)
            if base is None or fine is None:
                continue
            rec = make_record(
                doc_id=str(obj["doc_id"]),
                base_category=base,
                fine_category=fine,
                source=f"HAMMALE/rvl_cdip_OCR:{rvl_split}",
                domain_era="archival_ocr",
                text=str(obj.get("text", "")),
                paragraphs=[str(p) for p in obj.get("paragraphs", [])],
                boxes=[[float(v) for v in b[:4]] for b in obj.get("boxes", [])],
            )
            if rec is not None:
                out[target_split].append(rec)
    return out


def parse_doclaynet_cells(
    cells_raw: Any, width: float, height: float
) -> tuple[str, list[str], list[list[float]]]:
    flat: list[dict[str, Any]] = []
    if isinstance(cells_raw, list):
        for group in cells_raw:
            if isinstance(group, list):
                for item in group:
                    if isinstance(item, dict):
                        flat.append(item)
            elif isinstance(group, dict):
                flat.append(group)
    w_den = width if width > 1.0 else 1.0
    h_den = height if height > 1.0 else 1.0
    if w_den <= 1.0 or h_den <= 1.0:
        for item in flat:
            b = item.get("bbox")
            if isinstance(b, list) and len(b) >= 4:
                w_den = max(w_den, float(b[0]) + max(0.0, float(b[2])))
                h_den = max(h_den, float(b[1]) + max(0.0, float(b[3])))
    paras: list[str] = []
    boxes: list[list[float]] = []
    for item in flat:
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        b = item.get("bbox")
        if isinstance(b, list) and len(b) >= 4:
            x, y, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            x1 = x + bw if (x + bw <= w_den * 1.08 and bw > 0.0) else bw
            y1 = y + bh if (y + bh <= h_den * 1.08 and bh > 0.0) else bh
            boxes.append(clamp_box(x / w_den, y / h_den, x1 / w_den, y1 / h_den))
        else:
            boxes.append([0.0, 0.0, 1.0, 1.0])
        paras.append(txt)
    return "\n".join(paras), paras, boxes


def fetch_doclaynet_split(
    hf_split: str, per_cat_cap: int, max_pages_per_file: int
) -> list[dict[str, Any]]:
    shards = list_shards("docling-project/DocLayNet-v1.2", hf_split)
    if hf_split == "train":
        stride = max(1, len(shards) // 18)
        candidate_indices = list(range(0, len(shards), stride))
        if (len(shards) - 1) not in candidate_indices:
            candidate_indices.append(len(shards) - 1)
    else:
        candidate_indices = list(range(len(shards)))

    def probe_shard(idx: int) -> tuple[int, list[tuple[int, str]]]:
        s = shards[idx]
        pf = pq.ParquetFile(HttpRangeFile(s["url"], s["size"]))
        found: list[tuple[int, str]] = []
        n_rg = pf.metadata.num_row_groups
        step = 2 if hf_split == "train" and n_rg > 4 else 1
        for rg in range(0, n_rg, step):
            meta_col = pf.read_row_group(rg, columns=["metadata"])["metadata"].to_pylist()
            if meta_col:
                c = str(meta_col[0].get("doc_category", ""))
                found.append((rg, c))
        return idx, found

    cat_rgs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for idx, found in pool.map(probe_shard, candidate_indices):
            for rg, cat in found:
                if cat in DOCLAYNET_TO_BASE8:
                    cat_rgs[cat].append((idx, rg))

    if hf_split == "train" and len(cat_rgs.get("manuals", [])) < 6:
        extra_indices = [
            i for i in range(len(shards)) if i not in candidate_indices and i >= len(shards) // 2
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idx, found in pool.map(probe_shard, extra_indices[:18]):
                for rg, cat in found:
                    if cat in DOCLAYNET_TO_BASE8:
                        cat_rgs[cat].append((idx, rg))

    selected_pairs: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    rgs_needed = max(4, (per_cat_cap // 20) + 2)
    for cat in DOCLAYNET_TO_BASE8:
        avail = cat_rgs.get(cat, [])
        if not avail:
            continue
        step = max(1, len(avail) // rgs_needed)
        chosen = avail[::step][:rgs_needed]
        for pair in chosen:
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                selected_pairs.append(pair)

    def read_pair(pair: tuple[int, int]) -> list[tuple[str, str, str, list[str], list[list[float]]]]:
        idx, rg = pair
        s = shards[idx]
        pf = pq.ParquetFile(HttpRangeFile(s["url"], s["size"]))
        tbl = pf.read_row_group(rg, columns=["metadata", "pdf_cells"])
        metas = tbl["metadata"].to_pylist()
        cells_col = tbl["pdf_cells"].to_pylist()
        rows_out: list[tuple[str, str, str, list[str], list[list[float]]]] = []
        for m, cells in zip(metas, cells_col):
            cat = str(m.get("doc_category", ""))
            if cat not in DOCLAYNET_TO_BASE8:
                continue
            fname = str(m.get("original_filename", f"{idx}_{rg}"))
            w = float(m.get("original_width") or m.get("coco_width") or 1000.0)
            h = float(m.get("original_height") or m.get("coco_height") or 1000.0)
            text, paras, boxes = parse_doclaynet_cells(cells, w, h)
            rows_out.append((cat, fname, text, paras, boxes))
        return rows_out

    cat_counts: Counter[str] = Counter()
    file_counts: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for batch in pool.map(read_pair, selected_pairs):
            for cat, fname, text, paras, boxes in batch:
                if cat_counts[cat] >= per_cat_cap:
                    continue
                if file_counts[fname] >= max_pages_per_file:
                    continue
                base = DOCLAYNET_TO_BASE8[cat]
                rec = make_record(
                    doc_id=f"dln_{hf_split}_{cat}_{cat_counts[cat]:04d}",
                    base_category=base,
                    fine_category=DOCLAYNET_FINE[cat],
                    source=f"docling-project/DocLayNet-v1.2:{hf_split}:{cat}",
                    domain_era="modern_digital",
                    text=text,
                    paragraphs=paras,
                    boxes=boxes,
                )
                if rec is not None:
                    records.append(rec)
                    cat_counts[cat] += 1
                    file_counts[fname] += 1
    return records


def fetch_cord_v2() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_map = {"train": ("train", 650), "validation": ("val", 100), "test": ("test", 100)}
    for hf_split, (target, cap) in split_map.items():
        shards = list_shards("naver-clova-ix/cord-v2", hf_split)
        idx = 0
        for s in shards:
            if len(out[target]) >= cap:
                break
            pf = pq.ParquetFile(HttpRangeFile(s["url"], s["size"]))
            tbl = pf.read(columns=["ground_truth"])
            for raw in tbl["ground_truth"].to_pylist():
                if len(out[target]) >= cap:
                    break
                gt = json.loads(raw)
                img_sz = gt.get("meta", {}).get("image_size", {})
                w = float(img_sz.get("width") or 1000.0)
                h = float(img_sz.get("height") or 1000.0)
                paras: list[str] = []
                boxes: list[list[float]] = []
                for line in gt.get("valid_line", []):
                    words = line.get("words", [])
                    if not words:
                        continue
                    ltxt = " ".join(str(wd.get("text", "")).strip() for wd in words if wd.get("text"))
                    if not ltxt:
                        continue
                    xs: list[float] = []
                    ys: list[float] = []
                    for wd in words:
                        q = wd.get("quad", {})
                        for k in ("x1", "x2", "x3", "x4"):
                            if k in q:
                                xs.append(float(q[k]))
                        for k in ("y1", "y2", "y3", "y4"):
                            if k in q:
                                ys.append(float(q[k]))
                    if xs and ys:
                        boxes.append(clamp_box(min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h))
                    else:
                        boxes.append([0.0, 0.0, 1.0, 1.0])
                    paras.append(ltxt)
                text = "\n".join(paras)
                rec = make_record(
                    doc_id=f"cord_{hf_split}_{idx:04d}",
                    base_category="finance_receipts",
                    fine_category="invoice",
                    source=f"naver-clova-ix/cord-v2:{hf_split}",
                    domain_era="modern_digital",
                    text=text,
                    paragraphs=paras,
                    boxes=boxes,
                )
                idx += 1
                if rec is not None:
                    out[target].append(rec)
    return out


def fetch_mychen_invoices() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_map = {"train": ("train", 350), "valid": ("val", 70), "test": ("test", 70)}
    for hf_split, (target, cap) in split_map.items():
        shards = list_shards("mychen76/invoices-and-receipts_ocr_v1", hf_split)
        idx = 0
        for s in shards:
            if len(out[target]) >= cap:
                break
            pf = pq.ParquetFile(HttpRangeFile(s["url"], s["size"]))
            for rg in range(pf.metadata.num_row_groups):
                if len(out[target]) >= cap:
                    break
                tbl = pf.read_row_group(rg, columns=["raw_data"])
                for raw in tbl["raw_data"].to_pylist():
                    if len(out[target]) >= cap:
                        break
                    try:
                        obj = json.loads(raw)
                        words_raw = obj.get("ocr_words", "[]")
                        words = ast.literal_eval(words_raw) if isinstance(words_raw, str) else list(words_raw)
                        paras = [str(w).strip() for w in words if str(w).strip()]
                        text = "\n".join(paras)
                    except Exception:
                        continue
                    rec = make_record(
                        doc_id=f"mychen_{hf_split}_{idx:04d}",
                        base_category="finance_receipts",
                        fine_category="invoice",
                        source=f"mychen76/invoices-and-receipts_ocr_v1:{hf_split}",
                        domain_era="modern_digital",
                        text=text,
                        paragraphs=paras[:120],
                        boxes=[[0.0, 0.0, 1.0, 1.0]] * min(len(paras), 120),
                    )
                    idx += 1
                    if rec is not None:
                        out[target].append(rec)
    return out


def fetch_funsd() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for hf_split in ("train", "test"):
        shards = list_shards("nielsr/funsd-layoutlmv3", hf_split)
        idx = 0
        for s in shards:
            pf = pq.ParquetFile(HttpRangeFile(s["url"], s["size"]))
            tbl = pf.read(columns=["tokens", "bboxes"])
            for toks, bbs in zip(tbl["tokens"].to_pylist(), tbl["bboxes"].to_pylist()):
                paras: list[str] = []
                boxes: list[list[float]] = []
                cur_words: list[str] = []
                cur_box = [1.0, 1.0, 0.0, 0.0]
                last_y = -1.0
                for tok, bb in zip(toks, bbs):
                    t = str(tok).strip()
                    if not t or len(bb) < 4:
                        continue
                    x0, y0, x1, y1 = bb[0] / 1000.0, bb[1] / 1000.0, bb[2] / 1000.0, bb[3] / 1000.0
                    if cur_words and abs(y0 - last_y) > 0.022:
                        paras.append(" ".join(cur_words))
                        boxes.append(clamp_box(*cur_box))
                        cur_words = []
                        cur_box = [1.0, 1.0, 0.0, 0.0]
                    cur_words.append(t)
                    cur_box = [
                        min(cur_box[0], x0),
                        min(cur_box[1], y0),
                        max(cur_box[2], x1),
                        max(cur_box[3], y1),
                    ]
                    last_y = y0
                if cur_words:
                    paras.append(" ".join(cur_words))
                    boxes.append(clamp_box(*cur_box))
                text = "\n".join(paras)
                if hf_split == "test":
                    target = "test"
                else:
                    target = "val" if (idx % 5 == 0) else "train"
                rec = make_record(
                    doc_id=f"funsd_{hf_split}_{idx:04d}",
                    base_category="forms_applications",
                    fine_category="form",
                    source=f"nielsr/funsd-layoutlmv3:{hf_split}",
                    domain_era="modern_digital",
                    text=text,
                    paragraphs=paras,
                    boxes=boxes,
                )
                idx += 1
                if rec is not None:
                    out[target].append(rec)
    return out


def fetch_enron() -> dict[str, list[dict[str, Any]]]:
    caps = {"train": 1000, "val": 220, "test": 220}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    shards = list_shards("corbt/enron-emails", "train")
    pf = pq.ParquetFile(HttpRangeFile(shards[0]["url"], shards[0]["size"]))
    seen_hashes: set[str] = set()
    idx = 0
    for rg in range(min(6, pf.metadata.num_row_groups)):
        if all(len(out[k]) >= caps[k] for k in caps):
            break
        tbl = pf.read_row_group(rg, columns=["message_id", "subject", "from", "to", "date", "body"])
        mids = tbl["message_id"].to_pylist()
        subjs = tbl["subject"].to_pylist()
        froms = tbl["from"].to_pylist()
        tos = tbl["to"].to_pylist()
        dates_us = tbl["date"].cast(pa.int64()).to_pylist()
        bodies = tbl["body"].to_pylist()
        for mid, subj, frm, to_list, dt_us, body in zip(mids, subjs, froms, tos, dates_us, bodies):
            if all(len(out[k]) >= caps[k] for k in caps):
                break
            to_str = ", ".join(str(x) for x in (to_list or [])[:4])
            dt_str = ""
            if isinstance(dt_us, int):
                try:
                    dt_str = datetime.datetime.fromtimestamp(
                        dt_us / 1_000_000.0, tz=datetime.timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC")
                except Exception:
                    dt_str = ""
            header = f"From: {frm or ''}\nTo: {to_str}\nDate: {dt_str}\nSubject: {subj or ''}\n\n"
            text = (header + str(body or "")).strip()
            h = hashlib.sha256(text[:500].encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            target = stable_split(str(mid or h))
            if len(out[target]) >= caps[target]:
                continue
            rec = make_record(
                doc_id=f"enron_{idx:05d}",
                base_category="emails_messages",
                fine_category="email",
                source="corbt/enron-emails:train",
                domain_era="modern_digital",
                text=text,
                paragraphs=[],
                boxes=[],
            )
            idx += 1
            if rec is not None:
                out[target].append(rec)
    return out


def fetch_resumes() -> dict[str, list[dict[str, Any]]]:
    caps = {"train": 1000, "val": 220, "test": 220}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    shards = list_shards("InferencePrince555/Resume-Dataset", "train")
    pf = pq.ParquetFile(HttpRangeFile(shards[0]["url"], shards[0]["size"]))
    seen_hashes: set[str] = set()
    idx = 0
    for rg in range(min(4, pf.metadata.num_row_groups)):
        if all(len(out[k]) >= caps[k] for k in caps):
            break
        tbl = pf.read_row_group(rg, columns=["Resume_test"])
        for raw in tbl["Resume_test"].to_pylist():
            if all(len(out[k]) >= caps[k] for k in caps):
                break
            text = str(raw or "").strip()
            h = hashlib.sha256(text[:400].lower().encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            target = stable_split(h)
            if len(out[target]) >= caps[target]:
                continue
            rec = make_record(
                doc_id=f"resume_{idx:05d}",
                base_category="resumes_profiles",
                fine_category="resume",
                source="InferencePrince555/Resume-Dataset:train",
                domain_era="modern_digital",
                text=text,
                paragraphs=[],
                boxes=[],
            )
            idx += 1
            if rec is not None:
                out[target].append(rec)
    return out


def fetch_ag_news() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    train_shard = list_shards("fancyzhx/ag_news", "train")[0]
    pf_tr = pq.ParquetFile(HttpRangeFile(train_shard["url"], train_shard["size"]))
    tbl_tr = pf_tr.read_row_group(0, columns=["text"])
    for idx, raw in enumerate(tbl_tr["text"].to_pylist()):
        if len(out["train"]) >= 900 and len(out["val"]) >= 200:
            break
        target = "val" if (idx % 5 == 0 and len(out["val"]) < 200) else "train"
        if target == "train" and len(out["train"]) >= 900:
            continue
        rec = make_record(
            doc_id=f"agnews_tr_{idx:05d}",
            base_category="slides_media",
            fine_category="news_article",
            source="fancyzhx/ag_news:train",
            domain_era="modern_digital",
            text=str(raw or ""),
            paragraphs=[],
            boxes=[],
        )
        if rec is not None:
            out[target].append(rec)

    test_shard = list_shards("fancyzhx/ag_news", "test")[0]
    pf_te = pq.ParquetFile(HttpRangeFile(test_shard["url"], test_shard["size"]))
    tbl_te = pf_te.read_row_group(0, columns=["text"])
    for idx, raw in enumerate(tbl_te["text"].to_pylist()):
        if len(out["test"]) >= 220:
            break
        rec = make_record(
            doc_id=f"agnews_te_{idx:05d}",
            base_category="slides_media",
            fine_category="news_article",
            source="fancyzhx/ag_news:test",
            domain_era="modern_digital",
            text=str(raw or ""),
            paragraphs=[],
            boxes=[],
        )
        if rec is not None:
            out["test"].append(rec)
    return out


def build_modern_corpus(force: bool = False) -> dict[str, Any]:
    OUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_CACHE_DIR / "corpus_manifest.json"
    if (
        not force
        and manifest_path.is_file()
        and all((OUT_CACHE_DIR / f"{s}.jsonl").is_file() for s in ("train", "val", "test"))
    ):
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    print("Loading cached HAMMALE/rvl_cdip_OCR full splits...", flush=True)
    rvl = load_rvl_splits()
    for s in splits:
        splits[s].extend(rvl[s])

    print("Streaming docling-project/DocLayNet-v1.2 (text + 2D boxes only)...", flush=True)
    splits["train"].extend(fetch_doclaynet_split("train", per_cat_cap=420, max_pages_per_file=4))
    splits["val"].extend(fetch_doclaynet_split("validation", per_cat_cap=160, max_pages_per_file=4))
    splits["test"].extend(fetch_doclaynet_split("test", per_cat_cap=160, max_pages_per_file=4))

    print("Streaming CORD-v2 receipts, mychen76 invoices, FUNSD forms, Enron emails, Resumes, AG News...", flush=True)
    for fn in (fetch_cord_v2, fetch_mychen_invoices, fetch_funsd, fetch_enron, fetch_resumes, fetch_ag_news):
        part = fn()
        for s in splits:
            splits[s].extend(part[s])

    manifest: dict[str, Any] = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "splits": {},
    }
    for s, rows in splits.items():
        out_file = OUT_CACHE_DIR / f"{s}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        by_cat = Counter(r["base_category"] for r in rows)
        by_era = Counter(r["domain_era"] for r in rows)
        by_src = Counter(r["source"].split(":")[0] for r in rows)
        manifest["splits"][s] = {
            "total": len(rows),
            "by_base_category": dict(sorted(by_cat.items())),
            "by_era": dict(sorted(by_era.items())),
            "by_source": dict(sorted(by_src.items())),
        }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = build_modern_corpus(force=True)
    print(json.dumps(summary, indent=2))
