import json
import math
import pathlib
import urllib.request
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

BASE_URL = "https://huggingface.co/Snowflake/snowflake-arctic-embed-xs/resolve/main"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "training" / ".cache" / "arctic_embed_xs"
OUT_DIR = REPO_ROOT / "models" / "arctic_embed_xs"


def download_file(name: str, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    url = f"{BASE_URL}/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "sbup-model-exporter/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return dest


def load_vocab(vocab_path: pathlib.Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            tok = line.rstrip("\r\n")
            vocab[tok] = idx
    return vocab


def is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    import unicodedata
    return unicodedata.category(ch).startswith("P")


def strip_accents(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def wordpiece_encode(text: str, vocab: dict[str, int], max_len: int = 128) -> list[int]:
    cleaned = strip_accents(text.lower())
    basic_tokens: list[str] = []
    cur: list[str] = []
    for ch in cleaned:
        if ch.isspace() or ord(ch) == 0 or ord(ch) == 0xFFFD:
            if cur:
                basic_tokens.append("".join(cur))
                cur = []
        elif is_punctuation(ch):
            if cur:
                basic_tokens.append("".join(cur))
                cur = []
            basic_tokens.append(ch)
        else:
            cur.append(ch)
    if cur:
        basic_tokens.append("".join(cur))

    unk_id = vocab["[UNK]"]
    ids = [vocab["[CLS]"]]
    for tok in basic_tokens:
        if len(tok) > 100:
            ids.append(unk_id)
            continue
        start = 0
        sub_ids: list[int] = []
        bad = False
        while start < len(tok):
            end = len(tok)
            found = None
            while start < end:
                piece = tok[start:end] if start == 0 else "##" + tok[start:end]
                if piece in vocab:
                    found = vocab[piece]
                    break
                end -= 1
            if found is None:
                bad = True
                break
            sub_ids.append(found)
            start = end
        if bad:
            ids.append(unk_id)
        else:
            ids.extend(sub_ids)
        if len(ids) >= max_len - 1:
            break
    ids = ids[: max_len - 1]
    ids.append(vocab["[SEP]"])
    return ids


def bert_forward_fp32(ids: list[int], sd: dict[str, torch.Tensor], cfg: dict) -> list[float]:
    t = torch.tensor(ids, dtype=torch.long)
    seq_len = t.shape[0]
    pos = torch.arange(seq_len, dtype=torch.long)
    tt = torch.zeros(seq_len, dtype=torch.long)

    def get(k: str) -> torch.Tensor:
        if k in sd:
            return sd[k].float()
        if "bert." + k in sd:
            return sd["bert." + k].float()
        raise KeyError(k)

    x = (
        get("embeddings.word_embeddings.weight")[t]
        + get("embeddings.position_embeddings.weight")[pos]
        + get("embeddings.token_type_embeddings.weight")[tt]
    )
    eps = float(cfg.get("layer_norm_eps", 1e-12))
    x = F.layer_norm(
        x,
        (x.shape[-1],),
        get("embeddings.LayerNorm.weight"),
        get("embeddings.LayerNorm.bias"),
        eps,
    )

    n_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg["hidden_size"]) // n_heads
    scale = 1.0 / math.sqrt(head_dim)

    for layer in range(int(cfg["num_hidden_layers"])):
        p = f"encoder.layer.{layer}"
        q = F.linear(x, get(f"{p}.attention.self.query.weight"), get(f"{p}.attention.self.query.bias"))
        k = F.linear(x, get(f"{p}.attention.self.key.weight"), get(f"{p}.attention.self.key.bias"))
        v = F.linear(x, get(f"{p}.attention.self.value.weight"), get(f"{p}.attention.self.value.bias"))
        qh = q.view(seq_len, n_heads, head_dim).transpose(0, 1)
        kh = k.view(seq_len, n_heads, head_dim).transpose(0, 1)
        vh = v.view(seq_len, n_heads, head_dim).transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, vh).transpose(0, 1).contiguous().view(seq_len, -1)
        attn_out = F.linear(ctx, get(f"{p}.attention.output.dense.weight"), get(f"{p}.attention.output.dense.bias"))
        x = F.layer_norm(
            x + attn_out,
            (x.shape[-1],),
            get(f"{p}.attention.output.LayerNorm.weight"),
            get(f"{p}.attention.output.LayerNorm.bias"),
            eps,
        )
        inter = F.linear(x, get(f"{p}.intermediate.dense.weight"), get(f"{p}.intermediate.dense.bias"))
        inter = F.gelu(inter)
        ffn_out = F.linear(inter, get(f"{p}.output.dense.weight"), get(f"{p}.output.dense.bias"))
        x = F.layer_norm(
            x + ffn_out,
            (x.shape[-1],),
            get(f"{p}.output.LayerNorm.weight"),
            get(f"{p}.output.LayerNorm.bias"),
            eps,
        )

    cls = x[0]
    cls = cls / cls.norm(p=2).clamp(min=1e-12)
    return [float(v) for v in cls.tolist()]


def quantize_rowwise_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    max_abs = wf.abs().amax(dim=1).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.round(wf / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = download_file("config.json", CACHE_DIR / "config.json")
    vocab_path = download_file("vocab.txt", CACHE_DIR / "vocab.txt")
    weights_path = download_file("model.safetensors", CACHE_DIR / "model.safetensors")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vocab = load_vocab(vocab_path)
    sd = load_file(str(weights_path))

    def get(k: str) -> torch.Tensor:
        if k in sd:
            return sd[k]
        if "bert." + k in sd:
            return sd["bert." + k]
        raise KeyError(k)

    packed: dict[str, torch.Tensor] = {}
    q_we, s_we = quantize_rowwise_int8(get("embeddings.word_embeddings.weight"))
    packed["embeddings.word_embeddings.q"] = q_we
    packed["embeddings.word_embeddings.scale"] = s_we
    packed["embeddings.position_embeddings.weight"] = get("embeddings.position_embeddings.weight").float().contiguous()
    packed["embeddings.token_type_embeddings.weight"] = get("embeddings.token_type_embeddings.weight").float().contiguous()
    packed["embeddings.LayerNorm.weight"] = get("embeddings.LayerNorm.weight").float().contiguous()
    packed["embeddings.LayerNorm.bias"] = get("embeddings.LayerNorm.bias").float().contiguous()

    n_layers = int(cfg["num_hidden_layers"])
    for layer in range(n_layers):
        p = f"encoder.layer.{layer}"
        for mat in [
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ]:
            q, s = quantize_rowwise_int8(get(f"{p}.{mat}.weight"))
            packed[f"{p}.{mat}.q"] = q
            packed[f"{p}.{mat}.scale"] = s
            packed[f"{p}.{mat}.bias"] = get(f"{p}.{mat}.bias").float().contiguous()
        for ln in ["attention.output.LayerNorm", "output.LayerNorm"]:
            packed[f"{p}.{ln}.weight"] = get(f"{p}.{ln}.weight").float().contiguous()
            packed[f"{p}.{ln}.bias"] = get(f"{p}.{ln}.bias").float().contiguous()

    out_st = OUT_DIR / "arctic_embed_xs_int8.safetensors"
    save_file(packed, str(out_st))
    (OUT_DIR / "vocab.txt").write_bytes(vocab_path.read_bytes())

    meta = {
        "model_id": "Snowflake/snowflake-arctic-embed-xs",
        "architecture": "bert_int8_rowwise",
        "hidden_size": int(cfg["hidden_size"]),
        "num_hidden_layers": n_layers,
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "vocab_size": int(cfg["vocab_size"]),
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "layer_norm_eps": float(cfg.get("layer_norm_eps", 1e-12)),
        "query_prefix": QUERY_PREFIX,
        "default_max_seq_len": 128,
    }
    (OUT_DIR / "arctic_embed_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    golden_texts = [
        ("query", QUERY_PREFIX + "electricity utility bill payment receipt"),
        ("doc", "Meralco Statement of Account kilowatt hours electricity charges due date"),
        ("doc", "Software engineer resume skills Rust Python distributed systems"),
        ("query", QUERY_PREFIX + "quarterly financial audit invoice"),
        ("doc", "Annual tax invoice subtotal 1250 USD payment due net 30"),
    ]
    golden = []
    with torch.no_grad():
        for kind, txt in golden_texts:
            ids = wordpiece_encode(txt, vocab, max_len=128)
            vec = bert_forward_fp32(ids, sd, cfg)
            golden.append({"kind": kind, "text": txt, "token_ids": ids, "embedding_f32": vec})
    (OUT_DIR / "arctic_embed_golden.json").write_text(json.dumps(golden), encoding="utf-8")

    v0 = np.array(golden[0]["embedding_f32"])
    v1 = np.array(golden[1]["embedding_f32"])
    v2 = np.array(golden[2]["embedding_f32"])
    print(
        f"Exported {out_st.name} ({out_st.stat().st_size / (1024 * 1024):.2f} MB) | "
        f"cos(bill_q, meralco_doc)={float(np.dot(v0, v1)):.4f} vs cos(bill_q, resume_doc)={float(np.dot(v0, v2)):.4f}"
    )


if __name__ == "__main__":
    main()
