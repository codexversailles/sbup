from __future__ import annotations

import datetime as dt
import json
import math
import re as std_re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB_PATH = REPO_ROOT / "contracts" / "vocab.json"
DEFAULT_MERGES_PATH = REPO_ROOT / "contracts" / "merges.txt"

_CTRL_RE = std_re.compile(r"[\x00-\x1f\x7f]+")
_SLOT_UNSAFE_RE = std_re.compile(r'[\x00-\x1f\x7f"|=:]+')

LayerKV = tuple[torch.Tensor, torch.Tensor]
CopyCache = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]
KVCache = tuple[list[LayerKV], CopyCache]


def sanitize_prompt_field(text: str, max_len: int = 160) -> str:
    cleaned = _CTRL_RE.sub(" ", str(text))
    cleaned = std_re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def sanitize_slot_display(text: str, max_len: int, keep_basename: bool) -> str:
    cleaned = _SLOT_UNSAFE_RE.sub(" ", str(text))
    cleaned = std_re.sub(r"\s+", " ", cleaned).strip()
    if keep_basename and "/" in cleaned:
        parent, base = cleaned.rsplit("/", 1)
        parent_last = parent.rsplit("/", 1)[-1]
        short = f"{base} ({parent_last})" if parent_last else base
        if len(short) <= max_len:
            return short
        return base[:max_len]
    return cleaned[:max_len]


def expand_when_preset(when: str, today_iso: str) -> tuple[str, str]:
    ref = compute_reference_dates(today_iso)
    if when == "yesterday":
        return ref["y"], ref["y"]
    if when == "last_week":
        return ref["w"], ref["d"]
    if when == "this_month":
        return ref["m"], ref["d"]
    if when == "last_month":
        return ref["ps"], ref["pe"]
    if when == "this_year":
        return ref["yr"], ref["d"]
    if len(when) == 4 and when.isdigit():
        return f"{when}-01-01", f"{when}-12-31"
    return ref["d"], ref["d"]


def compute_reference_dates(today_iso: str) -> dict[str, str]:
    y, m, d = (int(x) for x in today_iso.split("-"))
    today = dt.date(y, m, d)
    yest = today - dt.timedelta(days=1)
    week_start = today - dt.timedelta(days=7)
    month_start = dt.date(y, m, 1)
    prev_month_end = month_start - dt.timedelta(days=1)
    prev_month_start = dt.date(prev_month_end.year, prev_month_end.month, 1)
    year_start = dt.date(y, 1, 1)
    return {
        "d": today.isoformat(),
        "y": yest.isoformat(),
        "w": week_start.isoformat(),
        "m": month_start.isoformat(),
        "ps": prev_month_start.isoformat(),
        "pe": prev_month_end.isoformat(),
        "yr": year_start.isoformat(),
    }


def format_reference_line(today_iso: str) -> str:
    r = compute_reference_dates(today_iso)
    return (
        f"ref: d={r['d']} y={r['y']} w={r['w']} "
        f"m={r['m']} p={r['ps']}..{r['pe']} yr={r['yr']}"
    )


def _merge_sequence(
    ids: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    merged: list[int] = []
    i = 0
    n = len(ids)
    left, right = pair
    while i < n:
        if i + 1 < n and ids[i] == left and ids[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return tuple(merged)


class BrainBpeTokenizer:
    def __init__(
        self,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        merges_path: Path | str = DEFAULT_MERGES_PATH,
    ) -> None:
        self.vocab_path = Path(vocab_path)
        self.merges_path = Path(merges_path)
        payload = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        self.vocab_size = int(payload["vocab_size"])
        self._regex = re.compile(str(payload["pretokenize_pattern"]))
        self.special_tokens: dict[str, int] = {
            str(k): int(v) for k, v in payload.get("special_tokens", {}).items()
        }
        self.special_ids: frozenset[int] = frozenset(self.special_tokens.values())
        self.pad_id = self.special_tokens.get("<|pad|>", 4088)
        self.bos_id = self.special_tokens.get("<|bos|>", 4089)
        self.eos_id = self.special_tokens.get("<|eos|>", 4090)
        self.sep_id = self.special_tokens.get("<|sep|>", 4091)
        self.doc_id = self.special_tokens.get("<|doc|>", 4092)
        self.query_id = self.special_tokens.get("<|query|>", 4093)
        self.json_id = self.special_tokens.get("<|json|>", 4094)
        self.unk_id = self.special_tokens.get("<|unk|>", 4095)

        self.id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for entry in payload.get("tokens", []):
            tid = int(entry["id"])
            hex_val = entry.get("hex")
            if isinstance(hex_val, str) and hex_val:
                self.id_to_bytes[tid] = bytes.fromhex(hex_val)
            else:
                self.id_to_bytes[tid] = str(entry.get("text", "")).encode("utf-8")

        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        rank = 0
        for raw_line in self.merges_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            left, right, new_id = int(parts[0]), int(parts[1]), int(parts[2])
            self.merge_ranks[(left, right)] = (rank, new_id)
            if new_id not in self.id_to_bytes:
                self.id_to_bytes[new_id] = (
                    self.id_to_bytes[left] + self.id_to_bytes[right]
                )
            rank += 1

        self.num_regular_tokens = (
            min(self.special_ids) if self.special_ids else self.vocab_size
        )
        self.token_bytes: list[bytes] = [
            self.id_to_bytes.get(tid, b"") for tid in range(self.num_regular_tokens)
        ]
        self._chunk_cache: dict[str, tuple[int, ...]] = {}
        self._cache_limit = 65536

    def build_lstrip_token_map(self) -> list[int]:
        bytes_to_id: dict[bytes, int] = {}
        for tid, b in enumerate(self.token_bytes):
            if b and b not in bytes_to_id:
                bytes_to_id[b] = tid
        mapping = list(range(self.vocab_size))
        for tid, b in enumerate(self.token_bytes):
            if len(b) > 1 and b[0] == 0x20:
                exact = bytes_to_id.get(b[1:])
                if exact is not None:
                    mapping[tid] = exact
        return mapping

    def build_match_bucket_map(self) -> list[int]:
        buckets: dict[bytes, int] = {}
        mapping = [-1] * self.vocab_size
        for tid, b in enumerate(self.token_bytes):
            if tid in self.special_ids or not b:
                continue
            stripped = b[1:] if b[0] == 0x20 else b
            if len(stripped) < 2:
                continue
            has_alnum = any(
                (0x30 <= c <= 0x39)
                or (0x41 <= c <= 0x5A)
                or (0x61 <= c <= 0x7A)
                or c >= 0x80
                for c in stripped
            )
            if not has_alnum:
                continue
            key = bytes(c + 32 if 0x41 <= c <= 0x5A else c for c in stripped)
            bid = buckets.get(key)
            if bid is None:
                bid = len(buckets)
                buckets[key] = bid
            mapping[tid] = bid
        return mapping

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = tuple(chunk.encode("utf-8"))
        ranks = self.merge_ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_new_id = None
            for idx in range(len(ids) - 1):
                cand = (ids[idx], ids[idx + 1])
                info = ranks.get(cand)
                if info is not None:
                    r, nid = info
                    if best_rank is None or r < best_rank:
                        best_rank = r
                        best_pair = cand
                        best_new_id = nid
            if best_pair is None or best_new_id is None:
                break
            ids = _merge_sequence(ids, best_pair, best_new_id)
        if len(self._chunk_cache) < self._cache_limit:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        for chunk in self._regex.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, token_ids: Iterable[int], *, skip_special: bool = True) -> str:
        pieces: list[bytes] = []
        for raw in token_ids:
            tid = int(raw)
            if skip_special and tid in self.special_ids:
                continue
            b = self.id_to_bytes.get(tid)
            if b is not None:
                pieces.append(b)
        return b"".join(pieces).decode("utf-8", errors="replace")

    def format_prompt_parts(
        self,
        command: str,
        file_slots: Sequence[tuple[str, str]],
        folder_slots: Sequence[tuple[str, str]],
        ambiguous_slots: Sequence[str],
        today_iso: str,
    ) -> tuple[str, str]:
        _ = today_iso
        clean_cmd = sanitize_prompt_field(command, 128)
        cmd_words = "|".join(clean_cmd.split())
        if cmd_words:
            cmd_text = f"user: {clean_cmd}\nw:{cmd_words}"
        else:
            cmd_text = f"user: {clean_cmd}"

        clean_ambig = [s for s in ambiguous_slots if s]
        ambig_set = set(clean_ambig)
        ambig_line = f"ambig:{','.join(clean_ambig)}" if clean_ambig else "ambig:-"

        d_parts = [
            f"{sanitize_slot_display(fld, 24, False)}={sid}"
            for sid, fld in list(folder_slots)[:8]
        ]
        f_parts = []
        for sid, rel in list(file_slots)[:10]:
            if sid in ambig_set:
                disp = sanitize_slot_display(rel, 36, True)
            else:
                base = str(rel).rsplit("/", 1)[-1]
                disp = sanitize_slot_display(base, 32, False)
            f_parts.append(f"{disp}={sid}")
        d_line = " ".join(d_parts) if d_parts else "-"
        f_line = " ".join(f_parts) if f_parts else "-"
        ctx_text = f"{ambig_line}\nd:{d_line}\nf:{f_line}"
        return cmd_text, ctx_text

    def encode_prompt(
        self,
        command: str,
        file_slots: Sequence[tuple[str, str]],
        folder_slots: Sequence[tuple[str, str]],
        ambiguous_slots: Sequence[str],
        today_iso: str,
        *,
        max_prompt_tokens: int = 212,
    ) -> tuple[list[int], int]:
        cmd_text, ctx_text = self.format_prompt_parts(
            command, file_slots, folder_slots, ambiguous_slots, today_iso
        )
        cmd_budget = min(96, max(32, max_prompt_tokens - 44))
        cmd_ids = self.encode(cmd_text)[:cmd_budget]
        ctx_budget = max(32, max_prompt_tokens - len(cmd_ids) - 3)
        ctx_ids = self.encode(ctx_text)[:ctx_budget]
        prompt_ids = [self.bos_id] + cmd_ids + [self.sep_id] + ctx_ids + [self.json_id]
        copy_prefix_len = 1 + len(cmd_ids)
        return prompt_ids, copy_prefix_len

    def encode_training_example(
        self,
        command: str,
        file_slots: Sequence[tuple[str, str]],
        folder_slots: Sequence[tuple[str, str]],
        ambiguous_slots: Sequence[str],
        today_iso: str,
        target_json: str,
        *,
        max_seq_len: int = 256,
    ) -> tuple[list[int], int, int]:
        target_ids = self.encode(target_json.rstrip("\r\n") + "\n") + [self.eos_id]
        prompt_budget = max(80, max_seq_len - 44)
        prompt_ids, copy_prefix_len = self.encode_prompt(
            command,
            file_slots,
            folder_slots,
            ambiguous_slots,
            today_iso,
            max_prompt_tokens=prompt_budget,
        )
        full_ids = (prompt_ids + target_ids)[:max_seq_len]
        return full_ids, len(prompt_ids), copy_prefix_len


@dataclass
class DecoderConfigV2:
    vocab_size: int = 4096
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    ffn_hidden: int = 512
    copy_dim: int = 128
    max_seq_len: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    dropout: float = 0.05
    confidence_threshold: float = 0.45

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_json(cls, path: Path | str) -> "DecoderConfigV2":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(raw.get("vocab_size", 4096)),
            d_model=int(raw.get("d_model", 192)),
            n_layers=int(raw.get("n_layers", 4)),
            n_heads=int(raw.get("n_heads", 6)),
            ffn_hidden=int(raw.get("ffn_hidden", 512)),
            copy_dim=int(raw.get("copy_dim", 128)),
            max_seq_len=int(raw.get("max_seq_len", 256)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            tie_embeddings=bool(raw.get("tie_embeddings", True)),
            dropout=float(raw.get("dropout", 0.05)),
            confidence_threshold=float(raw.get("confidence_threshold", 0.45)),
        )

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["head_dim"] = self.head_dim
        data["zero_pretrained_weights"] = True
        data["schema_version"] = "2.1.0"
        return data


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(
            x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normed.type_as(x) * self.weight


def precompute_rope_tables(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin.unsqueeze(0).unsqueeze(0).type_as(x)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.cat((out1, out2), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: DecoderConfigV2, layer_idx: int = 0) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.layer_idx = layer_idx
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        init_bias = torch.zeros(cfg.n_heads, dtype=torch.float32)
        if layer_idx == 0 and cfg.n_heads >= 2:
            init_bias[0] = 2.0
            init_bias[1] = 2.0
        self.match_bias = nn.Parameter(init_bias)
        init_nb = torch.zeros(cfg.n_heads, dtype=torch.float32)
        if layer_idx == 1 and cfg.n_heads >= 2:
            init_nb[0] = 2.0
            init_nb[1] = 2.0
        self.next_match_bias = nn.Parameter(init_nb)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: LayerKV | None = None,
        use_cache: bool = False,
        cross_match: torch.Tensor | None = None,
        next_match: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, LayerKV | None]:
        bsz, seq_len, d_model = x.shape
        q = (
            self.q_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_kv = (k, v) if use_cache else None
        drop_p = self.dropout if self.training else 0.0
        total_k = k.shape[2]
        past_len = total_k - seq_len

        if cross_match is not None or next_match is not None:
            attn_bias = torch.zeros(
                (bsz, self.n_heads, seq_len, total_k), dtype=q.dtype, device=q.device
            )
            if cross_match is not None:
                bias = self.match_bias.view(1, self.n_heads, 1, 1).type_as(q)
                attn_bias = attn_bias + bias * cross_match.unsqueeze(1).type_as(q)
            if next_match is not None:
                nb = self.next_match_bias.view(1, self.n_heads, 1, 1).type_as(q)
                attn_bias = attn_bias + nb * next_match.unsqueeze(1).type_as(q)
            if seq_len > 1:
                causal = torch.ones((seq_len, total_k), dtype=torch.bool, device=x.device)
                causal = torch.tril(causal, diagonal=past_len)
                attn_bias = attn_bias.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=drop_p, is_causal=False
            )
        elif past_kv is None and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop_p, is_causal=True
            )
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop_p, is_causal=False
            )
        else:
            mask = torch.ones((seq_len, total_k), dtype=torch.bool, device=x.device)
            mask = torch.tril(mask, diagonal=past_len)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False
            )

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(merged), present_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: DecoderConfigV2) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: DecoderConfigV2, layer_idx: int = 0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: LayerKV | None = None,
        use_cache: bool = False,
        cross_match: torch.Tensor | None = None,
        next_match: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, LayerKV | None]:
        attn_out, present_kv = self.attn(
            self.norm1(x),
            cos,
            sin,
            past_kv=past_kv,
            use_cache=use_cache,
            cross_match=cross_match,
            next_match=next_match,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present_kv


class SlotPointerDecoderV2(nn.Module):
    def __init__(
        self,
        cfg: DecoderConfigV2,
        lstrip_token_map: list[int] | None = None,
        match_bucket_map: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.seg_emb = nn.Embedding(2, cfg.d_model)
        self.slot_type_emb = nn.Embedding(2, cfg.d_model)
        self.slot_feat_proj = nn.Linear(2, cfg.d_model, bias=False)
        self.match_emb = nn.Parameter(torch.zeros(cfg.d_model))
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(
            [DecoderBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.copy_q = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.copy_q_lstrip = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.copy_k = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.slot_q = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.slot_k = nn.Linear(cfg.d_model, cfg.copy_dim, bias=False)
        self.copy_gate = nn.Linear(cfg.d_model, 4, bias=True)
        self.copy_shift_bias = nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
        self.copy_shift_bias_lstrip = nn.Parameter(torch.tensor([2.0], dtype=torch.float32))
        self.lm_head = (
            None
            if cfg.tie_embeddings
            else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        )
        cos, sin = precompute_rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if lstrip_token_map is None:
            lmap = torch.arange(cfg.vocab_size, dtype=torch.long)
        else:
            lmap = torch.tensor(lstrip_token_map, dtype=torch.long)
        self.register_buffer("lstrip_map", lmap, persistent=False)
        if match_bucket_map is None:
            mmap = torch.arange(cfg.vocab_size, dtype=torch.long)
        else:
            mmap = torch.tensor(match_bucket_map, dtype=torch.long)
        self.register_buffer("match_map", mmap, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        nn.init.normal_(self.seg_emb.weight, mean=0.0, std=std)
        nn.init.normal_(self.slot_type_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.match_emb, mean=0.0, std=std)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = resid_std if name.endswith(("o_proj", "w_down")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.copy_gate.bias.copy_(torch.tensor([1.0, -0.5, -0.5, 0.5]))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_full_cross_match(
        self,
        input_ids: torch.Tensor,
        copy_prefix_lens: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        m_ids = self.match_map[input_ids]
        pos = torch.arange(seq_len, device=input_ids.device)
        cpl = copy_prefix_lens.unsqueeze(1)
        q_after = pos.unsqueeze(0) >= cpl
        k_prefix = pos.unsqueeze(0) < cpl
        valid = m_ids >= 0
        eq = (
            (m_ids.unsqueeze(2) == m_ids.unsqueeze(1))
            & valid.unsqueeze(2)
            & q_after.unsqueeze(2)
            & k_prefix.unsqueeze(1)
        )
        return eq.to(dtype=torch.float32)

    def _build_full_next_match(
        self,
        input_ids: torch.Tensor,
        copy_prefix_lens: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        ls_ids = self.lstrip_map[input_ids]
        prev_ls = torch.full((bsz, seq_len), -1, dtype=torch.long, device=input_ids.device)
        if seq_len > 1:
            prev_ls[:, 1:] = ls_ids[:, :-1]
        pos = torch.arange(seq_len, device=input_ids.device)
        cpl = copy_prefix_lens.unsqueeze(1)
        q_after = pos.unsqueeze(0) >= cpl
        k_valid = (pos.unsqueeze(0) >= 1) & (pos.unsqueeze(0) < cpl)
        not_spec = input_ids < 4088
        eq = (
            (ls_ids.unsqueeze(2) == prev_ls.unsqueeze(1))
            & not_spec.unsqueeze(2)
            & q_after.unsqueeze(2)
            & k_valid.unsqueeze(1)
        )
        return eq.to(dtype=torch.float32)

    def _extract_slot_spans(
        self,
        ids: Sequence[int],
        cpl: int,
    ) -> list[tuple[int, int, int, int, int]]:
        spans: list[tuple[int, int, int, int, int]] = []
        n = len(ids)
        seg_start = cpl
        i = cpl
        while i < n:
            tok_i = int(ids[i])
            if tok_i == 4094:
                break
            if tok_i in (10, 58):
                seg_start = i + 1
                i += 1
                continue
            if (
                i + 2 < n
                and tok_i == 61
                and int(ids[i + 1]) in (70, 68)
                and 48 <= int(ids[i + 2]) <= 57
                and int(ids[i + 2]) != 4094
            ):
                s = seg_start
                e = max(s + 1, i)
                is_file = 1 if int(ids[i + 1]) == 70 else 0
                spans.append((s, e, i + 2, int(ids[i + 2]), is_file))
                seg_start = i + 3
                i += 3
                continue
            i += 1
        return spans

    def _build_slot_input_add(
        self,
        input_ids: torch.Tensor,
        all_spans: list[list[tuple[int, int, int, int, int]]],
        has_match_2d: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        add = torch.zeros(
            (bsz, seq_len, self.cfg.d_model),
            dtype=self.tok_emb.weight.dtype,
            device=input_ids.device,
        )
        m_ids = self.match_map[input_ids]
        for b, spans in enumerate(all_spans):
            if not spans:
                continue
            feats = []
            types = []
            dpos_list = []
            for s, e, dpos, _tid, is_file in spans:
                alnum_cnt = int((m_ids[b, s:e] >= 0).sum().item())
                match_cnt = float(has_match_2d[b, s:e].sum().item())
                frac = match_cnt / float(alnum_cnt) if alnum_cnt > 0 else 0.0
                cnt_norm = min(1.0, match_cnt / 6.0)
                feats.append((frac, cnt_norm))
                types.append(is_file)
                dpos_list.append(dpos)
            feat_t = torch.tensor(feats, dtype=add.dtype, device=input_ids.device)
            type_t = torch.tensor(types, dtype=torch.long, device=input_ids.device)
            proj = self.slot_feat_proj(feat_t) + self.slot_type_emb(type_t)
            for k, dpos in enumerate(dpos_list):
                add[b, dpos] = add[b, dpos] + proj[k]
        return add

    def _build_slot_keys(
        self,
        h: torch.Tensor,
        all_spans: list[list[tuple[int, int, int, int, int]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, _seq_len, d = h.shape
        max_s = max(1, max((len(x) for x in all_spans), default=0))
        h_slots = torch.zeros((bsz, max_s, d), dtype=h.dtype, device=h.device)
        st_ids = torch.zeros((bsz, max_s), dtype=torch.long, device=h.device)
        s_mask = torch.zeros((bsz, max_s), dtype=torch.bool, device=h.device)
        for b, spans in enumerate(all_spans):
            for k, (s, e, dpos, tid, is_file) in enumerate(spans):
                pooled = (
                    h[b, s:e, :].mean(dim=0)
                    + h[b, dpos, :]
                    + self.slot_type_emb.weight[is_file]
                )
                h_slots[b, k] = pooled
                st_ids[b, k] = tid
                s_mask[b, k] = True
        return self.slot_k(h_slots), st_ids, s_mask

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_layers: list[LayerKV] | None = None,
        use_cache: bool = False,
        cross_match: torch.Tensor | None = None,
        next_match: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
        slot_input_add: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[LayerKV] | None]:
        seq_len = input_ids.shape[1]
        start_pos = 0 if past_layers is None else past_layers[0][0].shape[2]
        end_pos = start_pos + seq_len
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {end_pos} exceeds max_seq_len={self.cfg.max_seq_len}"
            )
        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        h = self.tok_emb(input_ids)
        if seg_ids is not None:
            h = h + self.seg_emb(seg_ids)
        if cross_match is not None:
            has_match = cross_match.amax(dim=-1, keepdim=True).type_as(h)
            h = h + has_match * self.match_emb.view(1, 1, -1)
        if slot_input_add is not None:
            h = h + slot_input_add
        h = self.emb_drop(h)
        next_layers: list[LayerKV] = []
        for idx, layer in enumerate(self.layers):
            layer_past = None if past_layers is None else past_layers[idx]
            h, present = layer(
                h,
                cos,
                sin,
                past_kv=layer_past,
                use_cache=use_cache,
                cross_match=cross_match,
                next_match=next_match,
            )
            if use_cache and present is not None:
                next_layers.append(present)
        return self.final_norm(h), (next_layers if use_cache else None)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            return F.linear(h, self.tok_emb.weight)
        return self.lm_head(h)

    def _pointer_log_probs_prefix(
        self,
        h_query: torch.Tensor,
        k_prefix: torch.Tensor,
        ids_prefix: torch.Tensor,
        lstrip_prefix: torch.Tensor,
        prefix_mask: torch.Tensor | None = None,
        k_slots: torch.Tensor | None = None,
        slot_ids: torch.Tensor | None = None,
        slot_mask: torch.Tensor | None = None,
        next_match_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = h_query.shape
        k_len = k_prefix.shape[1]
        scale = self.cfg.copy_dim**-0.5
        k_t = k_prefix.transpose(-2, -1)
        scores_exact = torch.matmul(self.copy_q(h_query), k_t) * scale
        scores_lstrip = torch.matmul(self.copy_q_lstrip(h_query), k_t) * scale
        if next_match_prefix is not None:
            nm = next_match_prefix.type_as(scores_exact)
            scores_exact = scores_exact + self.copy_shift_bias.type_as(scores_exact) * nm
            scores_lstrip = scores_lstrip + self.copy_shift_bias_lstrip.type_as(scores_lstrip) * nm
        if prefix_mask is not None:
            m = (~prefix_mask).unsqueeze(1)
            scores_exact = scores_exact.masked_fill(m, float("-inf"))
            scores_lstrip = scores_lstrip.masked_fill(m, float("-inf"))

        alpha_exact = F.softmax(scores_exact.float(), dim=-1)
        alpha_lstrip = F.softmax(scores_lstrip.float(), dim=-1)

        p_vocab = F.softmax(self._project_logits(h_query).float(), dim=-1)
        p_copy_exact = torch.zeros_like(p_vocab)
        idx_exact = ids_prefix.unsqueeze(1).expand(bsz, q_len, k_len)
        p_copy_exact.scatter_add_(2, idx_exact, alpha_exact)

        p_copy_lstrip = torch.zeros_like(p_vocab)
        idx_lstrip = lstrip_prefix.unsqueeze(1).expand(bsz, q_len, k_len)
        p_copy_lstrip.scatter_add_(2, idx_lstrip, alpha_lstrip)

        p_slot = torch.zeros_like(p_vocab)
        if k_slots is not None and slot_ids is not None and k_slots.shape[1] > 0:
            scores_slot = torch.matmul(self.slot_q(h_query), k_slots.transpose(-2, -1)) * scale
            if slot_mask is not None:
                any_slot = slot_mask.any(dim=-1, keepdim=True)
                safe_mask = slot_mask.clone()
                safe_mask[:, 0] = safe_mask[:, 0] | (~any_slot[:, 0])
                scores_slot = scores_slot.masked_fill((~safe_mask).unsqueeze(1), float("-inf"))
                alpha_slot = F.softmax(scores_slot.float(), dim=-1)
                alpha_slot = alpha_slot * any_slot.unsqueeze(1).type_as(alpha_slot)
            else:
                alpha_slot = F.softmax(scores_slot.float(), dim=-1)
            idx_slot = slot_ids.unsqueeze(1).expand(bsz, q_len, k_slots.shape[1])
            p_slot.scatter_add_(2, idx_slot, alpha_slot)

        gates = F.softmax(self.copy_gate(h_query).float(), dim=-1)
        p_final = (
            gates[..., 0:1] * p_vocab
            + gates[..., 1:2] * p_copy_exact
            + gates[..., 2:3] * p_copy_lstrip
            + gates[..., 3:4] * p_slot
        )
        return torch.log(p_final.clamp_min(1e-9))

    def prefill(
        self,
        prompt_ids: torch.Tensor,
        copy_prefix_len: int,
    ) -> tuple[torch.Tensor, KVCache]:
        cpl = max(1, min(copy_prefix_len, prompt_ids.shape[1]))
        cpls = torch.full(
            (prompt_ids.shape[0],), cpl, dtype=torch.long, device=prompt_ids.device
        )
        cross_match = self._build_full_cross_match(prompt_ids, cpls)
        next_match = self._build_full_next_match(prompt_ids, cpls)
        pos = torch.arange(prompt_ids.shape[1], device=prompt_ids.device).unsqueeze(0)
        seg_ids = (pos >= cpls.unsqueeze(1)).to(dtype=torch.long)
        all_spans = [
            self._extract_slot_spans(prompt_ids[b].tolist(), cpl)
            for b in range(prompt_ids.shape[0])
        ]
        slot_in_add = self._build_slot_input_add(
            prompt_ids, all_spans, cross_match.amax(dim=-1)
        )
        h, layers_kv = self.forward_hidden(
            prompt_ids,
            past_layers=None,
            use_cache=True,
            cross_match=cross_match,
            next_match=next_match,
            seg_ids=seg_ids,
            slot_input_add=slot_in_add,
        )
        assert layers_kv is not None
        k_prefix = self.copy_k(h[:, :cpl, :])
        ids_prefix = prompt_ids[:, :cpl]
        lstrip_prefix = self.lstrip_map[ids_prefix]
        match_prefix = self.match_map[ids_prefix]
        if any(all_spans):
            k_slots, slot_ids, slot_mask = self._build_slot_keys(h, all_spans)
            k_slots_cached: torch.Tensor | None = k_slots
            slot_ids_cached: torch.Tensor | None = slot_ids
        else:
            k_slots_cached = None
            slot_ids_cached = None
            slot_mask = None
        h_last = h[:, -1:, :]
        log_probs = self._pointer_log_probs_prefix(
            h_last,
            k_prefix,
            ids_prefix,
            lstrip_prefix,
            prefix_mask=None,
            k_slots=k_slots_cached,
            slot_ids=slot_ids_cached,
            slot_mask=slot_mask,
            next_match_prefix=next_match[:, -1:, :cpl],
        )
        return log_probs[:, 0, :], (
            layers_kv,
            (k_prefix, ids_prefix, lstrip_prefix, match_prefix, k_slots_cached, slot_ids_cached),
        )

    def decode_step(
        self,
        next_token_id: torch.Tensor,
        cache: KVCache,
    ) -> tuple[torch.Tensor, KVCache]:
        past_layers, copy_cache = cache
        k_prefix, ids_prefix, lstrip_prefix, match_prefix, k_slots, slot_ids = copy_cache
        total_k = past_layers[0][0].shape[2] + next_token_id.shape[1]
        bsz = next_token_id.shape[0]
        cpl = match_prefix.shape[1]
        m_cur = self.match_map[next_token_id]
        cross_match = torch.zeros(
            (bsz, 1, total_k), dtype=torch.float32, device=next_token_id.device
        )
        eq = (m_cur.unsqueeze(2) == match_prefix.unsqueeze(1)) & (m_cur.unsqueeze(2) >= 0)
        cross_match[:, :, :cpl] = eq.to(dtype=torch.float32)

        next_match = torch.zeros(
            (bsz, 1, total_k), dtype=torch.float32, device=next_token_id.device
        )
        if cpl > 1:
            ls_cur = self.lstrip_map[next_token_id]
            not_spec = next_token_id < 4088
            nm_eq = (ls_cur.unsqueeze(2) == lstrip_prefix[:, :-1].unsqueeze(1)) & not_spec.unsqueeze(2)
            next_match[:, :, 1:cpl] = nm_eq.to(dtype=torch.float32)

        seg_ids = torch.ones_like(next_token_id, dtype=torch.long)
        h, next_layers = self.forward_hidden(
            next_token_id,
            past_layers=past_layers,
            use_cache=True,
            cross_match=cross_match,
            next_match=next_match,
            seg_ids=seg_ids,
            slot_input_add=None,
        )
        assert next_layers is not None
        log_probs = self._pointer_log_probs_prefix(
            h,
            k_prefix,
            ids_prefix,
            lstrip_prefix,
            prefix_mask=None,
            k_slots=k_slots,
            slot_ids=slot_ids,
            slot_mask=None,
            next_match_prefix=next_match[:, :, :cpl],
        )
        return log_probs[:, 0, :], (next_layers, copy_cache)

    def compute_masked_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        copy_prefix_lens: torch.Tensor,
        *,
        aux_targets: torch.Tensor | None = None,
        aux_weight: float = 0.0,
        focal_boost: float = 0.0,
    ) -> torch.Tensor:
        cross_match = self._build_full_cross_match(input_ids, copy_prefix_lens)
        next_match = self._build_full_next_match(input_ids, copy_prefix_lens)
        pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        seg_ids = (pos >= copy_prefix_lens.unsqueeze(1)).to(dtype=torch.long)
        all_spans = [
            self._extract_slot_spans(input_ids[b].tolist(), int(copy_prefix_lens[b].item()))
            for b in range(input_ids.shape[0])
        ]
        slot_in_add = self._build_slot_input_add(
            input_ids, all_spans, cross_match.amax(dim=-1)
        )
        h, _ = self.forward_hidden(
            input_ids,
            past_layers=None,
            use_cache=False,
            cross_match=cross_match,
            next_match=next_match,
            seg_ids=seg_ids,
            slot_input_add=slot_in_add,
        )
        valid_mask = targets != -100
        if not bool(valid_mask.any().item()):
            return h.sum() * 0.0
        min_pos = int(valid_mask.any(dim=0).nonzero()[0].item())
        max_cpl = int(copy_prefix_lens.max().item())
        max_cpl = max(1, min(max_cpl, input_ids.shape[1]))
        k_prefix = self.copy_k(h[:, :max_cpl, :])
        ids_prefix = input_ids[:, :max_cpl]
        lstrip_prefix = self.lstrip_map[ids_prefix]
        pos_idx = torch.arange(max_cpl, device=input_ids.device).unsqueeze(0)
        prefix_mask = pos_idx < copy_prefix_lens.unsqueeze(1).clamp(min=1, max=max_cpl)
        k_slots, slot_ids, slot_mask = self._build_slot_keys(h, all_spans)

        tail_log_probs = self._pointer_log_probs_prefix(
            h[:, min_pos:, :],
            k_prefix,
            ids_prefix,
            lstrip_prefix,
            prefix_mask=prefix_mask,
            k_slots=k_slots,
            slot_ids=slot_ids,
            slot_mask=slot_mask,
            next_match_prefix=next_match[:, min_pos:, :max_cpl],
        )
        tail_targets = targets[:, min_pos:]
        tail_valid = tail_targets != -100
        if focal_boost > 0.0:
            per_tok = F.nll_loss(
                tail_log_probs[tail_valid], tail_targets[tail_valid], reduction="none"
            )
            p_true = torch.exp(-per_tok).detach()
            weights = 1.0 + focal_boost * (1.0 - p_true)
            main_loss = (per_tok * weights).sum() / weights.sum()
        else:
            main_loss = F.nll_loss(tail_log_probs[tail_valid], tail_targets[tail_valid])
        if aux_targets is not None and aux_weight > 0.0:
            aux_mask = aux_targets != -100
            if bool(aux_mask.any().item()):
                aux_logits = self._project_logits(h[aux_mask])
                aux_loss = F.cross_entropy(aux_logits, aux_targets[aux_mask])
                return main_loss + aux_weight * aux_loss
        return main_loss


def export_int8_safetensors(
    model: SlotPointerDecoderV2,
    out_path: Path | str,
) -> float:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    int8_tensors: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        fp32 = tensor.to(torch.float32)
        if fp32.ndim == 2:
            scale = fp32.abs().amax(dim=1).clamp_min(1e-8) / 127.0
            qweight = (
                torch.round(fp32 / scale.unsqueeze(1))
                .clamp(-127, 127)
                .to(torch.int8)
            )
            int8_tensors[f"{name}.qweight"] = qweight.contiguous()
            int8_tensors[f"{name}.scale"] = scale.to(torch.float32).contiguous()
        else:
            int8_tensors[name] = fp32.contiguous()
    safetensors_save_file(
        int8_tensors, str(out_file), metadata={"precision": "int8", "schema": "v2.1"}
    )
    return round(out_file.stat().st_size / (1024 * 1024), 3)


def load_int8_safetensors(
    weights_path: Path | str,
    cfg: DecoderConfigV2,
    lstrip_token_map: list[int],
    match_bucket_map: list[int] | None = None,
) -> SlotPointerDecoderV2:
    raw = safetensors_load_file(str(weights_path))
    reconstructed: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for qk in [k for k in raw if k.endswith(".qweight")]:
        base = qk[: -len(".qweight")]
        sk = f"{base}.scale"
        reconstructed[base] = raw[qk].to(torch.float32) * raw[sk].unsqueeze(1)
        consumed.add(qk)
        consumed.add(sk)
    for k, v in raw.items():
        if k not in consumed:
            reconstructed[k] = v.to(torch.float32)
    model = SlotPointerDecoderV2(
        cfg, lstrip_token_map=lstrip_token_map, match_bucket_map=match_bucket_map
    )
    model.load_state_dict(reconstructed, strict=True)
    model.eval()
    return model
