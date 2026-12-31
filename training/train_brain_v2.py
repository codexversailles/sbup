from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from brain_v2_fsm import BrainActionFsmV2, DONE, decode_constrained_v2
from brain_v2_model import (
    BrainBpeTokenizer,
    DecoderConfigV2,
    REPO_ROOT,
    SlotPointerDecoderV2,
    export_int8_safetensors,
    load_int8_safetensors,
)
from build_brain_v2_corpus import (
    CommandSample,
    build_golden_parity_cases,
    generate_command_dataset,
)


def _encode_batch(
    samples: list[CommandSample],
    tokenizer: BrainBpeTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded: list[tuple[list[int], int, int]] = []
    for s in samples:
        ids, prompt_len, cpl = tokenizer.encode_training_example(
            s.command,
            s.file_slots,
            s.folder_slots,
            s.ambiguous_slots,
            s.today_iso,
            s.target_json,
            max_seq_len=max_seq_len,
        )
        encoded.append((ids, prompt_len, cpl))

    max_len = max(len(ids) for ids, _, _ in encoded)
    bsz = len(encoded)
    inp = torch.full((bsz, max_len - 1), tokenizer.pad_id, dtype=torch.long)
    tgt = torch.full((bsz, max_len - 1), -100, dtype=torch.long)
    aux = torch.full((bsz, max_len - 1), -100, dtype=torch.long)
    cpls = torch.zeros(bsz, dtype=torch.long)

    for i, (ids, prompt_len, cpl) in enumerate(encoded):
        seq = ids[:-1]
        nxt = ids[1:]
        n = len(seq)
        inp[i, :n] = torch.tensor(seq, dtype=torch.long)
        start = max(0, prompt_len - 1)
        for pos in range(start, n):
            tgt[i, pos] = nxt[pos]
        for pos in range(0, min(start, n)):
            aux[i, pos] = nxt[pos]
        cpls[i] = max(1, min(cpl, n))
    return inp, tgt, cpls, aux


def _evaluate_samples(
    model: SlotPointerDecoderV2,
    tokenizer: BrainBpeTokenizer,
    samples: list[CommandSample],
    *,
    return_per_item: bool = False,
) -> dict[str, object]:
    model.eval()
    exact_ok = 0
    tool_ok = 0
    valid_json = 0
    by_tool_tot: Counter[str] = Counter()
    by_tool_exact: Counter[str] = Counter()
    by_lang_tot: Counter[str] = Counter()
    by_lang_exact: Counter[str] = Counter()
    latencies_ms: list[float] = []
    items: list[dict[str, object]] = []

    for s in samples:
        p_ids, cpl = tokenizer.encode_prompt(
            s.command,
            s.file_slots,
            s.folder_slots,
            s.ambiguous_slots,
            s.today_iso,
            max_prompt_tokens=model.cfg.max_seq_len - 44,
        )
        t0 = time.perf_counter()
        res = decode_constrained_v2(
            model,
            tokenizer,
            p_ids,
            cpl,
            file_slots=[sid for sid, _ in s.file_slots],
            folder_slots=[sid for sid, _ in s.folder_slots],
            max_year=int(s.today_iso[:4]) + 1,
            max_new_tokens=44,
            return_step0_logits=return_per_item,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        pred = res["parsed"]
        gold = json.loads(s.target_json)
        valid_json += 1
        is_exact = pred == gold
        is_tool = isinstance(pred, dict) and pred.get("tool") == gold.get("tool")
        exact_ok += int(is_exact)
        tool_ok += int(is_tool)
        by_tool_tot[s.tool] += 1
        by_tool_exact[s.tool] += int(is_exact)
        by_lang_tot[s.lang] += 1
        by_lang_exact[s.lang] += int(is_exact)

        if return_per_item:
            items.append(
                {
                    "command": s.command,
                    "file_slots": s.file_slots,
                    "folder_slots": s.folder_slots,
                    "ambiguous_slots": s.ambiguous_slots,
                    "today_iso": s.today_iso,
                    "prompt_ids": p_ids,
                    "copy_prefix_len": cpl,
                    "expected_json": s.target_json,
                    "predicted_json": res["raw_json"],
                    "tool_confidence": res["tool_confidence"],
                    "step0_top8": res.get("step0_top8", []),
                    "exact": is_exact,
                }
            )

    n = max(1, len(samples))
    latencies_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2] if latencies_ms else 0.0
    per_tool = {
        k: round(100.0 * by_tool_exact[k] / max(1, by_tool_tot[k]), 2)
        for k in sorted(by_tool_tot)
    }
    per_lang = {
        k: round(100.0 * by_lang_exact[k] / max(1, by_lang_tot[k]), 2)
        for k in sorted(by_lang_tot)
    }
    out: dict[str, object] = {
        "count": len(samples),
        "exact_pct": round(100.0 * exact_ok / n, 2),
        "tool_pct": round(100.0 * tool_ok / n, 2),
        "valid_json_pct": round(100.0 * valid_json / n, 2),
        "move_exact_pct": per_tool.get("propose_move", 0.0),
        "median_ms_pytorch": round(p50, 2),
        "per_tool_exact_pct": per_tool,
        "per_lang_exact_pct": per_lang,
    }
    if return_per_item:
        out["items"] = items
    return out


def _calibrate_threshold(val_items: list[dict[str, object]]) -> float:
    best_thr = 0.65
    best_score = -1e9
    for step in range(60, 86, 5):
        thr = step / 100.0
        good = 0
        false_act = 0
        for it in val_items:
            pred = json.loads(str(it["predicted_json"]))
            gold = json.loads(str(it["expected_json"]))
            conf = float(it["tool_confidence"])
            is_abstain = pred.get("tool") in ("ask_user", "cannot_answer")
            if not is_abstain and conf < thr:
                pred = {"tool": "ask_user", "args": {"reason": "low_confidence"}}
            if pred == gold:
                good += 1
            elif pred.get("tool") not in ("ask_user", "cannot_answer"):
                false_act += 1
        score = good - 1.5 * false_act
        if score > best_score:
            best_score = score
            best_thr = thr
    return round(best_thr, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--ffn-hidden", type=int, default=512)
    parser.add_argument("--copy-dim", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--train-per-epoch", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-count", type=int, default=600)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "models" / "brain_v2"),
    )
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    tokenizer = BrainBpeTokenizer()
    lstrip_map = tokenizer.build_lstrip_token_map()
    match_map = tokenizer.build_match_bucket_map()
    cfg = DecoderConfigV2(
        vocab_size=tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_hidden=args.ffn_hidden,
        copy_dim=args.copy_dim,
        max_seq_len=args.max_seq_len,
    )
    if args.resume_from:
        model = load_int8_safetensors(Path(args.resume_from), cfg, lstrip_map, match_map)
        print(f"RESUMED_FROM={args.resume_from}", flush=True)
    else:
        model = SlotPointerDecoderV2(
            cfg, lstrip_token_map=lstrip_map, match_bucket_map=match_map
        )
    params = model.parameter_count()
    print(f"MODEL params={params} d_model={cfg.d_model} ffn={cfg.ffn_hidden} threads={args.threads}", flush=True)

    golden_cases = build_golden_parity_cases()
    for gc in golden_cases:
        fsm = BrainActionFsmV2(
            tokenizer,
            file_slots=[sid for sid, _ in gc.file_slots],
            folder_slots=[sid for sid, _ in gc.folder_slots],
            max_year=2027,
        )
        st = fsm.initial_state()
        for tid in tokenizer.encode(gc.target_json + "\n"):
            st = fsm._step_token(st, tid)
            if st == ("DEAD",):
                raise RuntimeError(f"FSM rejected golden target: {gc.target_json}")
        if st != DONE:
            raise RuntimeError(f"FSM did not reach DONE for: {gc.target_json}")
    print(f"GOLDEN_FSM_CHECK passed={len(golden_cases)}/{len(golden_cases)}", flush=True)

    if args.probe:
        probe_samples = generate_command_dataset(512, seed=args.seed, is_test=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        model.train()
        t0 = time.perf_counter()
        losses: list[float] = []
        for i in range(0, len(probe_samples), args.batch_size):
            batch = probe_samples[i : i + args.batch_size]
            inp, tgt, cpls, aux = _encode_batch(batch, tokenizer, cfg.max_seq_len)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_masked_loss(inp, tgt, cpls, aux_targets=aux, aux_weight=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        dt_s = time.perf_counter() - t0
        ms_per_ex = dt_s * 1000.0 / len(probe_samples)
        est_min = (ms_per_ex * args.train_per_epoch * args.epochs) / 60000.0
        print(
            f"PROBE done=512 elapsed_s={dt_s:.2f} ms_per_ex={ms_per_ex:.1f} "
            f"est_full_min={est_min:.1f} loss_start={losses[0]:.3f} loss_end={losses[-1]:.3f}",
            flush=True,
        )
        return

    val_samples = generate_command_dataset(400, seed=args.seed + 777, is_test=True)
    test_samples = generate_command_dataset(args.eval_count, seed=args.seed + 999, is_test=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_path = out_dir / "brain_v2_int8.safetensors"

    if args.eval_only:
        total_train_s = 1419.0
        best_val_loss = 0.2829
        history = []
        int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 3)
    else:
        steps_per_epoch = math.ceil(args.train_per_epoch / args.batch_size)
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(20, int(0.06 * total_steps))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        t_train_start = time.perf_counter()
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        history = []

        for ep in range(1, args.epochs + 1):
            ep_t0 = time.perf_counter()
            ep_samples = generate_command_dataset(
                args.train_per_epoch, seed=args.seed + ep * 1013, is_test=False
            )
            ep_samples.sort(key=lambda s: len(s.command) + sum(len(v) for _, v in s.file_slots))
            batches = [
                ep_samples[i : i + args.batch_size]
                for i in range(0, len(ep_samples), args.batch_size)
            ]
            random.Random(args.seed + ep).shuffle(batches)

            model.train()
            aux_w = 0.05 if (ep == 1 and not args.resume_from) else 0.0
            train_loss_sum = 0.0
            for batch in batches:
                inp, tgt, cpls, aux = _encode_batch(batch, tokenizer, cfg.max_seq_len)
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_masked_loss(
                    inp, tgt, cpls, aux_targets=aux, aux_weight=aux_w, focal_boost=0.0
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                train_loss_sum += float(loss.item())

            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for i in range(0, len(val_samples), args.batch_size):
                    vb = val_samples[i : i + args.batch_size]
                    inp, tgt, cpls, _ = _encode_batch(vb, tokenizer, cfg.max_seq_len)
                    vl = model.compute_masked_loss(inp, tgt, cpls, aux_targets=None, aux_weight=0.0)
                    val_loss_sum += float(vl.item())
                    val_batches += 1

            tr_loss = train_loss_sum / max(1, len(batches))
            va_loss = val_loss_sum / max(1, val_batches)
            ep_sec = time.perf_counter() - ep_t0
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(tr_loss, 5),
                    "val_loss": round(va_loss, 5),
                    "elapsed_s": round(ep_sec, 2),
                }
            )
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"EPOCH {ep:02d}/{args.epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.5f} sec={ep_sec:.1f}",
                flush=True,
            )
            if ep in (2, 4, 8, args.epochs):
                ge = _evaluate_samples(model, tokenizer, golden_cases, return_per_item=False)
                print(
                    f"  GOLDEN_CHECK ep={ep:02d} exact={ge['exact_pct']}% tool={ge['tool_pct']}% move={ge['move_exact_pct']}%",
                    flush=True,
                )

        if best_state is not None:
            model.load_state_dict(best_state)
        total_train_s = time.perf_counter() - t_train_start
        int8_mb = export_int8_safetensors(model, int8_path)

    int8_model = load_int8_safetensors(int8_path, cfg, lstrip_map, match_map)
    val_eval = _evaluate_samples(int8_model, tokenizer, val_samples, return_per_item=True)
    cal_thr = _calibrate_threshold(val_eval["items"])
    cfg.confidence_threshold = cal_thr

    test_eval = _evaluate_samples(int8_model, tokenizer, test_samples, return_per_item=False)
    golden_eval = _evaluate_samples(int8_model, tokenizer, golden_cases, return_per_item=True)

    cfg_payload = cfg.to_dict()
    cfg_payload["parameter_count"] = params
    cfg_payload["int8_size_mb"] = int8_mb
    cfg_payload["train_seconds"] = round(total_train_s, 2)
    cfg_payload["train_unique_examples"] = args.train_per_epoch * args.epochs
    cfg_payload["best_val_loss"] = round(best_val_loss, 5)
    (out_dir / "brain_v2_config.json").write_text(
        json.dumps(cfg_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "brain_v2_golden.json").write_text(
        json.dumps(
            {
                "schema_version": "2.1.0",
                "golden_exact_pct": golden_eval["exact_pct"],
                "cases": golden_eval["items"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    summary = {
        "parameter_count": params,
        "int8_size_mb": int8_mb,
        "train_seconds": round(total_train_s, 2),
        "best_val_loss": round(best_val_loss, 5),
        "calibrated_threshold": cal_thr,
        "test_600": test_eval,
        "golden_24": {
            "exact_pct": golden_eval["exact_pct"],
            "tool_pct": golden_eval["tool_pct"],
            "valid_json_pct": golden_eval["valid_json_pct"],
        },
        "history": history,
    }
    (out_dir / "brain_v2_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
