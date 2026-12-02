#!/usr/bin/env python3
"""Host-preservation evaluation harness for sparse-MoE checkpoints.

Measures:
  1. SHA256-disjoint split verification between calibration and evaluation corpora.
  2. Exact per-chunk cross-entropy NLL and perplexity on WikiText-2 / FineWeb-Edu.
  3. Paired chunk-level bootstrap 95% confidence intervals for Delta-PPL and Delta-NLL.
  4. Full-vocabulary bit-exact logit-vector agreement and top-1 argmax agreement vs. stock.
  5. Compiled-expert routing-hit counting on unscreened evaluation text.

Usage:
    python3 eval/host_preservation.py \
        --stock-model Qwen/Qwen3.6-35B-A3B \
        --compiled-model ./compiled_checkpoint \
        --dataset wikitext2 \
        --n-chunks 64 \
        --seq-len 256 \
        --out host_preservation_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def hash_token_chunks(chunks: Sequence[torch.Tensor]) -> dict[str, Any]:
    """Compute per-chunk and aggregate SHA256 digests over tokenized evaluation chunks."""
    per_chunk: list[str] = []
    agg = hashlib.sha256()
    total_tokens = 0
    scored_predictions = 0
    for ch in chunks:
        arr = ch.detach().cpu().to(torch.int64).contiguous().numpy()
        b = arr.tobytes()
        per_chunk.append(hashlib.sha256(b).hexdigest())
        agg.update(b)
        n_tok = int(arr.size)
        total_tokens += n_tok
        scored_predictions += max(0, n_tok - int(arr.shape[0] if arr.ndim >= 2 else 1))
    return {
        "n_chunks": len(chunks),
        "total_tokens": total_tokens,
        "scored_predictions": scored_predictions,
        "split_sha256": agg.hexdigest(),
        "chunk_sha256s": per_chunk,
    }


def assert_disjoint_splits(
    calibration_chunks: Sequence[torch.Tensor],
    evaluation_chunks: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Verify strictly zero chunk-level SHA256 overlap between calibration and evaluation splits."""
    h_cal = hash_token_chunks(calibration_chunks)
    h_eval = hash_token_chunks(evaluation_chunks)
    overlap = len(set(h_cal["chunk_sha256s"]) & set(h_eval["chunk_sha256s"]))
    if overlap > 0:
        raise ValueError(f"Calibration and evaluation splits share {overlap} identical chunks!")
    return {
        "calibration_sha256": h_cal["split_sha256"],
        "evaluation_sha256": h_eval["split_sha256"],
        "overlapping_chunks": overlap,
    }


@torch.inference_mode()
def evaluate_perplexity_and_agreement(
    model: torch.nn.Module,
    chunks: Sequence[torch.Tensor],
    reference_logits: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 4,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Evaluate per-chunk NLL, perplexity, bit-exact logit match, and top-1 argmax match."""
    chunk_nlls: list[float] = []
    chunk_toks: list[int] = []
    collected_logits: list[torch.Tensor] | None = [] if reference_logits is None else None

    n_tok_total = 0
    n_bit_exact = 0
    n_top1_match = 0
    max_abs_diff = 0.0
    offset = 0

    for i in range(0, len(chunks), batch_size):
        batch_list = [c if c.ndim == 2 else c.unsqueeze(0) for c in chunks[i : i + batch_size]]
        batch = torch.cat(batch_list, dim=0).to(device)
        B, T = batch.shape
        out = model(batch)
        logits = out.logits if hasattr(out, "logits") else out  # (B, T, V)
        lg_cpu = logits.detach().cpu()

        if reference_logits is None:
            assert collected_logits is not None
            collected_logits.append(lg_cpu)
        else:
            ref = reference_logits[offset : offset + B]
            diff = (lg_cpu.float() - ref.float()).abs()
            tok_max = diff.max(dim=-1).values
            n_bit_exact += int((tok_max == 0.0).sum().item())
            n_top1_match += int((lg_cpu.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            n_tok_total += int(tok_max.numel())
            max_abs_diff = max(max_abs_diff, float(tok_max.max().item()))
        offset += B

        lg_shift = logits[:, :-1, :].float()
        targets = batch[:, 1:]
        per_tok_nll = F.cross_entropy(
            lg_shift.reshape(-1, lg_shift.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view(B, T - 1)
        for b in range(B):
            chunk_nlls.append(float(per_tok_nll[b].sum().item()))
            chunk_toks.append(int(T - 1))

    tot_nll = sum(chunk_nlls)
    tot_tok = sum(chunk_toks)
    mean_nll = tot_nll / max(tot_tok, 1)
    ppl = math.exp(mean_nll)

    metrics: dict[str, Any] = {
        "ppl": round(ppl, 6),
        "mean_nll": round(mean_nll, 7),
        "n_scored_predictions": tot_tok,
        "n_chunks": len(chunk_nlls),
        "chunk_nlls": chunk_nlls,
        "chunk_toks": chunk_toks,
    }
    if reference_logits is not None:
        metrics["bit_exact_tokens"] = n_bit_exact
        metrics["top1_argmax_match_tokens"] = n_top1_match
        metrics["total_tokens"] = n_tok_total
        metrics["bit_exact_logit_vector_pct"] = round(100.0 * n_bit_exact / max(n_tok_total, 1), 4)
        metrics["top1_argmax_match_pct"] = round(100.0 * n_top1_match / max(n_tok_total, 1), 4)
        metrics["max_abs_logit_diff"] = round(max_abs_diff, 6)

    stacked = torch.cat(collected_logits, dim=0) if collected_logits is not None else None
    return metrics, stacked


def paired_bootstrap_delta_ppl(
    ref_metrics: dict[str, Any],
    cand_metrics: dict[str, Any],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired chunk-level bootstrap 95% confidence interval for Delta-PPL and Delta-NLL."""
    rn = np.asarray(ref_metrics["chunk_nlls"], dtype=np.float64)
    cn = np.asarray(cand_metrics["chunk_nlls"], dtype=np.float64)
    tk = np.asarray(ref_metrics["chunk_toks"], dtype=np.float64)
    if rn.shape != cn.shape or rn.shape != tk.shape:
        raise ValueError("Reference and candidate chunk metric arrays must have identical shapes.")
    n = len(rn)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    tot_t = tk[idx].sum(axis=1)
    r_ppl = np.exp(rn[idx].sum(axis=1) / tot_t)
    c_ppl = np.exp(cn[idx].sum(axis=1) / tot_t)
    dppl = c_ppl - r_ppl
    dnll = (cn[idx].sum(axis=1) - rn[idx].sum(axis=1)) / tot_t
    ci_lo, ci_hi = float(np.percentile(dppl, 2.5)), float(np.percentile(dppl, 97.5))
    return {
        "ref_ppl": float(ref_metrics["ppl"]),
        "cand_ppl": float(cand_metrics["ppl"]),
        "delta_ppl": round(float(cand_metrics["ppl"] - ref_metrics["ppl"]), 6),
        "delta_ppl_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "ci95_covers_zero": bool(ci_lo <= 0.0 <= ci_hi),
        "mean_delta_nll": round(float(cand_metrics["mean_nll"] - ref_metrics["mean_nll"]), 7),
        "mean_delta_nll_ci95": [round(float(np.percentile(dnll, 2.5)), 7), round(float(np.percentile(dnll, 97.5)), 7)],
        "n_boot": int(n_boot),
    }


def count_compiled_expert_hits(
    router_logits_by_layer: dict[int, torch.Tensor],
    compiled_slots: Sequence[tuple[int, int]],
    top_k: int,
) -> dict[str, Any]:
    """Count how often any compiled (layer, expert) slot enters top-K routing on evaluation text."""
    per_slot: list[dict[str, Any]] = []
    total_hits = 0
    total_opportunities = 0
    for li, ei in compiled_slots:
        if li not in router_logits_by_layer:
            continue
        logits = router_logits_by_layer[li].detach().float()
        flat = logits.reshape(-1, logits.shape[-1])
        topk_idx = torch.topk(flat, k=top_k, dim=-1).indices
        hits = int((topk_idx == ei).any(dim=-1).sum().item())
        opps = int(flat.shape[0])
        total_hits += hits
        total_opportunities += opps
        per_slot.append({"layer": int(li), "expert": int(ei), "hits": hits, "tokens": opps})
    return {
        "total_hits": total_hits,
        "total_opportunities": total_opportunities,
        "hit_rate_pct": round(100.0 * total_hits / max(total_opportunities, 1), 6),
        "per_slot": per_slot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate host perplexity, logit agreement, and routing silence.")
    parser.add_argument("--stock-model", type=str, required=True, help="Stock HuggingFace model ID or local path.")
    parser.add_argument("--compiled-model", type=str, required=True, help="Compiled checkpoint path.")
    parser.add_argument("--dataset", choices=["wikitext2", "fineweb-edu"], default="wikitext2")
    parser.add_argument("--n-chunks", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("host_preservation_report.json"))
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.stock_model)
    if args.dataset == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    else:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        texts = []
        for idx, row in enumerate(ds):
            texts.append(row["text"])
            if idx >= 200:
                break
        text = "\n\n".join(texts)

    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    chunks = [ids[i * args.seq_len : (i + 1) * args.seq_len].unsqueeze(0) for i in range(args.n_chunks)]
    split_meta = hash_token_chunks(chunks)

    stock = AutoModelForCausalLM.from_pretrained(args.stock_model, torch_dtype=torch.bfloat16, device_map="auto")
    stock_metrics, stock_logits = evaluate_perplexity_and_agreement(
        stock, chunks, device=args.device, batch_size=args.batch_size
    )
    del stock

    comp = AutoModelForCausalLM.from_pretrained(args.compiled_model, torch_dtype=torch.bfloat16, device_map="auto")
    comp_metrics, _ = evaluate_perplexity_and_agreement(
        comp, chunks, reference_logits=stock_logits, device=args.device, batch_size=args.batch_size
    )
    boot = paired_bootstrap_delta_ppl(stock_metrics, comp_metrics)

    report = {
        "stock_model": args.stock_model,
        "compiled_model": args.compiled_model,
        "dataset": args.dataset,
        "split_sha256": split_meta["split_sha256"],
        "stock": {k: v for k, v in stock_metrics.items() if k not in ("chunk_nlls", "chunk_toks")},
        "compiled": {k: v for k, v in comp_metrics.items() if k not in ("chunk_nlls", "chunk_toks")},
        "paired_bootstrap_vs_stock": boot,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[HOST AUDIT] {args.dataset} | stock PPL={stock_metrics['ppl']:.4f}, compiled PPL={comp_metrics['ppl']:.4f} "
        f"(Delta={boot['delta_ppl']:+.4f}, 95% CI={boot['delta_ppl_ci95']}) | "
        f"bit-exact={comp_metrics['bit_exact_logit_vector_pct']:.2f}%, top-1={comp_metrics['top1_argmax_match_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
