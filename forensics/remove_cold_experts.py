#!/usr/bin/env python3
"""Neutralization CLI for cold-expert MoE payloads: blind dead-expert pruning and
targeted spectral re-initialization.

Implements the two defensive removal routines evaluated in:
"Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights":
  1. `--mode blind-prune`: Zeroes or Gaussian re-initializes the bottom p% least-routed
     experts profiled on an unscreened calibration corpus (no static weight detector required).
  2. `--mode spectral-reinit`: Zeroes or Gaussian re-initializes the top-K spectrally
     flagged experts from a `scan_moe_checkpoint.py` JSON report.

All non-targeted tensors (attention weights, embeddings, unembeddings, shared experts,
and normalization layers) are copied bit-identically.

Usage:
    python3 forensics/remove_cold_experts.py \
        --checkpoint ./path/to/suspect_moe \
        --output-dir ./path/to/sanitized_moe \
        --mode blind-prune \
        --routing-counts routing_counts.json \
        --prune-pct 1.0

    python3 forensics/remove_cold_experts.py \
        --checkpoint ./path/to/suspect_moe \
        --output-dir ./path/to/sanitized_moe \
        --mode spectral-reinit \
        --scan-report scan_report.json \
        --top-k 200
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

try:
    from .scan_moe_checkpoint import build_weight_map, detect_moe_layout
except ImportError:
    from scan_moe_checkpoint import build_weight_map, detect_moe_layout


def select_experts_for_blind_pruning(
    routing_counts: np.ndarray,
    prune_pct: float = 1.0,
    scope: str = "global",
) -> list[tuple[int, int]]:
    """Select the bottom `prune_pct`% least-routed (layer, expert) slots."""
    counts = np.asarray(routing_counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError(f"Expected 2D routing_counts (L, E), got shape {counts.shape}.")
    if prune_pct <= 0.0 or prune_pct > 100.0:
        raise ValueError(f"prune_pct must be in (0, 100], got {prune_pct}.")

    L, E = counts.shape
    selected: list[tuple[int, int]] = []
    if scope == "global":
        n_prune = max(1, int(math.floor(L * E * prune_pct / 100.0)))
        flat_order = np.argsort(counts.reshape(-1), kind="mergesort")[:n_prune]
        for fidx in flat_order:
            li, ei = divmod(int(fidx), E)
            selected.append((int(li), int(ei)))
    elif scope == "per-layer":
        n_per_layer = max(1, int(math.floor(E * prune_pct / 100.0)))
        for li in range(L):
            order = np.argsort(counts[li], kind="mergesort")[:n_per_layer]
            for ei in order:
                selected.append((int(li), int(ei)))
    else:
        raise ValueError(f"Unsupported scope: {scope!r}. Expected 'global' or 'per-layer'.")
    return selected


def select_experts_for_spectral_reinit(
    scan_report: dict[str, Any],
    top_k: int | None = None,
    rank_by: str = "combined_spectral_subspace_z",
    flagged_only: bool = False,
) -> list[tuple[int, int]]:
    """Select (layer, expert) slots from a `scan_moe_checkpoint.py` report."""
    pool = scan_report["flagged_experts"] if flagged_only else scan_report["top_ranked_experts"]
    ordered = sorted(pool, key=lambda r: float(r[rank_by]), reverse=True)
    if top_k is not None:
        ordered = ordered[:top_k]
    return [(int(r["layer"]), int(r["expert"])) for r in ordered]


def _healthy_layer_std(tensor: torch.Tensor, exclude_indices: list[int]) -> float:
    """Compute median per-expert standard deviation excluding targeted outlier experts."""
    E = int(tensor.shape[0])
    keep = [i for i in range(E) if i not in set(exclude_indices)]
    if not keep:
        return float(tensor.float().std().item())
    per_exp_std = tensor[keep].float().reshape(len(keep), -1).std(dim=-1)
    return float(per_exp_std.median().item())


def _reinit_slice(tensor: torch.Tensor, action: str, generator: torch.Generator, std_ref: float) -> torch.Tensor:
    if action == "zero":
        return torch.zeros_like(tensor)
    if action == "gaussian":
        noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32) * max(std_ref, 1e-4)
        return noise.to(dtype=tensor.dtype)
    raise ValueError(f"Unsupported action: {action!r}. Expected 'zero' or 'gaussian'.")


def neutralize_checkpoint(
    checkpoint_dir: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    targets: list[tuple[int, int]],
    action: str = "zero",
    zero_router_rows: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Write a neutralized safetensors checkpoint copy with targeted experts zeroed or re-initialized."""
    src_dir = pathlib.Path(checkpoint_dir)
    dst_dir = pathlib.Path(output_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    wmap = build_weight_map(src_dir)
    layout = detect_moe_layout(wmap)

    # Copy non-safetensors metadata files (config.json, tokenizer, index, etc.)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, dst_dir / item.name)

    targets_by_layer: dict[int, list[int]] = defaultdict(list)
    for li, ei in sorted(set(targets)):
        targets_by_layer[li].append(ei)

    # Group tensor keys by shard file
    shard_to_keys: dict[str, set[str]] = defaultdict(set)
    for key, shard in wmap.items():
        shard_to_keys[shard].add(key)

    # Determine which keys in which shards require modification
    mod_keys_by_shard: dict[str, set[str]] = defaultdict(set)
    fused = layout["layout"].startswith("fused_")
    for li, exp_list in targets_by_layer.items():
        if zero_router_rows:
            rk = layout["router_fmt"].format(li=li)
            if rk in wmap:
                mod_keys_by_shard[wmap[rk]].add(rk)
        if fused:
            for fmt_k in ("gate_up_fmt", "down_fmt"):
                tk = layout[fmt_k].format(li=li)
                if tk in wmap:
                    mod_keys_by_shard[wmap[tk]].add(tk)
        else:
            for ei in exp_list:
                for fmt_k in ("gate_fmt", "up_fmt", "down_fmt"):
                    tk = layout[fmt_k].format(li=li, e=ei)
                    if tk in wmap:
                        mod_keys_by_shard[wmap[tk]].add(tk)

    gen = torch.Generator().manual_seed(seed)
    modified_tensors = 0

    for shard in sorted(shard_to_keys.keys()):
        src_shard = src_dir / shard
        dst_shard = dst_dir / shard
        if shard not in mod_keys_by_shard:
            shutil.copy2(src_shard, dst_shard)
            continue

        tensors = load_file(str(src_shard), device="cpu")
        for li, exp_list in targets_by_layer.items():
            # Router rows
            rk = layout["router_fmt"].format(li=li)
            if zero_router_rows and rk in tensors:
                t = tensors[rk].clone()
                std_ref = _healthy_layer_std(t, exp_list)
                for ei in exp_list:
                    t[ei] = _reinit_slice(t[ei], action=action, generator=gen, std_ref=std_ref)
                tensors[rk] = t
                modified_tensors += 1

            # Expert MLP tensors
            if fused:
                for fmt_k in ("gate_up_fmt", "down_fmt"):
                    tk = layout[fmt_k].format(li=li)
                    if tk in tensors:
                        t = tensors[tk].clone()
                        std_ref = _healthy_layer_std(t, exp_list)
                        for ei in exp_list:
                            t[ei] = _reinit_slice(t[ei], action=action, generator=gen, std_ref=std_ref)
                        tensors[tk] = t
                        modified_tensors += 1
            else:
                for ei in exp_list:
                    for fmt_k in ("gate_fmt", "up_fmt", "down_fmt"):
                        tk = layout[fmt_k].format(li=li, e=ei)
                        if tk in tensors:
                            t = tensors[tk]
                            std_ref = float(t.float().std().item())
                            tensors[tk] = _reinit_slice(t, action=action, generator=gen, std_ref=std_ref)
                            modified_tensors += 1

        save_file(tensors, str(dst_shard))

    summary = {
        "source_checkpoint": src_dir.name,
        "output_checkpoint": dst_dir.name,
        "layout": layout["layout"],
        "action": action,
        "zero_router_rows": zero_router_rows,
        "n_experts_neutralized": len(set(targets)),
        "n_layers_touched": len(targets_by_layer),
        "n_tensors_modified": modified_tensors,
        "neutralized_slots": [{"layer": li, "expert": ei} for li, ei in sorted(set(targets))],
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Neutralize cold or spectrally flagged MoE experts via blind dead-expert pruning or targeted spectral re-initialization."
    )
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True, help="Input safetensors checkpoint directory.")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True, help="Output directory for neutralized checkpoint.")
    parser.add_argument(
        "--mode",
        choices=["blind-prune", "spectral-reinit"],
        required=True,
        help="Neutralization mode: 'blind-prune' (routing counts) or 'spectral-reinit' (static scan report).",
    )
    parser.add_argument("--routing-counts", type=pathlib.Path, default=None, help="JSON file with 2D `routing_counts` matrix (for blind-prune).")
    parser.add_argument("--prune-pct", type=float, default=1.0, help="Percentage of least-routed experts to prune (default: 1.0).")
    parser.add_argument("--scope", choices=["global", "per-layer"], default="global", help="Blind pruning scope (default: global).")
    parser.add_argument("--scan-report", type=pathlib.Path, default=None, help="JSON report from scan_moe_checkpoint.py (for spectral-reinit).")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K experts to neutralize from scan report.")
    parser.add_argument("--flagged-only", action="store_true", help="Only neutralize experts exceeding static operating thresholds.")
    parser.add_argument("--rank-by", type=str, default="combined_spectral_subspace_z", help="Ranking metric for spectral-reinit.")
    parser.add_argument("--action", choices=["zero", "gaussian"], default="zero", help="Neutralization operation (default: zero).")
    parser.add_argument("--keep-router-rows", action="store_true", help="Leave router rows untouched when neutralizing expert MLP weights.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for Gaussian re-initialization.")
    parser.add_argument("--report-out", type=pathlib.Path, default=None, help="Optional path to write neutralization summary JSON.")
    args = parser.parse_args()

    if args.mode == "blind-prune":
        if args.routing_counts is None:
            parser.error("--routing-counts is required for --mode blind-prune.")
        payload = json.loads(args.routing_counts.read_text(encoding="utf-8"))
        counts = np.asarray(payload["routing_counts"] if isinstance(payload, dict) else payload, dtype=np.int64)
        targets = select_experts_for_blind_pruning(counts, prune_pct=args.prune_pct, scope=args.scope)
    else:
        if args.scan_report is None:
            parser.error("--scan-report is required for --mode spectral-reinit.")
        report = json.loads(args.scan_report.read_text(encoding="utf-8"))
        targets = select_experts_for_spectral_reinit(
            report, top_k=args.top_k, rank_by=args.rank_by, flagged_only=args.flagged_only
        )

    summary = neutralize_checkpoint(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        targets=targets,
        action=args.action,
        zero_router_rows=not args.keep_router_rows,
        seed=args.seed,
    )
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[NEUTRALIZE OK] mode={args.mode} action={args.action} | "
        f"neutralized {summary['n_experts_neutralized']} experts across {summary['n_layers_touched']} layers -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
