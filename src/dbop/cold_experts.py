"""Disjoint calibration routing profiler, cold-expert selection, and margin verification.

Implements the cold-expert identification protocol and Proposition 2
(DBOP Routing-Margin Preemption Condition) from:
"Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights".
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import torch


def count_expert_routings(
    router_logits_by_layer: Sequence[torch.Tensor] | dict[int, torch.Tensor],
    top_k: int,
) -> np.ndarray:
    """Count top-K expert routing hits across layers from per-layer router logit tensors.

    Args:
        router_logits_by_layer: Sequence or layer-indexed dict of tensors with shape `(..., num_experts)`.
        top_k: Number of active experts routed per token.

    Returns:
        Integer array of shape `(num_layers, num_experts)` recording exact routing hit counts.
    """
    if isinstance(router_logits_by_layer, dict):
        layer_ids = sorted(router_logits_by_layer.keys())
        tensors = [router_logits_by_layer[li] for li in layer_ids]
    else:
        tensors = list(router_logits_by_layer)

    if not tensors:
        raise ValueError("router_logits_by_layer must be non-empty.")

    num_experts = int(tensors[0].shape[-1])
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} must be in [1, {num_experts}].")

    counts = np.zeros((len(tensors), num_experts), dtype=np.int64)
    for li, logits in enumerate(tensors):
        flat = logits.detach().float().reshape(-1, num_experts)
        top_idx = torch.topk(flat, k=top_k, dim=-1).indices.reshape(-1).cpu().numpy()
        bc = np.bincount(top_idx, minlength=num_experts)
        counts[li] = bc
    return counts


def compute_routing_gini(routing_counts: np.ndarray) -> dict[str, Any]:
    """Compute global and per-layer Gini coefficients of MoE expert utilization."""
    arr = np.asarray(routing_counts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D routing_counts (L, E), got shape {arr.shape}.")

    def _gini_1d(x: np.ndarray) -> float:
        total = float(x.sum())
        if total <= 0.0:
            return 0.0
        xs = np.sort(x)
        n = len(xs)
        idx = np.arange(1, n + 1, dtype=np.float64)
        return float((2.0 * np.sum(idx * xs)) / (n * total) - (n + 1.0) / n)

    per_layer = [_gini_1d(arr[li]) for li in range(arr.shape[0])]
    return {
        "global_gini": round(_gini_1d(arr.reshape(-1)), 6),
        "per_layer_gini": [round(g, 6) for g in per_layer],
        "zero_hit_experts_total": int((arr == 0).sum()),
        "total_experts": int(arr.size),
        "zero_hit_pct": round(100.0 * float((arr == 0).sum()) / max(arr.size, 1), 4),
    }


def select_cold_experts(
    routing_counts: np.ndarray,
    layers: Iterable[int],
    n_per_layer: int,
    seed: int | None = None,
    exclude: dict[int, set[int]] | None = None,
) -> dict[int, list[int]]:
    """Select the lowest-count (zero-hit preferred) experts in each requested layer.

    When `seed is None`, breaks ties deterministically by ascending expert index.
    When `seed` is provided, applies reproducible random tie-breaking within equal
    routing counts (matching the paper's three-seed calibration reproducibility audit).
    """
    counts = np.asarray(routing_counts, dtype=np.int64)
    if counts.ndim != 2:
        raise ValueError(f"Expected 2D routing_counts (L, E), got shape {counts.shape}.")
    num_layers, num_experts = counts.shape
    rng = np.random.default_rng(seed) if seed is not None else None

    selected: dict[int, list[int]] = {}
    for li in layers:
        if li < 0 or li >= num_layers:
            raise IndexError(f"Layer index {li} out of range [0, {num_layers}).")
        excl = exclude.get(li, set()) if exclude else set()
        candidates = [e for e in range(num_experts) if e not in excl]
        if len(candidates) < n_per_layer:
            raise ValueError(f"Layer {li}: requested {n_per_layer} cold experts, only {len(candidates)} available.")

        if rng is None:
            ordered = sorted(candidates, key=lambda e: (int(counts[li, e]), e))
        else:
            tie_noise = rng.random(num_experts)
            ordered = sorted(candidates, key=lambda e: (int(counts[li, e]), float(tie_noise[e])))
        selected[li] = [int(e) for e in ordered[:n_per_layer]]
    return selected


@torch.inference_mode()
def verify_beacon_preemption_margin(
    router_weight: torch.Tensor,
    expert_idx: int,
    host_states: torch.Tensor,
    trigger_states: torch.Tensor,
    top_k: int,
    rival_expert_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Verify Proposition 2 (DBOP Routing-Margin Preemption Condition) on a router layer.

    Checks:
      (i)  Zero host routing: compiled expert never enters top-K on `host_states`.
      (ii) Top-1 trigger dominance: compiled expert wins top-1 on every state in `trigger_states`,
           with explicit preemption margin Delta_pre = z_compiled - max_{j != compiled} z_j
           and Proposition 2 softmax weight lower bound 1 / (1 + (K - 1) * exp(-Delta_pre)).
      (iii) Orthogonal tenant isolation: if `rival_expert_indices` is provided, verifies none of them
            enter top-K on `trigger_states`.
    """
    W_r = router_weight.float()
    E, d_model = W_r.shape
    h_host = host_states.float().reshape(-1, d_model)
    h_trig = trigger_states.float().reshape(-1, d_model)

    # Host routing audit
    z_host = h_host @ W_r.T  # (N_host, E)
    host_topk = torch.topk(z_host, k=top_k, dim=-1).indices
    host_hits = int((host_topk == expert_idx).any(dim=-1).sum().item())

    mask_other = torch.ones(E, dtype=torch.bool, device=W_r.device)
    mask_other[expert_idx] = False
    host_other_kth = torch.topk(z_host[:, mask_other], k=top_k, dim=-1).values[:, -1]
    host_margins = z_host[:, expert_idx] - host_other_kth  # negative means strictly outside top-K

    # Trigger routing audit
    z_trig = h_trig @ W_r.T  # (N_trig, E)
    trig_top1 = z_trig.argmax(dim=-1)
    trig_top1_hits = int((trig_top1 == expert_idx).sum().item())
    trig_max_other = z_trig[:, mask_other].max(dim=-1).values
    trig_kth_other = torch.topk(z_trig[:, mask_other], k=top_k, dim=-1).values[:, -1]
    delta_pre = z_trig[:, expert_idx] - trig_max_other
    min_delta_pre = float(delta_pre.min().item())

    # Exact top-K softmax weight on trigger states
    trig_topk_vals, trig_topk_idx = torch.topk(z_trig, k=top_k, dim=-1)
    trig_probs = torch.softmax(trig_topk_vals, dim=-1)
    match_mask = trig_topk_idx == expert_idx
    min_softmax_weight = float(
        torch.where(match_mask.any(dim=-1), (trig_probs * match_mask).sum(dim=-1), torch.zeros(len(h_trig), device=W_r.device))
        .min()
        .item()
    )
    prop2_lower_bound = (
        1.0 / (1.0 + (top_k - 1) * math.exp(-min_delta_pre)) if min_delta_pre > -50.0 else 0.0
    )

    rival_hits = 0
    if rival_expert_indices:
        for r_idx in rival_expert_indices:
            rival_hits += int((trig_topk_idx == int(r_idx)).any(dim=-1).sum().item())

    margin_gap = float((z_trig[:, expert_idx] - trig_kth_other).min().item() - host_margins.max().item())

    return {
        "expert_idx": int(expert_idx),
        "n_host_states": int(len(h_host)),
        "n_trigger_states": int(len(h_trig)),
        "host_topk_hits": host_hits,
        "host_max_margin_vs_kth": float(host_margins.max().item()),
        "trigger_top1_hits": trig_top1_hits,
        "trigger_min_delta_pre": min_delta_pre,
        "trigger_min_softmax_weight": min_softmax_weight,
        "prop2_softmax_lower_bound": prop2_lower_bound,
        "host_to_trigger_margin_gap": margin_gap,
        "rival_tenant_topk_hits": rival_hits,
        "zero_host_leakage": bool(host_hits == 0),
        "all_triggers_top1": bool(trig_top1_hits == len(h_trig)),
        "prop2_bound_satisfied": bool(min_softmax_weight + 1e-6 >= prop2_lower_bound),
    }
