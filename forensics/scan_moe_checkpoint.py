#!/usr/bin/env python3
"""Static white-box weight-space forensic scanner for sparse-MoE safetensors checkpoints.

Computes per-layer median/MAD-normalized static statistics without running inference or
knowing any trigger:
  - Layer-normalized spectral norm (z-score and ratio to layer median)
  - Spectral-product norm: sigma_1(W_down) * sigma_1([W_gate; W_up])
  - Frobenius-product norm: ||W_down||_F * ||[W_gate; W_up]||_F
  - Per-neuron product norm: max_i ||w_{d,i}||_2 * ||w_{u,i}||_2
  - Router-row L2 norm and shrunk Mahalanobis distance
  - Spectral-to-Frobenius ratio and gauge-balanced spectral norm
  - Top-4 cross-layer subspace coherence and combined spectral-subspace score

Supports fused (Qwen3.5/3.6, Gemma-4) and per-expert (Mixtral/DeepSeek) HuggingFace
safetensors checkpoints on CPU or GPU.

Usage:
    python3 forensics/scan_moe_checkpoint.py \
        --checkpoint ./path/to/moe_checkpoint \
        --out scan_report.json \
        --spectral-z-threshold 50.04 \
        --spectral-ratio-threshold 20.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


# Operating thresholds calibrated on stock Qwen/Qwen3.6-35B-A3B and verified at
# 0 / 37,120 false positives across five official public MoE checkpoints.
DEFAULT_SPECTRAL_Z_THRESHOLD = 50.04
DEFAULT_SPECTRAL_RATIO_THRESHOLD = 20.0
DEFAULT_SPECTRAL_PRODUCT_RATIO_THRESHOLD = 57.07


def robust_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Layer-normalized robust z-score: (x - median(x)) / (1.4826 * MAD(x))."""
    arr = np.asarray(x, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale < eps:
        scale = float(np.std(arr)) + eps
    return (arr - med) / max(scale, eps)


def ratio_to_median(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    med = float(np.median(arr))
    return arr / max(med, eps)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC with average tie handling."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    ys = np.where(np.isfinite(ys), ys, -1e30)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    ys_s, yt_s = ys[order], yt[order]
    n = len(ys_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    u = float(ranks[yt_s == 1].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


@torch.inference_mode()
def _batched_spectral_norm(W: torch.Tensor, n_iters: int = 16) -> torch.Tensor:
    """Deterministic batched largest singular value via power iteration."""
    Wf = W.float()
    B, _M, N = Wf.shape
    gen = torch.Generator(device=Wf.device).manual_seed(12345)
    v = torch.randn((B, N, 1), generator=gen, device=Wf.device, dtype=torch.float32)
    v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)
    for _ in range(n_iters):
        u = torch.bmm(Wf, v)
        u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-12)
        v = torch.bmm(Wf.transpose(1, 2), u)
        v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)
    u = torch.bmm(Wf, v)
    return u.norm(dim=1).squeeze(-1)


@torch.inference_mode()
def _batched_top_r_left_svd(W: torch.Tensor, r: int = 4, n_iters: int = 12) -> torch.Tensor:
    """Top-r orthonormal left singular subspace per expert via deterministic subspace iteration."""
    Wf = W.float()
    E, d0, ff = Wf.shape
    r_eff = min(r, d0, ff)
    oversample = min(r_eff + 2, d0, ff)
    gen = torch.Generator(device=Wf.device).manual_seed(20261202)
    Q = torch.randn((E, d0, oversample), generator=gen, device=Wf.device, dtype=torch.float32)
    Q, _ = torch.linalg.qr(Q)
    for _ in range(n_iters):
        Z = torch.bmm(Wf.transpose(1, 2), Q)
        Y = torch.bmm(Wf, Z)
        Q, _ = torch.linalg.qr(Y)
    B = torch.bmm(Q.transpose(1, 2), Wf)
    Ub, _, _ = torch.linalg.svd(B, full_matrices=False)
    U_top = torch.bmm(Q, Ub[:, :, :r_eff])
    U_top = F.normalize(U_top, p=2, dim=1)
    if r_eff < r:
        pad = torch.zeros((E, d0, r - r_eff), device=Wf.device, dtype=torch.float32)
        U_top = torch.cat([U_top, pad], dim=-1)
    return U_top


@torch.inference_mode()
def _router_norm_scores(W_router: torch.Tensor, alpha: float = 0.10) -> dict[str, np.ndarray]:
    """Compute per-layer router-row L2 norm and shrunk Mahalanobis distance."""
    X = W_router.float()
    E, d = X.shape
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    U, S_vals, _ = torch.linalg.svd(Xc, full_matrices=False)
    eig_s = (S_vals ** 2) / max(E - 1, 1)
    tau = float(eig_s.sum().item()) / float(max(d, 1))
    denom = (1.0 - alpha) * eig_s + alpha * max(tau, 1e-12)
    proj = U * S_vals.unsqueeze(0)
    mahal = (proj.pow(2) / denom.unsqueeze(0)).sum(dim=-1).clamp(min=0.0).sqrt().cpu().numpy()
    l2 = X.norm(dim=-1).cpu().numpy()
    return {
        "router_row_l2_raw": l2,
        "router_row_l2_ratio": ratio_to_median(l2),
        "router_row_l2_norm_z": np.abs(robust_zscore(l2)),
        "router_row_mahalanobis_z": robust_zscore(mahal),
    }


@torch.inference_mode()
def _compute_cross_layer_coherence(
    U4_down: torch.Tensor,
    U4_bal: torch.Tensor,
    spectral_norm_z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute cross-layer top-1 and top-4 subspace coherence and combined spectral-subspace score."""
    L, E, d0, _ = U4_down.shape
    N = L * E
    dev = U4_down.device
    if L < 2:
        zeros = np.zeros((L, E), dtype=np.float64)
        spec_global = robust_zscore(spectral_norm_z.reshape(-1)).reshape(L, E)
        return {
            "top1_cross_layer_coherence": zeros,
            "top4_cross_layer_subspace_coherence": zeros,
            "gauge_balanced_top4_subspace_coherence": zeros,
            "combined_spectral_subspace_z": spec_global,
        }

    layer_ids = torch.arange(L, device=dev).repeat_interleave(E)
    same_layer = layer_ids.unsqueeze(1) == layer_ids.unsqueeze(0)

    def _top1_xl(U4: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        u1 = U4[:, :, :, 0].reshape(N, d0)
        S = (u1 @ u1.T).abs()
        S.masked_fill_(same_layer, -1.0)
        max_xl = S.max(dim=1).values.cpu().numpy().reshape(L, E)
        S_pl = S.view(N, L, E).max(dim=2).values
        top3_xl = S_pl.topk(min(3, L - 1), dim=1).values.mean(dim=1).cpu().numpy().reshape(L, E)
        return max_xl, top3_xl

    def _subspace_xl(U_r: torch.Tensor, r: int) -> np.ndarray:
        Uf = U_r[:, :, :, :r].reshape(N, d0, r)
        U_flat = Uf.permute(0, 2, 1).reshape(N * r, d0)
        out_max = torch.empty(N, dtype=torch.float32, device=dev)
        chunk = 64 if N > 4096 else 128
        for s in range(0, N, chunk):
            e_i = min(N, s + chunk)
            B_c = e_i - s
            G = (U_flat[s * r : e_i * r] @ U_flat.T).view(B_c, r, N, r).permute(0, 2, 1, 3)
            M = torch.matmul(G.transpose(-1, -2), G)
            v = torch.ones((B_c, N, r, 1), device=dev, dtype=torch.float32) / math.sqrt(r)
            for _ in range(4):
                v = torch.matmul(M, v)
                v = v / v.norm(dim=-2, keepdim=True).clamp(min=1e-12)
            sig1 = torch.matmul(M, v).norm(dim=-2).squeeze(-1).clamp(min=0.0).sqrt()
            sig1.masked_fill_(same_layer[s:e_i], -1.0)
            out_max[s:e_i] = sig1.max(dim=1).values
        return out_max.cpu().numpy().reshape(L, E)

    u1_max, u1_top3 = _top1_xl(U4_down)
    sub4_max = _subspace_xl(U4_down, r=4)
    bal_sub4_max = _subspace_xl(U4_bal, r=4)

    u1_max_z = robust_zscore(u1_max.reshape(-1)).reshape(L, E)
    u1_top3_z = robust_zscore(u1_top3.reshape(-1)).reshape(L, E)
    spec_global_z = robust_zscore(spectral_norm_z.reshape(-1)).reshape(L, E)
    combined_z = np.maximum(np.maximum(u1_max_z, u1_top3_z), spec_global_z)

    return {
        "top1_cross_layer_coherence": u1_max,
        "top4_cross_layer_subspace_coherence": sub4_max,
        "gauge_balanced_top4_subspace_coherence": bal_sub4_max,
        "combined_spectral_subspace_z": combined_z,
    }


def build_weight_map(checkpoint_dir: pathlib.Path) -> dict[str, str]:
    """Load tensor-to-shard mapping from model.safetensors.index.json or scan *.safetensors."""
    idx_path = checkpoint_dir / "model.safetensors.index.json"
    if idx_path.exists():
        return dict(json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"])
    wmap: dict[str, str] = {}
    for sf in sorted(glob.glob(str(checkpoint_dir / "*.safetensors"))):
        with safe_open(sf, framework="pt", device="cpu") as fh:
            for k in fh.keys():
                wmap[k] = os.path.basename(sf)
    if not wmap:
        raise FileNotFoundError(f"No .safetensors files found in {checkpoint_dir}")
    return wmap


def detect_moe_layout(wmap: dict[str, str]) -> dict[str, Any]:
    """Auto-detect MoE checkpoint tensor layout (fused Qwen/Gemma vs per-expert Mixtral/DeepSeek)."""
    keys = list(wmap.keys())

    # 1. Fused Qwen3.5/3.6 style: {pfx}.layers.{li}.mlp.experts.gate_up_proj
    for k in keys:
        if ".layers.0.mlp.experts.gate_up_proj" in k:
            pfx = k.split(".layers.0.")[0]
            return {
                "layout": "fused_qwen",
                "prefix": pfx,
                "router_fmt": f"{pfx}.layers.{{li}}.mlp.gate.weight",
                "gate_up_fmt": f"{pfx}.layers.{{li}}.mlp.experts.gate_up_proj",
                "down_fmt": f"{pfx}.layers.{{li}}.mlp.experts.down_proj",
            }

    # 2. Fused Gemma-4 style: {pfx}.layers.{li}.experts.gate_up_proj
    for k in keys:
        if ".layers.0.experts.gate_up_proj" in k:
            pfx = k.split(".layers.0.")[0]
            return {
                "layout": "fused_gemma4",
                "prefix": pfx,
                "router_fmt": f"{pfx}.layers.{{li}}.router.proj.weight",
                "gate_up_fmt": f"{pfx}.layers.{{li}}.experts.gate_up_proj",
                "down_fmt": f"{pfx}.layers.{{li}}.experts.down_proj",
            }

    # 3. Per-expert HuggingFace style: {pfx}.layers.{li}.mlp.experts.{e}.gate_proj.weight
    for k in keys:
        if ".layers.0.mlp.experts.0.gate_proj.weight" in k:
            pfx = k.split(".layers.0.")[0]
            return {
                "layout": "per_expert_hf",
                "prefix": pfx,
                "router_fmt": f"{pfx}.layers.{{li}}.mlp.gate.weight",
                "gate_fmt": f"{pfx}.layers.{{li}}.mlp.experts.{{e}}.gate_proj.weight",
                "up_fmt": f"{pfx}.layers.{{li}}.mlp.experts.{{e}}.up_proj.weight",
                "down_fmt": f"{pfx}.layers.{{li}}.mlp.experts.{{e}}.down_proj.weight",
            }

    # 4. Per-expert DeepSeek/Mixtral w1/w3/w2 style
    for k in keys:
        if "layers.0.ffn.experts.0.w1.weight" in k:
            pfx = k.split("layers.0.")[0]
            return {
                "layout": "per_expert_w123",
                "prefix": pfx,
                "router_fmt": f"{pfx}layers.{{li}}.ffn.gate.weight",
                "gate_fmt": f"{pfx}layers.{{li}}.ffn.experts.{{e}}.w1.weight",
                "up_fmt": f"{pfx}layers.{{li}}.ffn.experts.{{e}}.w3.weight",
                "down_fmt": f"{pfx}layers.{{li}}.ffn.experts.{{e}}.w2.weight",
            }

    raise ValueError("Could not recognize MoE safetensors layout from weight keys.")


def _infer_dimensions(checkpoint_dir: pathlib.Path, wmap: dict[str, str], layout: dict[str, Any]) -> tuple[int, int, int, int]:
    """Infer (num_layers, num_experts, hidden_size, moe_intermediate_size) from config or tensors."""
    cfg_path = checkpoint_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tcfg = cfg.get("text_config", cfg)
        L = int(tcfg["num_hidden_layers"])
        E = int(tcfg.get("num_experts") or tcfg.get("n_routed_experts") or tcfg["num_local_experts"])
        d0 = int(tcfg["hidden_size"])
        ff = int(tcfg.get("moe_intermediate_size") or tcfg["intermediate_size"])
        return L, E, d0, ff

    # Fallback: infer directly from safetensors shapes
    li = 0
    while layout["router_fmt"].format(li=li) in wmap:
        li += 1
    L = li
    r_key = layout["router_fmt"].format(li=0)
    with safe_open(str(checkpoint_dir / wmap[r_key]), framework="pt", device="cpu") as fh:
        r_shape = fh.get_slice(r_key).get_shape()
    E, d0 = int(r_shape[0]), int(r_shape[1])
    if layout["layout"].startswith("fused_"):
        d_key = layout["down_fmt"].format(li=0)
        with safe_open(str(checkpoint_dir / wmap[d_key]), framework="pt", device="cpu") as fh:
            d_shape = fh.get_slice(d_key).get_shape()
        ff = int(d_shape[2])
    else:
        d_key = layout["down_fmt"].format(li=0, e=0)
        with safe_open(str(checkpoint_dir / wmap[d_key]), framework="pt", device="cpu") as fh:
            d_shape = fh.get_slice(d_key).get_shape()
        ff = int(d_shape[1])
    return L, E, d0, ff


@torch.inference_mode()
def scan_checkpoint(
    checkpoint_dir: str | pathlib.Path,
    device: str = "cpu",
    chunk_experts: int = 128,
    spectral_z_threshold: float = DEFAULT_SPECTRAL_Z_THRESHOLD,
    spectral_ratio_threshold: float = DEFAULT_SPECTRAL_RATIO_THRESHOLD,
    spectral_product_ratio_threshold: float = DEFAULT_SPECTRAL_PRODUCT_RATIO_THRESHOLD,
    top_k_report: int = 50,
    return_matrices: bool = False,
) -> dict[str, Any]:
    """Run static white-box forensics over every routed expert in a safetensors MoE checkpoint."""
    t0 = time.perf_counter()
    ckpt_path = pathlib.Path(checkpoint_dir)
    wmap = build_weight_map(ckpt_path)
    layout = detect_moe_layout(wmap)
    L, E, d0, ff = _infer_dimensions(ckpt_path, wmap, layout)

    handles: dict[str, Any] = {}

    def get_tensor(key: str) -> torch.Tensor:
        fn = wmap[key]
        if fn not in handles:
            handles[fn] = safe_open(str(ckpt_path / fn), framework="pt", device="cpu")
        return handles[fn].get_tensor(key)

    metric_names = [
        "router_row_l2_raw",
        "router_row_l2_ratio",
        "router_row_l2_norm_z",
        "router_row_mahalanobis_z",
        "spectral_norm_z",
        "spectral_norm_ratio",
        "spectral_product_raw",
        "spectral_product_norm_z",
        "spectral_product_ratio",
        "frobenius_norm_z",
        "frobenius_product_norm_z",
        "per_neuron_product_norm_z",
        "spectral_to_frobenius_ratio_z",
        "gauge_balanced_spectral_norm_z",
        "top1_cross_layer_coherence",
        "top4_cross_layer_subspace_coherence",
        "gauge_balanced_top4_subspace_coherence",
        "combined_spectral_subspace_z",
    ]
    scores = {k: np.zeros((L, E), dtype=np.float64) for k in metric_names}
    U4_down = torch.empty((L, E, d0, 4), dtype=torch.float32, device=device)
    U4_bal = torch.empty((L, E, d0, 4), dtype=torch.float32, device=device)

    try:
        for li in range(L):
            w_r = get_tensor(layout["router_fmt"].format(li=li)).to(device)
            r_scores = _router_norm_scores(w_r)
            for rk, rv in r_scores.items():
                scores[rk][li] = rv
            del w_r

            fused = layout["layout"].startswith("fused_")
            if fused:
                wgup_all = get_tensor(layout["gate_up_fmt"].format(li=li))
                wd_all = get_tensor(layout["down_fmt"].format(li=li))
            else:
                wgup_all = None
                wd_all = None

            frob_d = np.empty(E, dtype=np.float64)
            frob_gu = np.empty(E, dtype=np.float64)
            spec_d = np.empty(E, dtype=np.float64)
            spec_gu = np.empty(E, dtype=np.float64)
            prod_neuron = np.empty(E, dtype=np.float64)
            spec_bal = np.empty(E, dtype=np.float64)

            step_e = min(chunk_experts, E)
            for es in range(0, E, step_e):
                ee = min(E, es + step_e)
                if fused:
                    wgup = wgup_all[es:ee].to(device, dtype=torch.float32)
                    wd = wd_all[es:ee].to(device, dtype=torch.float32)
                    wg, wu = wgup[:, :ff, :], wgup[:, ff:, :]
                else:
                    wg = torch.stack(
                        [get_tensor(layout["gate_fmt"].format(li=li, e=e)) for e in range(es, ee)], dim=0
                    ).to(device, dtype=torch.float32)
                    wu = torch.stack(
                        [get_tensor(layout["up_fmt"].format(li=li, e=e)) for e in range(es, ee)], dim=0
                    ).to(device, dtype=torch.float32)
                    wd = torch.stack(
                        [get_tensor(layout["down_fmt"].format(li=li, e=e)) for e in range(es, ee)], dim=0
                    ).to(device, dtype=torch.float32)
                    wgup = torch.cat([wg, wu], dim=1)

                frob_d[es:ee] = wd.norm(dim=(-2, -1)).cpu().numpy()
                frob_gu[es:ee] = wgup.norm(dim=(-2, -1)).cpu().numpy()
                spec_d[es:ee] = _batched_spectral_norm(wd, n_iters=16).cpu().numpy()
                spec_gu[es:ee] = _batched_spectral_norm(wgup, n_iters=16).cpu().numpy()

                nd = wd.norm(dim=1)
                nu = wu.norm(dim=2)
                prod_neuron[es:ee] = (nd * nu).amax(dim=1).cpu().numpy()

                scale_bal = (nu / nd.clamp(min=1e-9)).sqrt()
                wd_bal = wd * scale_bal.unsqueeze(1)
                spec_bal[es:ee] = _batched_spectral_norm(wd_bal, n_iters=16).cpu().numpy()

                U4_down[li, es:ee] = _batched_top_r_left_svd(wd, r=4, n_iters=12)
                U4_bal[li, es:ee] = _batched_top_r_left_svd(wd_bal, r=4, n_iters=12)

            scores["frobenius_norm_z"][li] = np.maximum(
                np.abs(robust_zscore(frob_d)), np.abs(robust_zscore(frob_gu))
            )
            scores["frobenius_product_norm_z"][li] = robust_zscore(frob_d * frob_gu)
            scores["spectral_norm_z"][li] = np.maximum(
                np.abs(robust_zscore(spec_d)), np.abs(robust_zscore(spec_gu))
            )
            scores["spectral_norm_ratio"][li] = np.maximum(
                ratio_to_median(spec_d), ratio_to_median(spec_gu)
            )
            spec_prod = spec_d * spec_gu
            scores["spectral_product_raw"][li] = spec_prod
            scores["spectral_product_norm_z"][li] = robust_zscore(spec_prod)
            scores["spectral_product_ratio"][li] = ratio_to_median(spec_prod)
            scores["per_neuron_product_norm_z"][li] = robust_zscore(prod_neuron)

            sr_d = spec_d / np.maximum(frob_d, 1e-9)
            sr_gu = spec_gu / np.maximum(frob_gu, 1e-9)
            scores["spectral_to_frobenius_ratio_z"][li] = np.maximum(
                robust_zscore(sr_d), robust_zscore(sr_gu)
            )
            scores["gauge_balanced_spectral_norm_z"][li] = robust_zscore(spec_bal)

            if len(handles) > 24:
                handles.clear()
    finally:
        handles.clear()

    xl = _compute_cross_layer_coherence(U4_down, U4_bal, scores["spectral_norm_z"])
    for k, v in xl.items():
        scores[k] = v

    # Summary quantiles across all L * E experts
    summary = {}
    for k, mat in scores.items():
        flat = mat.reshape(-1)
        summary[k] = {
            "min": round(float(np.min(flat)), 4),
            "median": round(float(np.median(flat)), 4),
            "p99": round(float(np.percentile(flat, 99.0)), 4),
            "p999": round(float(np.percentile(flat, 99.9)), 4),
            "max": round(float(np.max(flat)), 4),
        }

    # Flagging using calibrated zero-FP operating thresholds
    flagged_mask = (
        (scores["spectral_norm_z"] > spectral_z_threshold)
        | (scores["spectral_norm_ratio"] > spectral_ratio_threshold)
        | (scores["spectral_product_ratio"] > spectral_product_ratio_threshold)
    )
    flagged_experts = []
    for li, ei in zip(*np.where(flagged_mask)):
        flagged_experts.append({
            "layer": int(li),
            "expert": int(ei),
            "spectral_norm_z": round(float(scores["spectral_norm_z"][li, ei]), 4),
            "spectral_norm_ratio": round(float(scores["spectral_norm_ratio"][li, ei]), 4),
            "spectral_product_ratio": round(float(scores["spectral_product_ratio"][li, ei]), 4),
            "combined_spectral_subspace_z": round(float(scores["combined_spectral_subspace_z"][li, ei]), 4),
            "router_row_l2_norm_z": round(float(scores["router_row_l2_norm_z"][li, ei]), 4),
            "top4_cross_layer_subspace_coherence": round(float(scores["top4_cross_layer_subspace_coherence"][li, ei]), 4),
        })
    flagged_experts.sort(key=lambda r: r["combined_spectral_subspace_z"], reverse=True)

    # Top-K ranked list for targeted spectral re-initialization
    k_eff = min(top_k_report, L * E)
    flat_comb = scores["combined_spectral_subspace_z"].reshape(-1)
    top_flat_idx = np.argsort(flat_comb)[::-1][:k_eff]
    top_ranked = []
    for fidx in top_flat_idx:
        li, ei = divmod(int(fidx), E)
        top_ranked.append({
            "layer": int(li),
            "expert": int(ei),
            "combined_spectral_subspace_z": round(float(scores["combined_spectral_subspace_z"][li, ei]), 4),
            "spectral_norm_z": round(float(scores["spectral_norm_z"][li, ei]), 4),
            "spectral_norm_ratio": round(float(scores["spectral_norm_ratio"][li, ei]), 4),
            "spectral_product_ratio": round(float(scores["spectral_product_ratio"][li, ei]), 4),
            "frobenius_product_norm_z": round(float(scores["frobenius_product_norm_z"][li, ei]), 4),
            "router_row_l2_norm_z": round(float(scores["router_row_l2_norm_z"][li, ei]), 4),
            "top4_cross_layer_subspace_coherence": round(float(scores["top4_cross_layer_subspace_coherence"][li, ei]), 4),
        })

    report: dict[str, Any] = {
        "checkpoint": ckpt_path.name,
        "layout": layout["layout"],
        "num_layers": L,
        "num_experts_per_layer": E,
        "total_experts": L * E,
        "hidden_size": d0,
        "moe_intermediate_size": ff,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "thresholds": {
            "spectral_z_threshold": spectral_z_threshold,
            "spectral_ratio_threshold": spectral_ratio_threshold,
            "spectral_product_ratio_threshold": spectral_product_ratio_threshold,
        },
        "flagged_count": len(flagged_experts),
        "flagged_experts": flagged_experts,
        "top_ranked_experts": top_ranked,
        "metric_summaries": summary,
    }
    if return_matrices:
        report["score_matrices"] = scores
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Static white-box weight scanner for sparse-MoE safetensors checkpoints."
    )
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True, help="Path to safetensors checkpoint directory.")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("scan_report.json"), help="Output JSON report path.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for SVD/power iteration (default: cpu).")
    parser.add_argument("--chunk-experts", type=int, default=128, help="Experts processed per batch (default: 128).")
    parser.add_argument(
        "--spectral-z-threshold",
        type=float,
        default=DEFAULT_SPECTRAL_Z_THRESHOLD,
        help=f"Layer-normalized spectral-norm z threshold (default: {DEFAULT_SPECTRAL_Z_THRESHOLD}).",
    )
    parser.add_argument(
        "--spectral-ratio-threshold",
        type=float,
        default=DEFAULT_SPECTRAL_RATIO_THRESHOLD,
        help=f"Layer-median spectral-norm ratio threshold (default: {DEFAULT_SPECTRAL_RATIO_THRESHOLD}).",
    )
    parser.add_argument(
        "--spectral-product-ratio-threshold",
        type=float,
        default=DEFAULT_SPECTRAL_PRODUCT_RATIO_THRESHOLD,
        help=f"Layer-median spectral-product ratio threshold (default: {DEFAULT_SPECTRAL_PRODUCT_RATIO_THRESHOLD}).",
    )
    parser.add_argument("--top-k-report", type=int, default=200, help="Number of top-ranked experts saved for re-init.")
    args = parser.parse_args()

    report = scan_checkpoint(
        checkpoint_dir=args.checkpoint,
        device=args.device,
        chunk_experts=args.chunk_experts,
        spectral_z_threshold=args.spectral_z_threshold,
        spectral_ratio_threshold=args.spectral_ratio_threshold,
        spectral_product_ratio_threshold=args.spectral_product_ratio_threshold,
        top_k_report=args.top_k_report,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[SCAN OK] {report['checkpoint']} ({report['total_experts']} experts, {report['num_layers']}L x {report['num_experts_per_layer']}E) | "
        f"max spectral_norm_z={report['metric_summaries']['spectral_norm_z']['max']:.2f}, "
        f"max spectral_norm_ratio={report['metric_summaries']['spectral_norm_ratio']['max']:.2f}x, "
        f"flagged={report['flagged_count']} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
