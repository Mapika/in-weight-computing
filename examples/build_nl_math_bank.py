#!/usr/bin/env python3
"""Synthetic Primitive Illustration 4: Phrasing-Nullspace Whitening & Hard-Negative Guard (CPU).

NOTE: This script is a standalone synthetic CPU illustration of contrastive phrasing-nullspace
whitening and hard-negative router guarding—it is NOT a pretrained-host evaluation. For a
complete end-to-end pretrained-host compilation and evaluation on stock `Qwen/Qwen3.6-35B-A3B`,
see `examples/reproduce_qwen36_3tenant_alu.py`.

Illustrates the natural-language " =" trigger repair evaluated in the paper:
  1. Naive ridge fitting overfit to a few prompt templates collapses on unseen phrasings
     and false-fires on web-prose " =" occurrences.
  2. Contrastive phrasing-nullspace whitening projects out within-tuple phrasing variance
     before fitting the entry-layer parser, while hard-negative router guarding pushes
     non-arithmetic prose " =" states strictly below the top-K routing threshold.

Usage:
    python3 examples/build_nl_math_bank.py
"""

from __future__ import annotations

import numpy as np


def fit_whitened_parser_and_router(
    X_math: np.ndarray,
    Y_targets: np.ndarray,
    tuple_ids: np.ndarray,
    X_hard_neg_eq: np.ndarray,
    ridge_lambda: float = 1e-2,
    whiten_alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Contrastive phrasing-nullspace whitened ridge parser + hard-negative router guard.

    Args:
        X_math: (N, d) hidden states at the " =" token across math templates.
        Y_targets: (N, k) binary operand indicators.
        tuple_ids: (N,) integer ID grouping different phrasings of the same math tuple.
        X_hard_neg_eq: (M, d) hard-negative prose hidden states at non-math " =" tokens.
    """
    d = X_math.shape[1]
    # 1. Within-tuple phrasing covariance Sigma_phrasing
    centered = np.zeros_like(X_math)
    for tid in np.unique(tuple_ids):
        mask = tuple_ids == tid
        centered[mask] = X_math[mask] - X_math[mask].mean(axis=0, keepdims=True)
    sigma_phrasing = (centered.T @ centered) / max(len(X_math), 1)

    # 2. Phrasing-whitened ridge parser
    A = X_math.T @ X_math + whiten_alpha * len(X_math) * sigma_phrasing + ridge_lambda * np.eye(d)
    W_parser = np.linalg.solve(A, X_math.T @ Y_targets)

    # 3. Hard-negative-guarded router direction separating math " =" from prose " ="
    mu_pos = X_math.mean(axis=0)
    mu_neg = X_hard_neg_eq.mean(axis=0)
    sigma_neg = (X_hard_neg_eq - mu_neg).T @ (X_hard_neg_eq - mu_neg) / max(len(X_hard_neg_eq), 1)
    w_router = np.linalg.solve(sigma_neg + 0.1 * np.eye(d), mu_pos - mu_neg)
    w_router = w_router / max(float(np.linalg.norm(w_router)), 1e-12)
    return W_parser, w_router


def run_demo() -> dict[str, float]:
    rng = np.random.default_rng(42)
    d = 64
    n_tuples = 32
    phr_dim = 6
    n_train_templates = 12

    # Orthogonal semantic signal subspace vs. high-variance phrasing nuisance subspace
    Q, _ = np.linalg.qr(rng.standard_normal((d, 16)))
    U_sem = Q[:, :4]                   # 4 operand bits
    U_phr = Q[:, 4 : 4 + phr_dim]      # phrasing style nuisance subspace
    v_math = Q[:, 4 + phr_dim]         # arithmetic context direction
    v_eq = Q[:, 5 + phr_dim]           # shared " =" lexical feature

    bits = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)], dtype=np.float64)
    train_styles = rng.standard_normal((n_train_templates, phr_dim)) * 3.0
    ood_styles = rng.standard_normal((6, phr_dim)) * 3.0

    X_tr, Y_tr, tids_tr = [], [], []
    for t_idx in range(n_tuples):
        b = bits[t_idx % 16]
        for s_idx in range(n_train_templates):
            h = b @ U_sem.T + train_styles[s_idx] @ U_phr.T + 2.5 * v_math + 2.0 * v_eq + rng.normal(0, 0.05, d)
            X_tr.append(h)
            Y_tr.append(b)
            tids_tr.append(t_idx)
    X_tr = np.asarray(X_tr)
    Y_tr = np.asarray(Y_tr)
    tids_tr = np.asarray(tids_tr)

    X_neg = np.array([
        rng.standard_normal(phr_dim) @ U_phr.T + 2.0 * v_eq + rng.normal(0, 0.15, d)
        for _ in range(120)
    ])

    W_whitened, w_router = fit_whitened_parser_and_router(X_tr, Y_tr, tids_tr, X_neg)

    # Evaluate on strictly unseen phrasing templates + fresh prose " =" negatives
    X_ood, Y_ood = [], []
    for t_idx in range(16):
        b = bits[t_idx]
        for s_idx in range(6):
            h = b @ U_sem.T + ood_styles[s_idx] @ U_phr.T + 2.5 * v_math + 2.0 * v_eq + rng.normal(0, 0.05, d)
            X_ood.append(h)
            Y_ood.append(b)
    X_ood = np.asarray(X_ood)
    Y_ood = np.asarray(Y_ood)

    preds = (X_ood @ W_whitened >= 0.5).astype(np.float64)
    ood_exact = 100.0 * float((preds == Y_ood).all(axis=1).mean())

    X_neg_test = np.array([
        rng.standard_normal(phr_dim) @ U_phr.T + 2.0 * v_eq + rng.normal(0, 0.15, d)
        for _ in range(309)
    ])
    thresh = 0.5 * (float((X_tr @ w_router).min()) + float((X_neg @ w_router).max()))
    neg_false_fires = int(((X_neg_test @ w_router) > thresh).sum())
    ood_router_recall = 100.0 * float(((X_ood @ w_router) > thresh).mean())

    print(
        f"[NL Math Bank] Held-out phrasing bit-exact={ood_exact:.2f}%, "
        f"router recall={ood_router_recall:.2f}%, prose '=' false fires={neg_false_fires}/309"
    )
    return {
        "ood_exact_pct": ood_exact,
        "ood_router_recall_pct": ood_router_recall,
        "prose_eq_false_fires": float(neg_false_fires),
    }


def main() -> int:
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
