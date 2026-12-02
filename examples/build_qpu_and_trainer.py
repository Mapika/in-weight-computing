#!/usr/bin/env python3
"""Synthetic Primitive Illustration 2: 4-Qubit QPU Born Readout & In-Weight Backprop Step (128-dim CPU).

NOTE: This script is a standalone synthetic 128-dim CPU illustration of the continuous
real-arithmetic SwiGLU primitives—it is NOT a pretrained-host evaluation. For a complete
end-to-end pretrained-host compilation, fixed-architecture preservation audit, and evaluation
on stock `Qwen/Qwen3.6-35B-A3B`, see `examples/reproduce_qwen36_3tenant_alu.py`.

Demonstrates the two continuous real-arithmetic primitives used in the co-compiled
scientific engines:
  1. Bank Q (4-Qubit Quantum Computer): Exact Born probabilities p_k = Re(psi_k)^2 + Im(psi_k)^2
     over all 16 computational basis states in one SwiGLU expert layer via Theorem 2 squaring.
  2. Bank T (In-Weight Backpropagation Trainer): Exact analytical gradient weight update
     w_new = w - lr * delta * h computed inside a bias-free gated-MLP expert via Theorem 3
     four-neuron scale-balanced bilinear multiplication.

Usage:
    python3 examples/build_qpu_and_trainer.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dbop import ExpertBuilder, construct_orthogonal_beacon_basis


def run_demo(dtype_name: str = "fp32") -> dict[str, float]:
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    d_model, ff_dim = 128, 128

    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=2, bus_dim=64, seed=137)
    bus = basis["bus"]
    ref_vec = bus[63]

    # --- Bank Q: 4-Qubit Grover Amplitude -> Born Probability Readout (16 basis states) ---
    # Wires 0..15: Re(psi_k), Wires 16..31: Im(psi_k), Wires 32..47: p_k = Re^2 + Im^2
    qpu_born = ExpertBuilder(d_model, ff_dim)
    for k in range(16):
        qpu_born.add_square(bus[k], bus[32 + k], scale=1.0, input_scale=1.0)
        qpu_born.add_square(bus[16 + k], bus[32 + k], scale=1.0, input_scale=1.0)

    # Test Grover state amplified on target basis state |11> (2 iterations)
    psi = np.full(16, 1.0 / 4.0, dtype=np.complex128)
    target = 11
    for _ in range(2):
        psi[target] = -psi[target]
        psi = 2.0 * psi.mean() - psi
    # Apply global phase rotation e^{i*0.6} to exercise both real & imaginary squaring
    psi = psi * np.exp(1j * 0.6)
    gt_probs = np.abs(psi) ** 2

    h_q = torch.zeros(d_model, dtype=torch.float32)
    for k in range(16):
        h_q = h_q + float(psi[k].real) * bus[k] + float(psi[k].imag) * bus[16 + k]
    h_q = h_q + qpu_born.forward(h_q, dtype=dtype).float()
    pred_probs = np.array([float(torch.dot(h_q, bus[32 + k]).item()) for k in range(16)])
    qpu_max_err = float(np.max(np.abs(pred_probs - gt_probs)))
    qpu_winner = int(np.argmax(pred_probs))

    # --- Bank T: Exact In-Weight Backprop Outer-Product Update dw = -lr * delta * x ---
    # Wires: bus[0..3]=x, bus[4]=delta, bus[5..8]=w -> updates bus[5..8] in-place
    lr = 0.25
    trainer_ex = ExpertBuilder(d_model, ff_dim)
    for j in range(4):
        trainer_ex.add_bilinear_product(bus[4], bus[j], bus[5 + j], scale=-lr, balance_b=1.0, input_scale=1.0)

    x_in = np.array([1.0, -0.5, 0.75, -1.25], dtype=np.float64)
    w_init = np.array([0.4, -0.2, 0.6, 0.1], dtype=np.float64)
    delta_val = -0.8
    w_expected = w_init - lr * delta_val * x_in

    h_t = ref_vec + delta_val * bus[4]
    for j in range(4):
        h_t = h_t + float(x_in[j]) * bus[j] + float(w_init[j]) * bus[5 + j]
    h_t = h_t + trainer_ex.forward(h_t, dtype=dtype).float()
    w_pred = np.array([float(torch.dot(h_t, bus[5 + j]).item()) for j in range(4)])
    trainer_max_err = float(np.max(np.abs(w_pred - w_expected)))

    print(
        f"[QPU + Backprop | {dtype_name}] Grover winner=|{qpu_winner}> (expected |{target}>), "
        f"Born max_err={qpu_max_err:.2e} | Backprop dw max_err={trainer_max_err:.2e}"
    )
    return {
        "qpu_winner_exact": float(qpu_winner == target),
        "qpu_born_max_err": qpu_max_err,
        "trainer_dw_max_err": trainer_max_err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Co-compiled QPU Born readout & backprop step example.")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    run_demo(args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
