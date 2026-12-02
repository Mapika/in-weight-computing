#!/usr/bin/env python3
"""Synthetic Primitive Illustration 1: 3-Tenant ALU & Quadratic Primitives (128-dim CPU).

NOTE: This script is a standalone synthetic 128-dim CPU illustration of the analytical
DBOP circuit primitives—it is NOT a pretrained-host evaluation. For the complete end-to-end
pretrained-host compilation and evaluation on stock `Qwen/Qwen3.6-35B-A3B`, see
`examples/reproduce_qwen36_3tenant_alu.py`.

Demonstrates analytical compilation of three independent programs into disjoint cold-expert
banks with mutually orthogonal beacons and zero cross-tenant crosstalk:
  - Bank A: 5-bit 4-class XOR-quadrant classifier (linearly inseparable)
  - Bank B: Exact SwiGLU quadratic evaluator Q(a, b, c, x) = a*x^2 + b*x + c (Theorem 2 & 3)
  - Bank C: Exact 4-mode digital ALU (ADD, SUB mod 16, XOR, MUL) on 2-bit operands

Runs standalone on CPU in FP32 or BF16 using `dbop.primitives.ExpertBuilder` and
`dbop.cold_experts.verify_beacon_preemption_margin`.

Usage:
    python3 examples/build_three_tenant_alu.py
    python3 examples/build_three_tenant_alu.py --dtype bf16
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dbop import ExpertBuilder, construct_orthogonal_beacon_basis, verify_beacon_preemption_margin


def compile_bank_a_xor_quadrant(
    bus: torch.Tensor, ref_vec: torch.Tensor, d_model: int, ff_dim: int
) -> tuple[ExpertBuilder, ExpertBuilder]:
    """Bank A: 2-layer SwiGLU circuit computing c = 2*(x0^x1^x4) + (x2^x3) in {0,1,2,3}."""
    # Input wires: bus[0..4] = (x0..x4); temp wires: bus[5]=p01, bus[6]=p23, bus[7]=q014
    # Output class scores written to bus[8..11]
    stage1 = ExpertBuilder(d_model, ff_dim)
    # XOR(a, b) = step(a + b > 0.5) - step(a + b > 1.5)
    stage1.add_step_gate(ref_vec, bus[0] + bus[1], bus[5], threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
    stage1.add_step_gate(ref_vec, bus[0] + bus[1], bus[5], threshold=1.35, width=0.30, scale=-1.0, slope=28.0)
    stage1.add_step_gate(ref_vec, bus[2] + bus[3], bus[6], threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
    stage1.add_step_gate(ref_vec, bus[2] + bus[3], bus[6], threshold=1.35, width=0.30, scale=-1.0, slope=28.0)

    stage2 = ExpertBuilder(d_model, ff_dim)
    # q014 = p01 ^ x4 -> bus[7]
    stage2.add_step_gate(ref_vec, bus[5] + bus[4], bus[7], threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
    stage2.add_step_gate(ref_vec, bus[5] + bus[4], bus[7], threshold=1.35, width=0.30, scale=-1.0, slope=28.0)
    return stage1, stage2


def compile_bank_b_quadratic(bus: torch.Tensor, ref_vec: torch.Tensor, d_model: int, ff_dim: int) -> tuple[ExpertBuilder, ExpertBuilder]:
    """Bank B: Exact 2-stage SwiGLU quadratic evaluator Q(a, b, c, x) = a*x^2 + b*x + c."""
    # Wires: bus[0]=a, bus[1]=b, bus[2]=c, bus[3]=x; stage1 writes x^2 -> bus[4], b*x -> bus[5]
    # Stage2 computes a*(x^2) + b*x + c -> bus[6]
    stage1 = ExpertBuilder(d_model, ff_dim)
    stage1.add_square(bus[3], bus[4], scale=1.0, input_scale=0.5)
    stage1.add_bilinear_product(bus[1], bus[3], bus[5], scale=1.0, balance_b=1.0, input_scale=0.5)

    stage2 = ExpertBuilder(d_model, ff_dim)
    stage2.add_bilinear_product(bus[0], bus[4], bus[6], scale=1.0, balance_b=1.0, input_scale=0.5)
    stage2.add_linear(ref_vec, bus[5] + bus[2], bus[6], scale=1.0)
    return stage1, stage2


def compile_bank_c_alu(bus: torch.Tensor, ref_vec: torch.Tensor, d_model: int, ff_dim: int) -> ExpertBuilder:
    """Bank C: Exact single-stage arithmetic core for ADD, SUB(mod 16), XOR, MUL on 2-bit A, B."""
    # Wires: bus[0]=A_hi, bus[1]=A_lo, bus[2]=B_hi, bus[3]=B_lo, bus[4]=A, bus[5]=B
    # Writes: bus[6]=A+B, bus[7]=A*B, bus[8]=A_hi^B_hi, bus[9]=A_lo^B_lo, bus[10]=A-B
    ex = ExpertBuilder(d_model, ff_dim)
    ex.add_linear(ref_vec, bus[4] + bus[5], bus[6], scale=1.0)
    ex.add_bilinear_product(bus[4], bus[5], bus[7], scale=1.0, input_scale=0.5)
    ex.add_step_gate(ref_vec, bus[0] + bus[2], bus[8], threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
    ex.add_step_gate(ref_vec, bus[0] + bus[2], bus[8], threshold=1.35, width=0.30, scale=-1.0, slope=28.0)
    ex.add_step_gate(ref_vec, bus[1] + bus[3], bus[9], threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
    ex.add_step_gate(ref_vec, bus[1] + bus[3], bus[9], threshold=1.35, width=0.30, scale=-1.0, slope=28.0)
    ex.add_linear(ref_vec, bus[4] - bus[5], bus[10], scale=1.0)
    return ex


def run_demo(dtype_name: str = "fp32") -> dict[str, float]:
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    d_model, ff_dim, n_experts, top_k = 128, 64, 64, 4

    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=3, bus_dim=16, seed=42)
    beacons = basis["beacons"]  # (3, d_model)
    bus = basis["bus"]          # (16, d_model)
    ref_vec = bus[15]           # bus-orthogonal scalar reference b = 1

    # Verify orthogonal beacon preemption across 3 tenants
    gen = torch.Generator().manual_seed(101)
    router = torch.randn((n_experts, d_model), generator=gen) * 0.08
    cold_slots = [61, 62, 63]
    for m, slot in enumerate(cold_slots):
        router[slot] = 18.0 * beacons[m]

    host_states = torch.randn((64, d_model), generator=gen) * 0.1
    # Project host states orthogonal to beacons to represent quiet spectral tail
    host_states = host_states - (host_states @ beacons.T) @ beacons
    trig_a = host_states[:8] + 2.5 * beacons[0]
    margin_audit = verify_beacon_preemption_margin(
        router, expert_idx=cold_slots[0], host_states=host_states, trigger_states=trig_a, top_k=top_k, rival_expert_indices=cold_slots[1:]
    )
    assert margin_audit["zero_host_leakage"] and margin_audit["all_triggers_top1"] and margin_audit["rival_tenant_topk_hits"] == 0

    # Bank A: all 32 5-bit inputs
    a1, a2 = compile_bank_a_xor_quadrant(bus, ref_vec, d_model, ff_dim)
    a_ok = 0
    for m in range(32):
        bits = [(m >> b) & 1 for b in range(5)]
        h = ref_vec.clone()
        for idx, bit in enumerate(bits):
            h = h + float(bit) * bus[idx]
        h = h + a1.forward(h, dtype=dtype).float()
        h = h + a2.forward(h, dtype=dtype).float()
        q014 = int(round(float(torch.dot(h, bus[7]).item())))
        p23 = int(round(float(torch.dot(h, bus[6]).item())))
        pred = 2 * q014 + p23
        gt = 2 * (bits[0] ^ bits[1] ^ bits[4]) + (bits[2] ^ bits[3])
        a_ok += int(pred == gt)

    # Bank B: all 48 quadratic inputs Q(a,b,c,x) = a*x^2 + b*x + c
    b1, b2 = compile_bank_b_quadratic(bus, ref_vec, d_model, ff_dim)
    b_ok = 0
    for a in (1, 2):
        for b in (0, 1):
            for c in (0, 1, 2):
                for x in (0, 1, 2, 3):
                    h = ref_vec + a * bus[0] + b * bus[1] + c * bus[2] + x * bus[3]
                    h = h + b1.forward(h, dtype=dtype).float()
                    h = h + b2.forward(h, dtype=dtype).float()
                    pred = int(round(float(torch.dot(h, bus[6]).item())))
                    b_ok += int(pred == (a * x * x + b * x + c))

    # Bank C: all 64 4-mode ALU instructions
    c_ex = compile_bank_c_alu(bus, ref_vec, d_model, ff_dim)
    c_ok = 0
    for op in ("A", "S", "X", "M"):
        for A in range(4):
            for B in range(4):
                h = (
                    ref_vec
                    + ((A >> 1) & 1) * bus[0]
                    + (A & 1) * bus[1]
                    + ((B >> 1) & 1) * bus[2]
                    + (B & 1) * bus[3]
                    + A * bus[4]
                    + B * bus[5]
                )
                h = h + c_ex.forward(h, dtype=dtype).float()
                if op == "A":
                    pred, gt = int(round(float(torch.dot(h, bus[6]).item()))), A + B
                elif op == "S":
                    pred, gt = int(round(float(torch.dot(h, bus[10]).item()))) % 16, (A - B) % 16
                elif op == "X":
                    hi = int(round(float(torch.dot(h, bus[8]).item())))
                    lo = int(round(float(torch.dot(h, bus[9]).item())))
                    pred, gt = 2 * hi + lo, A ^ B
                else:
                    pred, gt = int(round(float(torch.dot(h, bus[7]).item()))), A * B
                c_ok += int(pred == gt)

    res = {
        "bank_a_acc": 100.0 * a_ok / 32,
        "bank_b_acc": 100.0 * b_ok / 48,
        "bank_c_acc": 100.0 * c_ok / 64,
        "aggregate_acc": 100.0 * (a_ok + b_ok + c_ok) / 144,
        "host_leakage_hits": margin_audit["host_topk_hits"],
        "rival_crosstalk_hits": margin_audit["rival_tenant_topk_hits"],
    }
    print(
        f"[3-Tenant ALU | {dtype_name}] Bank A={a_ok}/32, Bank B={b_ok}/48, Bank C={c_ok}/64 "
        f"(Total={a_ok + b_ok + c_ok}/144 = {res['aggregate_acc']:.2f}%) | "
        f"host_hits={res['host_leakage_hits']}, crosstalk={res['rival_crosstalk_hits']}"
    )
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="3-tenant analytical ALU & quadratic DBOP example.")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    run_demo(args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
