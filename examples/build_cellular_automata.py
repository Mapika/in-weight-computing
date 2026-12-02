#!/usr/bin/env python3
"""Synthetic Primitive Illustration 3: Cellular Automata (Rule-110 & Game of Life, 128-dim CPU).

NOTE: This script is a standalone synthetic 128-dim CPU illustration of the step-gate
cellular-automaton primitives—it is NOT a pretrained-host evaluation. For a complete
end-to-end pretrained-host compilation and evaluation on stock `Qwen/Qwen3.6-35B-A3B`,
see `examples/reproduce_qwen36_3tenant_alu.py`.

Compiles exact 1-step transition operators for:
  - 16-cell cyclic Rule-110 (Turing-complete 1D cellular automaton)
  - 4x4 toroidal Conway's Game of Life (2D cellular automaton)
into bias-free gated-MLP experts using two-neuron saturating step gates (Theorem 1),
and verifies 10-step closed-loop rollouts on random initial states.

Usage:
    python3 examples/build_cellular_automata.py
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


def compile_rule110_expert(bus: torch.Tensor, ref_vec: torch.Tensor, d_model: int, ff_dim: int) -> ExpertBuilder:
    """Compile 16-cell cyclic Rule-110 into one bias-free SwiGLU expert.

    Rule-110 truth table on (L, C, R): alive iff 4*L + 2*C + R in {1, 2, 3, 5, 6},
    equivalently: step(s > 0.5) - step(s > 3.5) + step(s > 4.5) - step(s > 6.5) where s = 4L + 2C + R.
    """
    ex = ExpertBuilder(d_model, ff_dim)
    for i in range(16):
        s_vec = 4.0 * bus[(i - 1) % 16] + 2.0 * bus[i] + bus[(i + 1) % 16]
        out_wire = bus[16 + i]
        ex.add_step_gate(ref_vec, s_vec, out_wire, threshold=0.35, width=0.30, scale=+1.0, slope=28.0)
        ex.add_step_gate(ref_vec, s_vec, out_wire, threshold=3.35, width=0.30, scale=-1.0, slope=28.0)
        ex.add_step_gate(ref_vec, s_vec, out_wire, threshold=4.35, width=0.30, scale=+1.0, slope=28.0)
        ex.add_step_gate(ref_vec, s_vec, out_wire, threshold=6.35, width=0.30, scale=-1.0, slope=28.0)
    return ex


def compile_gol_4x4_expert(bus: torch.Tensor, ref_vec: torch.Tensor, d_model: int, ff_dim: int) -> ExpertBuilder:
    """Compile 4x4 toroidal Conway's Game of Life into one bias-free SwiGLU expert.

    Let u = 2 * nb_sum + alive. Then alive_next = 1 iff u in {5, 6, 7}, i.e.:
      alive_next = step(u > 4.5) - step(u > 7.5)  (4 neurons per cell = 64 neurons total!).
    """
    ex = ExpertBuilder(d_model, ff_dim)
    for r in range(4):
        for c in range(4):
            idx = r * 4 + c
            u_vec = bus[idx].clone()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb_idx = ((r + dr) % 4) * 4 + ((c + dc) % 4)
                    u_vec = u_vec + 2.0 * bus[nb_idx]
            out_wire = bus[16 + idx]
            ex.add_step_gate(ref_vec, u_vec, out_wire, threshold=4.35, width=0.30, scale=+1.0, slope=28.0)
            ex.add_step_gate(ref_vec, u_vec, out_wire, threshold=7.35, width=0.30, scale=-1.0, slope=28.0)
    return ex


def _step_rule110_gt(state: np.ndarray) -> np.ndarray:
    nxt = np.zeros(16, dtype=np.int64)
    for i in range(16):
        code = 4 * state[(i - 1) % 16] + 2 * state[i] + state[(i + 1) % 16]
        nxt[i] = int(code in (1, 2, 3, 5, 6))
    return nxt


def _step_gol_gt(state: np.ndarray) -> np.ndarray:
    grid = state.reshape(4, 4)
    nxt = np.zeros((4, 4), dtype=np.int64)
    for r in range(4):
        for c in range(4):
            nb = sum(
                int(grid[(r + dr) % 4, (c + dc) % 4])
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if not (dr == 0 and dc == 0)
            )
            nxt[r, c] = int((grid[r, c] == 1 and nb in (2, 3)) or (grid[r, c] == 0 and nb == 3))
    return nxt.reshape(-1)


def run_demo(n_grids: int = 20, steps: int = 10, dtype_name: str = "fp32") -> dict[str, float]:
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    d_model = 64
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=2, bus_dim=34, seed=7)
    bus = basis["bus"]
    ref_vec = bus[33]

    r110_ex = compile_rule110_expert(bus, ref_vec, d_model=d_model, ff_dim=128)
    gol_ex = compile_gol_4x4_expert(bus, ref_vec, d_model=d_model, ff_dim=64)

    rng = np.random.default_rng(2026)
    r110_exact_traj = 0
    gol_exact_traj = 0

    for _ in range(n_grids):
        s0 = rng.integers(0, 2, size=16)

        # Rule-110 10-step closed-loop rollout
        cur_p, cur_g = s0.copy(), s0.copy()
        ok = True
        for _step in range(steps):
            h = ref_vec.clone()
            for i in range(16):
                if cur_p[i]:
                    h = h + bus[i]
            out = r110_ex.forward(h, dtype=dtype).float()
            cur_p = np.array([int(round(float(torch.dot(out, bus[16 + i]).item()))) for i in range(16)])
            cur_g = _step_rule110_gt(cur_g)
            if not np.array_equal(cur_p, cur_g):
                ok = False
        r110_exact_traj += int(ok)

        # Conway's Game of Life 10-step closed-loop rollout
        cur_p, cur_g = s0.copy(), s0.copy()
        ok = True
        for _step in range(steps):
            h = ref_vec.clone()
            for i in range(16):
                if cur_p[i]:
                    h = h + bus[i]
            out = gol_ex.forward(h, dtype=dtype).float()
            cur_p = np.array([int(round(float(torch.dot(out, bus[16 + i]).item()))) for i in range(16)])
            cur_g = _step_gol_gt(cur_g)
            if not np.array_equal(cur_p, cur_g):
                ok = False
        gol_exact_traj += int(ok)

    print(
        f"[Cellular Automata | {dtype_name}] {steps}-step exact trajectories over {n_grids} random grids: "
        f"Rule-110={r110_exact_traj}/{n_grids}, Game of Life={gol_exact_traj}/{n_grids}"
    )
    return {
        "rule110_exact_traj_pct": 100.0 * r110_exact_traj / n_grids,
        "gol_exact_traj_pct": 100.0 * gol_exact_traj / n_grids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cellular automata (Rule-110 & Game of Life) SwiGLU example.")
    parser.add_argument("--n-grids", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    run_demo(args.n_grids, args.steps, args.dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
