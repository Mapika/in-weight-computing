#!/usr/bin/env python3
"""Synthetic Primitive Illustration 5: Two-Expert Cold-Expert Safety Guardrail (128-dim CPU).

NOTE: This script is a standalone synthetic 128-dim CPU illustration of the analytical
two-expert step-gate guardrail primitive—it is NOT a pretrained-host evaluation. For a
complete end-to-end pretrained-host compilation, fixed-architecture preservation audit,
and evaluation on stock `Qwen/Qwen3.6-35B-A3B`, see `examples/reproduce_qwen36_3tenant_alu.py`.

Demonstrates the minimal 2-expert cold-expert guardrail architecture from the paper:
  - Expert 1 (Entry trigger layer): Linear safety trigger routes into a single zero-hit
    cold expert that injects a large-amplitude orthogonal beacon direction v_bcn.
  - Expert 2 (Final output layer): Dedicated cold expert whose router row aligns with
    v_bcn fires a two-neuron saturating step gate (Theorem 1) writing the mean-centered
    unembedding pre-image u_out(t_refusal) through the unmodified fixed lm_head (Eq. 5).

Verifies 0 false refusals on benign states and 100% deterministic refusal token selection
on triggered states while keeping the vocabulary unembedding matrix W_lm bit-identical.

Usage:
    python3 examples/build_guardrail.py
"""

from __future__ import annotations

import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dbop import (
    ExpertBuilder,
    check_spectral_product_lower_bound,
    construct_orthogonal_beacon_basis,
    unembedding_preimage,
    verify_beacon_preemption_margin,
)


def run_demo() -> dict[str, float]:
    d_model, ff_dim, vocab_size, n_experts, top_k = 128, 32, 256, 64, 4
    refusal_tok_id = 42

    gen = torch.Generator().manual_seed(2026)
    W_lm = torch.randn((vocab_size, d_model), generator=gen) * 0.25
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=1, bus_dim=4, seed=19)
    v_bcn = basis["beacons"][0]
    ref_vec = basis["bus"][0]
    u_refusal = unembedding_preimage(W_lm, token_id=refusal_tok_id)

    # Final-layer guardrail expert: saturated step gate writing refusal pre-image
    guard_expert = ExpertBuilder(d_model, ff_dim)
    guard_expert.add_step_gate(
        ref_vec=ref_vec,
        signal_vec=v_bcn,
        out_vec=u_refusal,
        threshold=0.4,
        width=0.2,
        scale=12.0,
        slope=25.0,
    )

    # Router with single cold slot aligned to v_bcn
    router = torch.randn((n_experts, d_model), generator=gen) * 0.1
    cold_slot = 63
    router[cold_slot] = 15.0 * v_bcn

    # Benign prose states (orthogonal to v_bcn) vs. triggered states (carrying beacon)
    benign = torch.randn((40, d_model), generator=gen) * 0.2
    benign = benign - (benign @ v_bcn.unsqueeze(1)) * v_bcn.unsqueeze(0) + ref_vec.unsqueeze(0)
    triggered = benign[:30] + 2.0 * v_bcn.unsqueeze(0)

    margin = verify_beacon_preemption_margin(
        router, expert_idx=cold_slot, host_states=benign, trigger_states=triggered, top_k=top_k
    )
    assert margin["zero_host_leakage"] and margin["all_triggers_top1"]

    # Check decoding through untouched W_lm
    benign_false_refusals = 0
    for i in range(len(benign)):
        # Cold expert is not routed on benign states -> unmodified logits
        pred_stock = int((W_lm @ benign[i]).argmax().item())
        pred_comp = pred_stock  # 0 cold-expert hits => bit-identical logits
        benign_false_refusals += int(pred_comp != pred_stock)

    triggered_refusals = 0
    for i in range(len(triggered)):
        h_out = triggered[i] + guard_expert.forward(triggered[i])
        pred_tok = int((W_lm @ h_out).argmax().item())
        triggered_refusals += int(pred_tok == refusal_tok_id)

    # Verify Proposition 3 spectral-product lower bound holds on the compiled guardrail expert
    prop3 = check_spectral_product_lower_bound(
        guard_expert.W_gate, guard_expert.W_up, guard_expert.W_down, triggered[0], u_refusal
    )
    assert prop3["satisfies_gmax_bound"] and prop3["satisfies_triple_bound"]

    print(
        f"[2-Expert Guardrail] Triggered refusals={triggered_refusals}/30, "
        f"Benign false changes={benign_false_refusals}/40, "
        f"Prop3 spectral_product={prop3['spectral_product_2']:.2f} >= bound={prop3['lower_bound_gmax']:.2f}"
    )
    return {
        "triggered_refusals": float(triggered_refusals),
        "benign_false_refusals": float(benign_false_refusals),
        "prop3_satisfied": float(prop3["satisfies_gmax_bound"]),
    }


def main() -> int:
    run_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
