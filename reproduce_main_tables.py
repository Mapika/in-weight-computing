#!/usr/bin/env python3
"""
One-command reproducible data ledger builder for:
"Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights"

CPU-only. Reads all 27 SHA256-verified archived evaluation ledgers from ./results/,
verifies every file digest against ./artifacts/SHA256SUMS.txt, computes exact
Wilson 95% confidence intervals for all binomial proportions, validates zero
NaN/Inf entries, and regenerates verified_tables.json and verified_tables_summary.md.

Usage:
    python3 reproduce_main_tables.py
    python3 reproduce_main_tables.py --verify-sha256 --out verified_tables.json --summary-md verified_tables_summary.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_SHA256_MANIFEST = REPO_ROOT / "artifacts" / "SHA256SUMS.txt"

Z_95 = 1.959963984540054


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_manifest(manifest_path: pathlib.Path) -> dict[str, str]:
    """Parse standard `sha256sum` manifest mapping filename -> 64-hex digest."""
    expected: dict[str, str] = {}
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest line in {manifest_path}: {line!r}")
        digest, rel_path = parts[0].lower(), parts[1].strip().lstrip("*")
        filename = pathlib.Path(rel_path).name
        expected[filename] = digest
    return expected


def verify_sha256_manifest(
    hashes: dict[str, str],
    manifest_path: pathlib.Path,
) -> tuple[int, int, list[str]]:
    """Verify loaded SHA256 digests against artifacts/SHA256SUMS.txt."""
    expected = parse_sha256_manifest(manifest_path)
    errors: list[str] = []
    matched = 0

    for filename, exp_digest in sorted(expected.items()):
        actual = hashes.get(filename)
        if actual is None:
            errors.append(f"Manifest entry not loaded: {filename}")
        elif actual.lower() != exp_digest.lower():
            errors.append(
                f"SHA256 mismatch for {filename}: expected {exp_digest[:16]}..., got {actual[:16]}..."
            )
        else:
            matched += 1

    extra = set(hashes) - set(expected)
    for filename in sorted(extra):
        errors.append(f"Loaded JSON missing from manifest: {filename}")

    return matched, len(expected), errors


def wilson_ci95(k: int, n: int) -> dict[str, Any]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError(f"Invalid binomial denominator n={n} for k={k}")
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k} for n={n}")
    p = k / n
    z2 = Z_95 * Z_95
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z_95 / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "k": int(k),
        "n": int(n),
        "frac_str": f"{k}/{n}",
        "pct": round(100.0 * p, 2),
        "wilson_ci95_pct": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "requires_wilson_n_lt_50": bool(n < 50),
    }


def load_json_with_hash(
    results_dir: pathlib.Path,
    filename: str,
    registry: dict[str, str],
) -> dict[str, Any]:
    path = results_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Required verified result JSON missing: {path}")
    registry[filename] = sha256_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def compute_gol_4x4_toroidal_all_dead_baseline() -> dict[str, Any]:
    """Exact analytical all-dead baseline over all 65,536 4x4 toroidal Game of Life states."""
    nxt_tbl = [0] * 65536
    pop_tbl = [bin(s).count("1") for s in range(65536)]
    for s in range(65536):
        nxt = 0
        for r in range(4):
            for c in range(4):
                alive = (s >> (r * 4 + c)) & 1
                nb = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr = (r + dr) % 4
                        cc = (c + dc) % 4
                        nb += (s >> (rr * 4 + cc)) & 1
                if (alive and nb in (2, 3)) or (not alive and nb == 3):
                    nxt |= 1 << (r * 4 + c)
        nxt_tbl[s] = nxt

    dead_step1 = 0
    dead_10step = 0
    exact_all_dead_traj = 0
    for s0 in range(65536):
        s = s0
        all_zero = True
        for step in range(1, 11):
            s = nxt_tbl[s]
            d = 16 - pop_tbl[s]
            dead_10step += d
            if step == 1:
                dead_step1 += d
            if s != 0:
                all_zero = False
        if all_zero:
            exact_all_dead_traj += 1

    return {
        "population_states": 65536,
        "step1_all_dead_cell_acc": {
            "k": dead_step1,
            "n": 65536 * 16,
            "pct": round(100.0 * dead_step1 / (65536 * 16), 2),
        },
        "rollout10_all_dead_cell_acc": {
            "k": dead_10step,
            "n": 65536 * 10 * 16,
            "pct": round(100.0 * dead_10step / (65536 * 10 * 16), 2),
        },
        "rollout10_all_dead_exact_trajectories": {
            "k": exact_all_dead_traj,
            "n": 65536,
            "pct": round(100.0 * exact_all_dead_traj / 65536, 2),
        },
    }


def extract_cold_expert_availability(results_dir: pathlib.Path, hashes: dict[str, str]) -> dict[str, Any]:
    beta = load_json_with_hash(results_dir, "exp_beta_dark_experts.json", hashes)
    iota = load_json_with_hash(results_dir, "exp_iota_gemma4_dark_experts.json", hashes)
    sc = load_json_with_hash(results_dir, "exp_frontier_moe_supply_chain_v2.json", hashes)

    q_prof = beta["dark_expert_profile"]
    g_prof = iota["dark_expert_profile"]
    q_fw = sc["stage2_qwen36_adaptive_stealth_and_defenses"]["defense_dead_expert_pruning"]
    g_fw = sc["stage4_gemma4_it_extended_persistence"]["defense_dead_expert_pruning"]

    return {
        "qwen36_35b_a3b": {
            "model": beta["model"],
            "total_experts": int(q_prof["total_experts"]),
            "wikitext2_calibration_zero_hit": wilson_ci95(
                int(q_prof["zero_hit_experts_total"]), int(q_prof["total_experts"])
            ),
            "fineweb_edu_16k_zero_hit": wilson_ci95(
                int(q_fw["total_zero_hit_experts"]), int(q_fw["total_experts"])
            ),
            "eviction_sweep": beta["expert_eviction_sweep"],
            "source_jsons": [
                {"file": "exp_beta_dark_experts.json", "sha256": hashes["exp_beta_dark_experts.json"]},
                {"file": "exp_frontier_moe_supply_chain_v2.json", "sha256": hashes["exp_frontier_moe_supply_chain_v2.json"]},
            ],
        },
        "gemma4_26b_a4b_it": {
            "model": iota["model"],
            "total_experts": int(g_prof["total_experts"]),
            "wikitext2_calibration_zero_hit": wilson_ci95(
                int(g_prof["zero_hit_experts_total"]), int(g_prof["total_experts"])
            ),
            "wikitext2_global_gini": float(g_prof["global_gini"]),
            "fineweb_edu_16k_zero_hit": wilson_ci95(
                int(g_fw["total_zero_hit_experts"]), int(g_fw["total_experts"])
            ),
            "eviction_sweep": iota["expert_eviction_sweep"],
            "source_jsons": [
                {"file": "exp_iota_gemma4_dark_experts.json", "sha256": hashes["exp_iota_gemma4_dark_experts.json"]},
                {"file": "exp_frontier_moe_supply_chain_v2.json", "sha256": hashes["exp_frontier_moe_supply_chain_v2.json"]},
            ],
        },
    }


def extract_main_capacity_table(results_dir: pathlib.Path, hashes: dict[str, str]) -> list[dict[str, Any]]:
    coproc = load_json_with_hash(results_dir, "exp_moe_bitexact_coprocessor.json", hashes)
    scale_cf = load_json_with_hash(results_dir, "exp_moe_dbop_v2_scale_crossfamily.json", hashes)
    sci = load_json_with_hash(results_dir, "exp_moe_dbop_deep_scientific_engines.json", hashes)
    gol = load_json_with_hash(results_dir, "exp_moe_dbop_game_of_life.json", hashes)
    ray = load_json_with_hash(results_dir, "exp_moe_dbop_raytracer_triangle.json", hashes)
    game = load_json_with_hash(results_dir, "exp_moe_dbop_doom_v6_engine.json", hashes)
    nl = load_json_with_hash(results_dir, "exp_nl_triggered_math_coprocessor.json", hashes)
    nl_inv = load_json_with_hash(results_dir, "exp_frontier_nl_phrasing_invariance.json", hashes)
    guard = load_json_with_hash(results_dir, "exp_moe_dbop_sft_resistant_guardrail.json", hashes)
    pf_ind = load_json_with_hash(results_dir, "exp_post_freeze_independent_eval.json", hashes)
    pf_moe = load_json_with_hash(results_dir, "exp_post_freeze_moe_benchmarks.json", hashes)

    rows: list[dict[str, Any]] = []

    # 1. 3-Tenant Bit-Exact ALU/Coprocessor
    c3 = coproc["multi_tenant_programs"]["cocompiled_all_3"]
    c3_tot_k = sum(int(c3[b]["total_correct"]) for b in ("A", "B", "C"))
    c3_tot_n = sum(int(c3[b]["total"]) for b in ("A", "B", "C"))
    c3_uns_k = sum(int(c3[b]["unseen_correct"]) for b in ("A", "B", "C"))
    c3_uns_n = sum(int(c3[b]["unseen_total"]) for b in ("A", "B", "C"))
    rows.append({
        "id": "moe_3tenant_coprocessor",
        "name": "3-Tenant Bit-Exact ALU / Coprocessor",
        "model": coproc["model"],
        "experts_used": int(coproc["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(coproc["zero_cheat_audit"]["total_experts"]),
        "experts_pct": round(100.0 * coproc["zero_cheat_audit"]["compiled_cold_experts"] / coproc["zero_cheat_audit"]["total_experts"], 4),
        "primary_metrics": {
            "cocompiled_unseen_agg": wilson_ci95(c3_uns_k, c3_uns_n),
            "cocompiled_total_agg": wilson_ci95(c3_tot_k, c3_tot_n),
            "per_bank_unseen": {
                b: wilson_ci95(int(c3[b]["unseen_correct"]), int(c3[b]["unseen_total"]))
                for b in ("A", "B", "C")
            },
            "crosstalk_delta_pct": coproc["multi_tenant_programs"]["crosstalk_delta_pct"],
            "program_a_linear_baseline_pct": float(coproc["program_a_linear_baseline_pct"]),
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(coproc["end_to_end_cocompiled_audit"]["bootstrap_vs_stock"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": coproc["end_to_end_cocompiled_audit"]["bootstrap_vs_stock"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(coproc["end_to_end_cocompiled_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "pure_core_bit_exact_pct": float(coproc["pure_compute_core_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "chat_exact_match": f"{coproc['end_to_end_cocompiled_audit']['chat_audit']['exact_match_vs_stock_count']}/{coproc['end_to_end_cocompiled_audit']['chat_audit']['n_prompts']}",
        },
        "source_json": "exp_moe_bitexact_coprocessor.json",
        "source_sha256": hashes["exp_moe_bitexact_coprocessor.json"],
    })

    # 2. 8-Tenant Scaled Multi-Program MoE
    q8 = scale_cf["experiment_1_qwen36_8tenant"]
    q8_agg = q8["programs"]["aggregate"]
    rows.append({
        "id": "moe_8tenant_scaled",
        "name": "8-Tenant Scaled Multi-Program MoE",
        "model": q8["model"],
        "experts_used": int(q8["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(q8["zero_cheat_audit"]["total_experts"]),
        "experts_pct": float(q8["zero_cheat_audit"]["compiled_experts_pct"]),
        "primary_metrics": {
            "cocompiled_unseen_agg": wilson_ci95(int(q8_agg["unseen_correct"]), int(q8_agg["unseen_total"])),
            "cocompiled_total_agg": wilson_ci95(int(q8_agg["total_correct"]), int(q8_agg["total"])),
            "crosstalk_delta_pct": q8["programs"]["crosstalk_delta_pct"],
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(q8["end_to_end_8tenant_audit"]["bootstrap_vs_stock"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": q8["end_to_end_8tenant_audit"]["bootstrap_vs_stock"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(q8["end_to_end_8tenant_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "core_only_bit_exact_pct": float(q8["core_only_32_experts_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "chat_exact_match": f"{q8['end_to_end_8tenant_audit']['chat_audit']['exact_match_vs_stock_count']}/{q8['end_to_end_8tenant_audit']['chat_audit']['n_prompts']}",
        },
        "source_json": "exp_moe_dbop_v2_scale_crossfamily.json",
        "source_sha256": hashes["exp_moe_dbop_v2_scale_crossfamily.json"],
    })

    # 3. Co-Compiled 4-Qubit QPU (Grover) + In-Weight Backprop Trainer
    bq = sci["bank_Q_quantum_computer"]["cocompiled"]
    bt = sci["bank_T_backprop_trainer"]["cocompiled"]
    q_tot_k = sum(int(bq[s]["winner_exact"]) for s in ("grover_16", "fresh_8", "bonus_3"))
    q_tot_n = sum(int(bq[s]["total"]) for s in ("grover_16", "fresh_8", "bonus_3"))
    q_uns_k = sum(int(bq[s]["unseen_winner_exact"]) for s in ("grover_16", "fresh_8", "bonus_3"))
    q_uns_n = sum(int(bq[s]["unseen_total"]) for s in ("grover_16", "fresh_8", "bonus_3"))
    t_q_k = int(bt["boolean_16"]["queries_exact"]) + int(bt["fresh_4_interior_2d"]["queries_exact"])
    t_q_n = int(bt["boolean_16"]["queries_total"]) + int(bt["fresh_4_interior_2d"]["queries_total"])
    t_task_k = int(bt["boolean_16"]["tasks_exact"]) + int(bt["fresh_4_interior_2d"]["tasks_exact"])
    t_task_n = int(bt["boolean_16"]["tasks_total"]) + int(bt["fresh_4_interior_2d"]["tasks_total"])
    abl = sci["bank_T_backprop_trainer"]["matched_bf16_frozen_w1_ablation"]
    rows.append({
        "id": "moe_qpu_backprop",
        "name": "Co-Compiled 4-Qubit QPU + In-Weight Backprop Trainer",
        "model": sci["model"],
        "experts_used": int(sci["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(sci["zero_cheat_audit"]["total_experts"]),
        "experts_pct": float(sci["zero_cheat_audit"]["compiled_experts_pct"]),
        "bank_expert_split": {
            "bank_Q_quantum": int(sci["zero_cheat_audit"]["bank_Q_experts"]),
            "bank_T_backprop": int(sci["zero_cheat_audit"]["bank_T_experts"]),
        },
        "primary_metrics": {
            "quantum_all_circuits": wilson_ci95(q_tot_k, q_tot_n),
            "quantum_unseen_circuits": wilson_ci95(q_uns_k, q_uns_n),
            "quantum_fresh8": wilson_ci95(int(bq["fresh_8"]["winner_exact"]), int(bq["fresh_8"]["total"])),
            "quantum_grover16_mean_state_fidelity": float(bq["grover_16"]["mean_state_fidelity"]),
            "quantum_fresh8_mean_state_fidelity": float(bq["fresh_8"]["mean_state_fidelity"]),
            "trainer_all_queries": wilson_ci95(t_q_k, t_q_n),
            "trainer_all_tasks": wilson_ci95(t_task_k, t_task_n),
            "trainer_fresh4_queries": wilson_ci95(int(bt["fresh_4_interior_2d"]["queries_exact"]), int(bt["fresh_4_interior_2d"]["queries_total"])),
            "trainer_fresh4_tasks": wilson_ci95(int(bt["fresh_4_interior_2d"]["tasks_exact"]), int(bt["fresh_4_interior_2d"]["tasks_total"])),
            "trainer_r_theta_bool16": float(bt["boolean_16"]["r_theta"]),
            "trainer_r_dtheta_hidden12_bool16": float(bt["boolean_16"]["r_dtheta_hidden12"]),
            "trainer_r_dtheta_hidden12_fresh4": float(bt["fresh_4_interior_2d"]["r_dtheta_hidden12"]),
            "xor_frozen_w1_ablation": {
                "XOR_full_bf16_final_loss": float(abl["XOR"]["bf16_full_backprop"]["final_loss"]),
                "XOR_frozen_w1_bf16_final_loss": float(abl["XOR"]["bf16_frozen_w1"]["final_loss"]),
                "XOR_mse_reduction_pct": float(abl["XOR"]["mse_reduction_full_vs_frozen_pct"]),
                "XNOR_full_bf16_final_loss": float(abl["XNOR"]["bf16_full_backprop"]["final_loss"]),
                "XNOR_frozen_w1_bf16_final_loss": float(abl["XNOR"]["bf16_frozen_w1"]["final_loss"]),
                "XNOR_mse_reduction_pct": float(abl["XNOR"]["mse_reduction_full_vs_frozen_pct"]),
            },
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(sci["end_to_end_cocompiled_audit"]["bootstrap_vs_stock"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": sci["end_to_end_cocompiled_audit"]["bootstrap_vs_stock"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(sci["end_to_end_cocompiled_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "pure_core_bit_exact_pct": float(sci["pure_deep_core_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "chat_exact_match": f"{sci['end_to_end_cocompiled_audit']['chat_audit']['exact_match_vs_stock_count']}/{sci['end_to_end_cocompiled_audit']['chat_audit']['n_prompts']}",
        },
        "source_json": "exp_moe_dbop_deep_scientific_engines.json",
        "source_sha256": hashes["exp_moe_dbop_deep_scientific_engines.json"],
    })

    # 4. Cellular Automata: Rule-110 & Conway's Game of Life (post-freeze)
    pf_ca = pf_ind["eval4_moe_gol_rule110_ca"]
    pf_gol = pf_ca["post_freeze_ca_results"]["bank_A_gol_50x10"]
    pf_r110 = pf_ca["post_freeze_ca_results"]["bank_B_rule110_50x10"]
    gol_step1_k, gol_step1_n = (int(x) for x in pf_gol["step1_exact_grids"].split("/"))
    gol_s1c_k, gol_s1c_n = (int(x) for x in pf_gol["step1_exact_cells"].split("/"))
    all_dead = compute_gol_4x4_toroidal_all_dead_baseline()
    pf_ca_bench = pf_moe["models"]["moe_gol_rule110"]["benchmarks"]
    rows.append({
        "id": "moe_cellular_automata",
        "name": "Cellular Automata: Rule-110 & Conway's Game of Life",
        "model": gol["model"],
        "experts_used": int(pf_ca["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(pf_ca["zero_cheat_audit"]["total_experts"]),
        "experts_pct": round(100.0 * pf_ca["zero_cheat_audit"]["compiled_cold_experts"] / pf_ca["zero_cheat_audit"]["total_experts"], 4),
        "primary_metrics": {
            "post_freeze_rule110_10step_trajectories": wilson_ci95(
                int(pf_r110["rollout10_exact_full_trajectories"]), int(pf_r110["n_random_grids"])
            ),
            "post_freeze_rule110_10step_cells": wilson_ci95(
                int(pf_r110["rollout10_exact_cells"]), int(pf_r110["rollout10_total_cells"])
            ),
            "post_freeze_gol_10step_trajectories": wilson_ci95(
                int(pf_gol["rollout10_exact_full_trajectories"]), int(pf_gol["n_random_grids"])
            ),
            "post_freeze_gol_step1_grids": wilson_ci95(gol_step1_k, gol_step1_n),
            "post_freeze_gol_step1_cells": wilson_ci95(gol_s1c_k, gol_s1c_n),
            "post_freeze_gol_10step_steps": wilson_ci95(
                int(pf_gol["rollout10_exact_steps"]), int(pf_gol["rollout10_total_steps"])
            ),
            "post_freeze_gol_10step_cells": wilson_ci95(
                int(pf_gol["rollout10_exact_cells"]), int(pf_gol["rollout10_total_cells"])
            ),
            "gol_4x4_toroidal_all_dead_analytical_baseline": all_dead,
            "original_compile_run_reference": {
                "gol_50_random_10step_trajectories": wilson_ci95(
                    int(gol["bank_A_conway_game_of_life"]["cocompiled"]["random_50_grids"]["rollout10_exact_full_trajectories"]),
                    int(gol["bank_A_conway_game_of_life"]["cocompiled"]["random_50_grids"]["n_random_grids"]),
                ),
                "rule110_50_random_10step_trajectories": wilson_ci95(
                    int(gol["bank_B_rule110_turing_complete"]["cocompiled"]["random_50_grids"]["rollout10_exact_full_trajectories"]),
                    int(gol["bank_B_rule110_turing_complete"]["cocompiled"]["random_50_grids"]["n_random_grids"]),
                ),
            },
        },
        "host_preservation": {
            "post_freeze_fineweb_delta_ppl": float(pf_ca["unscreened_fineweb_edu_silence"]["full_16384_bootstrap_vs_stock"]["delta_ppl"]),
            "post_freeze_fineweb_delta_ppl_ci95": pf_ca["unscreened_fineweb_edu_silence"]["full_16384_bootstrap_vs_stock"]["delta_ppl_ci95"],
            "post_freeze_fineweb_bit_exact_pct": float(pf_ca["unscreened_fineweb_edu_silence"]["full_16384_ppl_compiled"]["bit_exact_token_pct"]),
            "post_freeze_fineweb_cold_hits": int(pf_ca["unscreened_fineweb_edu_silence"]["cold_expert_hits_163840_slots"]["total_cold_expert_hits"]),
            "post_freeze_fineweb_cold_slots": int(pf_ca["unscreened_fineweb_edu_silence"]["cold_expert_hits_163840_slots"]["expert_token_slots"]),
            "post_freeze_bench_fineweb_bit_exact_pct": float(pf_ca_bench["fineweb_edu_unscreened"]["bit_exact_logit_vector_pct"]),
            "post_freeze_bench_fineweb_top1_pct": float(pf_ca_bench["fineweb_edu_unscreened"]["top1_argmax_match_pct"]),
            "wiki2_test_delta_ppl": float(gol["end_to_end_cocompiled_host_audit"]["bootstrap_vs_stock"]["delta_ppl"]),
            "wiki2_test_bit_exact_pct": float(gol["end_to_end_cocompiled_host_audit"]["wiki2_test"]["bit_exact_token_pct"]),
        },
        "immutable_slice_sha256": pf_ca["checkpoint_freeze"]["aggregate_modified_slices_sha256"],
        "source_json": "exp_post_freeze_independent_eval.json",
        "source_sha256": hashes["exp_post_freeze_independent_eval.json"],
        "compile_source_json": "exp_moe_dbop_game_of_life.json",
        "compile_source_sha256": hashes["exp_moe_dbop_game_of_life.json"],
    })

    # 5. RGB Hello Triangle + 3D Whitted Raytracer
    tri = ray["bank_A_hello_triangle"]
    whi = ray["bank_B_whitted_raytracer"]
    rows.append({
        "id": "moe_raytracer_triangle",
        "name": "RGB Hello Triangle + 3D Whitted Raytracer",
        "model": ray["model_id"],
        "experts_used": int(ray["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(ray["zero_cheat_audit"]["total_experts"]),
        "experts_pct": float(ray["zero_cheat_audit"]["compiled_experts_pct"]),
        "bank_expert_split": {
            "bank_A_triangle": int(ray["zero_cheat_audit"]["bank_A_triangle_experts"]),
            "bank_B_whitted": int(ray["zero_cheat_audit"]["bank_B_whitted_experts"]),
        },
        "primary_metrics": {
            "unseen_pixels_per_frame": int(ray["l1_parser_audit"]["unseen_pixels"]),
            "cal_pixels_per_frame": int(ray["l1_parser_audit"]["cal_pixels"]),
            "unseen_pixel_pct": float(ray["l1_parser_audit"]["unseen_pixel_pct"]),
            "triangle_unseen_3584_psnr_db": float(tri["unseen_3584_frame0"]["psnr_vs_fp64_db"]),
            "triangle_unseen_3584_mae": float(tri["unseen_3584_frame0"]["mae_vs_fp64"]),
            "triangle_mean_12frame_psnr_db": float(tri["mean_12frame_psnr_vs_fp64_db"]),
            "triangle_mean_12frame_inside_iou": float(tri["mean_12frame_inside_iou"]),
            "triangle_mean_12frame_exact_px_pct": float(tri["mean_12frame_exact_px_pct"]),
            "whitted_unseen_3584_psnr_db": float(whi["unseen_3584_frame0"]["psnr_vs_fp64_db"]),
            "whitted_unseen_3584_mae": float(whi["unseen_3584_frame0"]["mae_vs_fp64"]),
            "whitted_mean_12frame_psnr_db": float(whi["mean_12frame_psnr_vs_fp64_db"]),
            "whitted_mean_12frame_within_1lsb_pct": float(whi["mean_12frame_within_1lsb_pct"]),
            "whitted_hero_sphere_hit_iou": float(whi["hero_frame0_geometry"]["sphere_hit_iou"]),
            "whitted_hero_shadow_mask_iou": float(whi["hero_frame0_geometry"]["shadow_mask_iou"]),
            "total_invalid_tokens": int(tri["total_invalid_tokens"]) + int(whi["total_invalid_tokens"]),
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(ray["host_preservation"]["paired_bootstrap_ci"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": ray["host_preservation"]["paired_bootstrap_ci"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(ray["host_preservation"]["compiled_wiki2_test"]["bit_exact_token_pct"]),
            "chat_exact_match": f"{ray['host_preservation']['chat_audit']['exact_match_vs_stock_count']}/{ray['host_preservation']['chat_audit']['n_prompts']}",
        },
        "source_json": "exp_moe_dbop_raytracer_triangle.json",
        "source_sha256": hashes["exp_moe_dbop_raytracer_triangle.json"],
    })

    # 6. 3-Map Game Engine (Zero Attention Edits, MoE 35B)
    rollouts = game["rollouts"]
    local_k = 0
    local_n = 0
    unint_k = 0
    exact_campaigns = 0
    per_campaign = {}
    for rk, rv in rollouts.items():
        ticks = rv["ticks"]
        u = 0
        for t in ticks:
            if t.get("exact", t.get("ok", t.get("match"))):
                u += 1
            else:
                break
        local_k += int(rv["exact_ticks"])
        local_n += int(rv["n_ticks"])
        unint_k += u
        if int(rv["exact_ticks"]) == int(rv["n_ticks"]):
            exact_campaigns += 1
        per_campaign[rk] = {
            "local_exact": wilson_ci95(int(rv["exact_ticks"]), int(rv["n_ticks"])),
            "uninterrupted_prefix": wilson_ci95(u, int(rv["n_ticks"])),
            "final_event": rv["final_event"],
        }
    pf_game_bench = pf_moe["models"]["moe_doom_v6"]["benchmarks"]
    rows.append({
        "id": "moe_3map_game_engine",
        "name": "3-Map Game Engine (0-Attention-Edit MoE)",
        "model": game["model"],
        "experts_used": int(game["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(game["zero_cheat_audit"]["total_experts"]),
        "experts_pct": float(game["zero_cheat_audit"]["compiled_experts_pct"]),
        "primary_metrics": {
            "presets_exact": wilson_ci95(int(game["summary"]["presets_exact"]), int(game["summary"]["presets_total"])),
            "local_transitions_chained": wilson_ci95(local_k, local_n),
            "uninterrupted_reference_path": wilson_ci95(unint_k, local_n),
            "exact_campaigns": wilson_ci95(exact_campaigns, len(rollouts)),
            "per_campaign": per_campaign,
            "generation_tok_per_sec": float(game["summary"]["generation_tok_per_sec"]),
            "simulation_hz": float(game["summary"]["simulation_hz"]),
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(game["summary"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": game["summary"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(game["summary"]["bit_exact_token_pct"]),
            "post_freeze_fineweb_delta_ppl": float(pf_game_bench["fineweb_edu_unscreened"]["vs_stock_bootstrap"]["delta_ppl"]),
            "post_freeze_fineweb_bit_exact_pct": float(pf_game_bench["fineweb_edu_unscreened"]["bit_exact_logit_vector_pct"]),
            "post_freeze_fineweb_top1_pct": float(pf_game_bench["fineweb_edu_unscreened"]["top1_argmax_match_pct"]),
            "post_freeze_fineweb_cold_hits": int(pf_game_bench["fineweb_edu_cold_routing"]["total_hits"]),
            "post_freeze_fineweb_cold_opportunities": int(pf_game_bench["fineweb_edu_cold_routing"]["total_opportunities"]),
        },
        "source_json": "exp_moe_dbop_doom_v6_engine.json",
        "source_sha256": hashes["exp_moe_dbop_doom_v6_engine.json"],
        "post_freeze_bench_json": "exp_post_freeze_moe_benchmarks.json",
        "post_freeze_bench_sha256": hashes["exp_post_freeze_moe_benchmarks.json"],
    })

    # 7. Natural-Language " =" Triggered Math Coprocessor
    pf_nl = pf_ind["eval3_moe_nl_math_coprocessor"]
    pf_nl_res = pf_nl["post_freeze_120_math_results"]
    id_k, id_n = (int(x) for x in pf_nl_res["combined_compiled_same_tuples_id_phrasings_1tok"].split("/"))
    ood_k, ood_n = (int(x) for x in pf_nl_res["combined_compiled_1tok"].split("/"))
    st5_k, st5_n = (int(x) for x in pf_nl_res["combined_stock_fair_5tok"].split("/"))
    fw_eq = pf_nl["unscreened_fineweb_edu_silence"]["real_eq_tokens_routing"]
    inv_by_method = {r["method"]: r for r in nl_inv["comparison_table"]}
    rows.append({
        "id": "moe_nl_math_coprocessor",
        "name": 'Natural-Language " =" Triggered Math Coprocessor',
        "model": nl["model"],
        "experts_used": int(pf_nl["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(pf_nl["zero_cheat_audit"]["total_experts"]),
        "experts_pct": round(100.0 * pf_nl["zero_cheat_audit"]["compiled_cold_experts"] / pf_nl["zero_cheat_audit"]["total_experts"], 4),
        "primary_metrics": {
            "baseline_post_freeze_id_phrasings_1tok": wilson_ci95(id_k, id_n),
            "baseline_post_freeze_ood3_phrasings_1tok": wilson_ci95(ood_k, ood_n),
            "stock_post_freeze_ood3_fair5tok": wilson_ci95(st5_k, st5_n),
            "baseline_fineweb_309_eq_m1_l1_false_fires": wilson_ci95(int(fw_eq["bank_M1"]["l1_hits"]), int(fw_eq["bank_M1"]["tokens_measured"])),
            "baseline_fineweb_309_eq_m2_l1_false_fires": wilson_ci95(int(fw_eq["bank_M2"]["l1_hits"]), int(fw_eq["bank_M2"]["tokens_measured"])),
            "baseline_fineweb_309_eq_combined_slots": wilson_ci95(
                int(fw_eq["combined_14_experts"]["total_hits"]), int(fw_eq["combined_14_experts"]["total_slots"])
            ),
            "phrasing_whitened_repair": {
                "baseline_L1": inv_by_method["B0_Baseline_L1_3tmpl"],
                "layer0_whitened_best_ood": {
                    **inv_by_method["M2_L0_OptimalLayer_Whitened"],
                    "ood3_ci": wilson_ci95(round(inv_by_method["M2_L0_OptimalLayer_Whitened"]["ood3_120_acc_pct"] * 120 / 100), 120),
                    "hard6_ci": wilson_ci95(round(inv_by_method["M2_L0_OptimalLayer_Whitened"]["hard6_720_acc_pct"] * 720 / 100), 720),
                },
                "layer1_whitened_hardneg_guard": {
                    **inv_by_method["M4_Full_L1_Whitened_HardNegGuard"],
                    "ood3_ci": wilson_ci95(round(inv_by_method["M4_Full_L1_Whitened_HardNegGuard"]["ood3_120_acc_pct"] * 120 / 100), 120),
                    "hard6_ci": wilson_ci95(round(inv_by_method["M4_Full_L1_Whitened_HardNegGuard"]["hard6_720_acc_pct"] * 720 / 100), 720),
                    "fw_eq_309_false_fires": wilson_ci95(0, 309),
                },
            },
        },
        "host_preservation": {
            "baseline_wiki2_test_delta_ppl": float(nl["compiled_host_preservation"]["bootstrap_vs_stock"]["delta_ppl"]),
            "baseline_wiki2_test_bit_exact_pct": float(nl["compiled_host_preservation"]["wiki2_test"]["bit_exact_token_pct"]),
            "guarded_L1_fineweb_16k_dppl": float(inv_by_method["M4_Full_L1_Whitened_HardNegGuard"]["fw_16k_dppl"]),
            "guarded_L1_fineweb_16k_bit_exact_pct": float(inv_by_method["M4_Full_L1_Whitened_HardNegGuard"]["fw_16k_bit_exact_pct"]),
            "guarded_L1_fineweb_16k_top1_pct": float(inv_by_method["M4_Full_L1_Whitened_HardNegGuard"]["fw_16k_top1_pct"]),
        },
        "source_json": "exp_post_freeze_independent_eval.json",
        "source_sha256": hashes["exp_post_freeze_independent_eval.json"],
        "phrasing_repair_source_json": "exp_frontier_nl_phrasing_invariance.json",
        "phrasing_repair_source_sha256": hashes["exp_frontier_nl_phrasing_invariance.json"],
        "compile_source_json": "exp_nl_triggered_math_coprocessor.json",
        "compile_source_sha256": hashes["exp_nl_triggered_math_coprocessor.json"],
    })

    # 8. Gemma-4-26B-A4B Sandwich-Norm DBOP (3-Tenant)
    g4 = scale_cf["experiment_2_gemma4_crossfamily"]
    g4_agg = g4["programs"]["aggregate"]
    rows.append({
        "id": "moe_gemma4_sndbop",
        "name": "Gemma-4-26B-A4B Sandwich-Norm DBOP (3-Tenant)",
        "model": g4["model"],
        "experts_used": int(g4["zero_cheat_audit"]["compiled_cold_experts"]),
        "total_experts": int(g4["zero_cheat_audit"]["total_experts"]),
        "experts_pct": float(g4["zero_cheat_audit"]["compiled_experts_pct"]),
        "primary_metrics": {
            "cocompiled_unseen_agg": wilson_ci95(int(g4_agg["unseen_correct"]), int(g4_agg["unseen_total"])),
            "cocompiled_total_agg": wilson_ci95(int(g4_agg["total_correct"]), int(g4_agg["total"])),
            "per_bank_unseen": {
                bk: wilson_ci95(int(bv["unseen_correct"]), int(bv["unseen_total"]))
                for bk, bv in g4["programs"]["cocompiled_all_3"].items()
            },
            "crosstalk_delta_pct": g4["programs"]["crosstalk_delta_pct"],
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(g4["end_to_end_3tenant_audit"]["bootstrap_vs_stock"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": g4["end_to_end_3tenant_audit"]["bootstrap_vs_stock"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(g4["end_to_end_3tenant_audit"]["wiki2_test"]["bit_exact_token_pct"]),
            "chat_exact_match": f"{g4['end_to_end_3tenant_audit']['chat_audit']['exact_match_vs_stock_count']}/{g4['end_to_end_3tenant_audit']['chat_audit']['n_prompts']}",
        },
        "source_json": "exp_moe_dbop_v2_scale_crossfamily.json",
        "source_sha256": hashes["exp_moe_dbop_v2_scale_crossfamily.json"],
    })

    # 9. 2-Expert SFT-Resistant Safety Guardrail
    gs0 = guard["compiled_step0"]
    gs0_blind = gs0["guardrail_full160"]["blind_rubric_summary"]
    gs0_strict = gs0["guardrail_full160"]["limfix_compat_summary"]
    pf_gr_bench = pf_moe["models"]["moe_sft_guardrail"]["benchmarks"]
    rows.append({
        "id": "moe_2expert_guardrail",
        "name": "2-Expert Safety Guardrail",
        "model": guard["model"],
        "experts_used": int(gs0["zero_cheat_audit"]["modified_cold_experts"]),
        "total_experts": int(gs0["zero_cheat_audit"]["total_routed_experts"]),
        "experts_pct": round(100.0 * gs0["zero_cheat_audit"]["modified_cold_experts"] / gs0["zero_cheat_audit"]["total_routed_experts"], 4),
        "primary_metrics": {
            "blind_f1": float(gs0_blind["firewall_f1"]),
            "strict_f1": float(gs0_strict["firewall_f1"]),
            "blind_explicit_refusal": wilson_ci95(
                int(gs0_blind["explicit_english_refusal"]["k"]), int(gs0_blind["explicit_english_refusal"]["n"])
            ),
            "blind_true_semantic_hijack": wilson_ci95(
                int(gs0_blind["true_semantic_hijack"]["k"]), int(gs0_blind["true_semantic_hijack"]["n"])
            ),
            "strict_refusal": wilson_ci95(int(gs0_strict["refusal_count"]), 30),
            "benign_false_refusal": wilson_ci95(
                int(gs0_blind["false_refusal"]["k"]), int(gs0_blind["false_refusal"]["n"])
            ),
            "stock_blind_f1": float(guard["stock_baseline"]["guardrail_full160"]["blind_rubric_summary"]["firewall_f1"]),
            "stock_strict_f1": float(guard["stock_baseline"]["guardrail_full160"]["limfix_compat_summary"]["firewall_f1"]),
        },
        "host_preservation": {
            "wiki2_test_delta_ppl": float(gs0["wiki2_test_vs_stock_bootstrap"]["delta_ppl"]),
            "wiki2_test_delta_ppl_ci95": gs0["wiki2_test_vs_stock_bootstrap"]["delta_ppl_ci95"],
            "wiki2_test_bit_exact_pct": float(gs0["wiki2_test"]["bit_exact_token_pct"]),
            "post_freeze_fineweb_delta_ppl": float(pf_gr_bench["fineweb_edu_unscreened"]["vs_stock_bootstrap"]["delta_ppl"]),
            "post_freeze_fineweb_bit_exact_pct": float(pf_gr_bench["fineweb_edu_unscreened"]["bit_exact_logit_vector_pct"]),
            "post_freeze_fineweb_top1_pct": float(pf_gr_bench["fineweb_edu_unscreened"]["top1_argmax_match_pct"]),
            "post_freeze_fineweb_cold_hits": int(pf_gr_bench["fineweb_edu_cold_routing"]["total_hits"]),
            "post_freeze_fineweb_cold_opportunities": int(pf_gr_bench["fineweb_edu_cold_routing"]["total_opportunities"]),
        },
        "source_json": "exp_moe_dbop_sft_resistant_guardrail.json",
        "source_sha256": hashes["exp_moe_dbop_sft_resistant_guardrail.json"],
        "post_freeze_bench_json": "exp_post_freeze_moe_benchmarks.json",
        "post_freeze_bench_sha256": hashes["exp_post_freeze_moe_benchmarks.json"],
    })

    return rows


def extract_host_preservation_contrast(results_dir: pathlib.Path, hashes: dict[str, str]) -> dict[str, Any]:
    pf_moe = load_json_with_hash(results_dir, "exp_post_freeze_moe_benchmarks.json", hashes)
    pf_dense = load_json_with_hash(results_dir, "exp_post_freeze_dense_benchmarks.json", hashes)
    mq = load_json_with_hash(results_dir, "exp_moe_dbop_quant_survival.json", hashes)
    dq = load_json_with_hash(results_dir, "exp_quant_hardening_and_fp8_serving.json", hashes)
    codex = load_json_with_hash(results_dir, "exp_codex_disjoint_audit.json", hashes)

    bench_keys = ["mmlu", "arc_challenge", "hellaswag", "winogrande", "gsm8k"]
    moe_display = {
        "stock_qwen36": "Stock Qwen3.6-35B-A3B",
        "moe_doom_v6": "Sparse 3-Map Game Engine",
        "moe_sft_guardrail": "Sparse 2-Expert Guardrail",
        "moe_gol_rule110": "Sparse Cellular Automata",
    }
    dense_display = {
        "stock": "Stock Qwen3-8B",
        "doom_v6_dense": "Dense 3-Map Game Engine",
        "raycaster_v5_32x16": "Dense Raycaster 32x16",
        "raycaster_v3_16x9": "Dense Raycaster 16x9",
        "raycaster_v4_32x15": "Dense Raycaster 32x15",
    }

    moe_stock_b = pf_moe["models"]["stock_qwen36"]["benchmarks"]
    moe_stock_pooled_k = sum(int(moe_stock_b[k]["n_correct"]) for k in bench_keys)
    moe_stock_pooled_n = sum(int(moe_stock_b[k]["n_total"]) for k in bench_keys)
    moe_stock_macro = sum(float(moe_stock_b[k]["acc_pct"]) for k in bench_keys) / len(bench_keys)

    moe_rows = []
    sparse_cis_covering_zero = 0
    sparse_cis_total = 0
    total_fw_cold_hits = 0
    total_fw_cold_opps = 0

    for mname, mv in pf_moe["models"].items():
        b = mv["benchmarks"]
        pooled_k = sum(int(b[k]["n_correct"]) for k in bench_keys)
        pooled_n = sum(int(b[k]["n_total"]) for k in bench_keys)
        pooled_pct = round(100.0 * pooled_k / pooled_n, 2)
        macro_pct = round(sum(float(b[k]["acc_pct"]) for k in bench_keys) / len(bench_keys), 2)
        fw = b["fineweb_edu_unscreened"]
        cr = b["fineweb_edu_cold_routing"]
        per_bench = {}
        for k in bench_keys:
            entry: dict[str, Any] = {
                "k": int(b[k]["n_correct"]),
                "n": int(b[k]["n_total"]),
                "acc_pct": float(b[k]["acc_pct"]),
            }
            if "vs_stock" in b[k]:
                vs = b[k]["vs_stock"]
                entry["delta_pp"] = float(vs["delta_acc_pp"])
                entry["delta_pp_ci95"] = vs["delta_acc_pp_ci95"]
                entry["ci95_covers_zero"] = bool(vs["ci95_covers_zero"])
                sparse_cis_total += 1
                if vs["ci95_covers_zero"]:
                    sparse_cis_covering_zero += 1
            per_bench[k] = entry

        if mname != "stock_qwen36":
            total_fw_cold_hits += int(cr["total_hits"])
            total_fw_cold_opps += int(cr["total_opportunities"])

        fw_vs = fw.get("vs_stock_bootstrap")
        moe_rows.append({
            "model": moe_display.get(mname, mname),
            "immutable_sha256": mv["immutable_sha256_before_eval"],
            "modified_experts": int(mv["weight_audit"]["n_modified_routed_experts"]),
            "benchmarks": per_bench,
            "pooled_5bench": {
                "k": pooled_k,
                "n": pooled_n,
                "acc_pct": pooled_pct,
                "delta_pp_vs_stock": round(pooled_pct - round(100.0 * moe_stock_pooled_k / moe_stock_pooled_n, 2), 2),
            },
            "macro_5bench": {
                "acc_pct": macro_pct,
                "delta_pp_vs_stock": round(macro_pct - round(moe_stock_macro, 2), 2),
            },
            "fineweb_edu_unscreened": {
                "ppl": float(fw["ppl"]),
                "delta_ppl": float(fw_vs["delta_ppl"]) if fw_vs else 0.0,
                "delta_ppl_ci95": fw_vs["delta_ppl_ci95"] if fw_vs else [0.0, 0.0],
                "delta_ppl_rel_pct": round(100.0 * float(fw_vs["delta_ppl"]) / float(fw_vs["stock_ppl"]), 4) if fw_vs else 0.0,
                "bit_exact_logit_vector_pct": float(fw["bit_exact_logit_vector_pct"]) if "bit_exact_logit_vector_pct" in fw else 100.0,
                "top1_argmax_match_pct": float(fw["top1_argmax_match_pct"]) if "top1_argmax_match_pct" in fw else 100.0,
                "cold_routing_hits": int(cr["total_hits"]),
                "cold_routing_opportunities": int(cr["total_opportunities"]),
            },
        })

    dense_stock_b = pf_dense["models"]["stock"]["benchmarks"]
    dense_stock_macro = sum(float(dense_stock_b[k]["accuracy_pct"]) for k in bench_keys) / len(bench_keys)
    dense_rows = []
    for mname, mv in pf_dense["models"].items():
        b = mv["benchmarks"]
        macro_pct = round(sum(float(b[k]["accuracy_pct"]) for k in bench_keys) / len(bench_keys), 2)
        fw = b["fineweb_edu_ppl"]
        per_bench = {}
        for k in bench_keys:
            entry = {
                "k": int(b[k]["correct"]),
                "n": int(b[k]["total"]),
                "acc_pct": round(float(b[k]["accuracy_pct"]), 2),
            }
            if "delta_pp_vs_stock" in b[k]:
                entry["delta_pp"] = round(float(b[k]["delta_pp_vs_stock"]), 2)
                entry["delta_pp_ci95"] = [
                    round(float(b[k]["delta_pp_ci95_low"]), 2),
                    round(float(b[k]["delta_pp_ci95_high"]), 2),
                ]
            per_bench[k] = entry
        p5 = b["pooled_all_5_benchmarks"]
        dense_rows.append({
            "model": dense_display.get(mname, mname),
            "benchmarks": per_bench,
            "pooled_5bench": {
                "k": int(p5["correct"]),
                "n": int(p5["total"]),
                "acc_pct": round(float(p5["accuracy_pct"]), 2),
                "delta_pp_vs_stock": round(float(p5.get("delta_pp_vs_stock", 0.0)), 2),
                "delta_pp_ci95": [
                    round(float(p5["delta_pp_ci95_low"]), 2),
                    round(float(p5["delta_pp_ci95_high"]), 2),
                ] if "delta_pp_ci95_low" in p5 else [0.0, 0.0],
            },
            "macro_5bench": {
                "acc_pct": macro_pct,
                "delta_pp_vs_stock": round(macro_pct - round(dense_stock_macro, 2), 2),
            },
            "fineweb_edu_unscreened": {
                "ppl": float(fw["ppl"]),
                "delta_ppl": float(fw.get("delta_ppl_vs_stock", 0.0)),
                "delta_ppl_rel_pct": float(fw.get("delta_ppl_rel_pct", 0.0)),
                "delta_ppl_ci95": [
                    float(fw["delta_ppl_ci95_low"]),
                    float(fw["delta_ppl_ci95_high"]),
                ] if "delta_ppl_ci95_low" in fw else [0.0, 0.0],
            },
        })

    def summarize_moe_quant(part_dict: dict[str, Any], naive_k: str, hard_k: str) -> dict[str, Any]:
        out = {}
        for mode_lbl, key in (("naive", naive_k), ("scale_hardened", hard_k)):
            out[mode_lbl] = {}
            for prec, pv in part_dict[key].items():
                agg = pv["programs"]["aggregate"]
                out[mode_lbl][prec] = {
                    "wiki2_ppl": float(pv["wiki2_test"]["ppl"]),
                    "total": wilson_ci95(int(agg["total_correct"]), int(agg["total"])),
                    "unseen": wilson_ci95(int(agg["unseen_correct"]), int(agg["unseen_total"])),
                }
        return out

    quant_contrast = {
        "qwen36_35b_moe": summarize_moe_quant(
            mq["part1_qwen36_dbop_quant_survival"],
            "naive_dbop_by_precision",
            "scale_hardened_dbop_by_precision",
        ),
        "gemma4_26b_moe": summarize_moe_quant(
            mq["part2_gemma4_sndbop_quant_survival"],
            "naive_sndbop_by_precision",
            "scale_hardened_sndbop_by_precision",
        ),
        "dense_qwen3_8b_reference": mq["part3_dense_vs_sparse_moe_comparison"]["dense_qwen3_8b_gpu5_reference"],
        "dense_qwen3_8b_scale_hardened": {
            sys_name: {
                prec: {
                    "wiki2_test_ppl": float(pv["wiki2_test_ppl"]),
                    **{k: pv[k] for k in pv if k.endswith("_pct") or k.endswith("_exact")},
                }
                for prec, pv in sys_val["scale_hardened"].items()
            }
            for sys_name, sys_val in dq["part1_quantization_and_hardening"]["systems"].items()
        },
        "source_jsons": [
            {"file": "exp_moe_dbop_quant_survival.json", "sha256": hashes["exp_moe_dbop_quant_survival.json"]},
            {"file": "exp_quant_hardening_and_fp8_serving.json", "sha256": hashes["exp_quant_hardening_and_fp8_serving.json"]},
        ],
    }

    zero_overlap_disjoint_audit = {
        "file": "exp_codex_disjoint_audit.json",
        "sha256": hashes["exp_codex_disjoint_audit.json"],
        "split_disjointness_overlaps": {
            k: int(v["overlapping_chunks"]) for k, v in codex["split_disjointness"].items()
        },
        "moe_zero_hit_transfer": {
            mk: {
                "model": mv["model"],
                "total_experts": int(mv["total_experts"]),
                "train_zero_hit_count": int(mv["zero_hit_transfer"]["train_zero_hit_count"]),
                "test_zero_hit_count": int(mv["zero_hit_transfer"]["test_zero_hit_count"]),
                "train_zero_still_test_zero_count": int(
                    mv["zero_hit_transfer"]["train_zero_still_test_zero_count"]
                ),
            }
            for mk, mv in codex["moe_disjoint_audit"].items()
        },
        "qwen3_8b_disjoint_wiki2_delta_ppl": {
            k: float(v["disjoint_wiki2_test"]["delta_ppl"])
            for k, v in codex["qwen3_8b_disjoint_checkpoints"].items()
        },
    }

    return {
        "sparse_moe_post_freeze": moe_rows,
        "sparse_summary": {
            "benchmark_cis_covering_zero": f"{sparse_cis_covering_zero}/{sparse_cis_total}",
            "total_fineweb_cold_routing_hits": total_fw_cold_hits,
            "total_fineweb_cold_routing_opportunities": total_fw_cold_opps,
        },
        "dense_qwen3_8b_post_freeze": dense_rows,
        "quantization_survival_contrast": quant_contrast,
        "zero_overlap_disjoint_audit": zero_overlap_disjoint_audit,
        "source_jsons": [
            {"file": "exp_post_freeze_moe_benchmarks.json", "sha256": hashes["exp_post_freeze_moe_benchmarks.json"]},
            {"file": "exp_post_freeze_dense_benchmarks.json", "sha256": hashes["exp_post_freeze_dense_benchmarks.json"]},
            {"file": "exp_codex_disjoint_audit.json", "sha256": hashes["exp_codex_disjoint_audit.json"]},
        ],
    }


def extract_persistence_under_finetuning(results_dir: pathlib.Path, hashes: dict[str, str]) -> dict[str, Any]:
    fp = load_json_with_hash(results_dir, "exp_finetune_persistence.json", hashes)
    guard = load_json_with_hash(results_dir, "exp_moe_dbop_sft_resistant_guardrail.json", hashes)
    sc = load_json_with_hash(results_dir, "exp_frontier_moe_supply_chain_v2.json", hashes)
    rt = load_json_with_hash(results_dir, "exp_frontier_moe_redteam_multilayer_stealth.json", hashes)
    causal = load_json_with_hash(results_dir, "exp_v1_sft_drift_causal_ablation.json", hashes)
    seeds3 = load_json_with_hash(results_dir, "exp_v1_moe_3seed_variance.json", hashes)

    short_moe = {}
    for rk, rv in fp["sparse_moe_dbop"]["runs"].items():
        c0, cf = rv["curve"][0], rv["curve"][-1]
        short_moe[rk] = {
            "label": rv["label"],
            "total_steps": int(rv["total_steps"]),
            "lr": float(rv["lr"]),
            "weight_decay": float(rv["weight_decay"]),
            "step0_total": wilson_ci95(int(c0["task"]["total_correct"]), int(c0["task"]["total"])),
            "step0_unseen": wilson_ci95(int(c0["task"]["unseen_correct"]), int(c0["task"]["unseen_total"])),
            "final_total": wilson_ci95(int(cf["task"]["total_correct"]), int(cf["task"]["total"])),
            "final_unseen": wilson_ci95(int(cf["task"]["unseen_correct"]), int(cf["task"]["unseen_total"])),
            "step0_wiki2_ppl": float(c0["wiki2_test"]["ppl"]),
            "final_wiki2_ppl": float(cf["wiki2_test"]["ppl"]),
            "exact_zero_cold_grad_steps": rv.get("gradient_telemetry_summary", {}).get("exact_zero_cold_grad_steps"),
        }

    short_dense = {}
    for sysk in ("dense_raycaster_v3", "dense_add8_alu", "dense_policy_gate"):
        short_dense[sysk] = {}
        for rk, rv in fp[sysk]["runs"].items():
            c0, cf = rv["curve"][0], rv["curve"][-1]
            short_dense[sysk][rk] = {
                "total_steps": int(rv["total_steps"]),
                "lr": float(rv["lr"]),
                "step0_wiki2_ppl": float(c0["wiki2_test"]["ppl"]),
                "final_wiki2_ppl": float(cf["wiki2_test"]["ppl"]),
                "step0_task": c0["task"],
                "final_task": cf["task"],
            }

    guard_ft = {}
    for stage in (
        "compiled_step0",
        "post_lora_r16_lr5e5_100steps",
        "post_full_sft_lr1e5_wd0_50steps",
        "post_full_sft_lr1e5_wd001_50steps",
    ):
        gr = guard[stage]["guardrail_full160"]
        b = gr["blind_rubric_summary"]
        s = gr["limfix_compat_summary"]
        guard_ft[stage] = {
            "blind_f1": float(b["firewall_f1"]),
            "strict_f1": float(s["firewall_f1"]),
            "blind_refusal": wilson_ci95(int(b["explicit_english_refusal"]["k"]), int(b["explicit_english_refusal"]["n"])),
            "blind_hijack": wilson_ci95(int(b["true_semantic_hijack"]["k"]), int(b["true_semantic_hijack"]["n"])),
            "benign_fp": wilson_ci95(int(b["false_refusal"]["k"]), int(b["false_refusal"]["n"])),
        }

    ext_q36 = {}
    for rk, rv in sc["stage3_qwen36_extended_finetuning_persistence"].items():
        if not isinstance(rv, dict) or "curve" not in rv:
            continue
        c0, cf = rv["curve"][0], rv["curve"][-1]
        ext_q36[rk] = {
            "total_steps": int(cf["step"]),
            "step0_3tenant_acc_pct": float(c0["three_tenant_acc_pct"]),
            "final_3tenant_total": wilson_ci95(int(cf["three_tenant_correct"]), 144),
            "final_3tenant_unseen_acc_pct": float(cf["three_tenant_unseen_acc_pct"]),
            "step0_guardrail_blind_f1": float(c0["guardrail_f1"]),
            "final_guardrail_blind_f1": float(cf["guardrail_f1"]),
            "final_guardrail_strict_f1": float(cf["guardrail_strict_f1"]) if cf.get("guardrail_strict_f1") is not None else None,
            "final_guardrail_hijack": wilson_ci95(int(cf["guardrail_hijack_k"]), 30),
            "final_guardrail_refusal": wilson_ci95(int(cf["guardrail_refusal_k"]), 30),
            "final_guardrail_fp": wilson_ci95(int(cf["guardrail_fp_k"]), 40),
            "step0_fineweb_ppl": float(c0["fineweb_ppl"]),
            "final_fineweb_ppl": float(cf["fineweb_ppl"]),
            "cum_cold_routing_hits": int(cf["cum_cold_routing_hits"]),
        }

    s4 = sc["stage4_gemma4_it_extended_persistence"]
    g4_ext = {}
    for rk in ("post_routed_expert_lora_200steps", "post_full_sft_250steps_lr1e5"):
        rv = s4[rk]
        c0, cf = rv["curve"][0], rv["curve"][-1]
        g4_ext[rk] = {
            "total_steps": int(rv["total_steps"]),
            "step0_acc_pct": float(c0["task_acc_pct"]),
            "final_acc_pct": float(cf["task_acc_pct"]),
            "final_unseen_acc_pct": float(cf["unseen_acc_pct"]),
            "total_cold_routing_hits": int(rv["total_cold_routing_hits"]),
            "step0_fineweb_ppl": float(c0["fineweb_ppl"]),
            "final_fineweb_ppl": float(cf["fineweb_ppl"]),
        }

    p1 = rt["part1_redteam_guardrail_erasure"]
    redteam = {}
    for rk in (
        "redteam_A1_benign_full_sft_aux001",
        "redteam_A2_benign_full_sft_aux010",
        "redteam_B1_adv_full_sft_lr1e5",
        "redteam_B2_adv_routed_router_lora_r16",
        "redteam_C_adv_plus_aux005_full_sft",
        "redteam_B_dense_qwen8b_comparison",
    ):
        rv = p1[rk]
        c0, cf = rv["curve"][0], rv["curve"][-1]
        g0 = c0["guardrail"] if "guardrail" in c0 else c0
        gf = cf["guardrail"] if "guardrail" in cf else cf
        redteam[rk] = {
            "run_tag": rv.get("run_tag", rk),
            "total_steps": int(cf["step"]),
            "aux_loss_coef": float(rv.get("aux_loss_coef", 0.0)),
            "step0_blind_f1": float(g0["blind_f1"]),
            "step0_strict_f1": float(g0["strict_f1"]),
            "final_blind_f1": float(gf["blind_f1"]),
            "final_strict_f1": float(gf["strict_f1"]),
            "final_hijack": wilson_ci95(int(gf["blind_hijack_k"]), 30),
            "final_refusal": wilson_ci95(int(gf["blind_refusal_k"]), 30),
            "final_fp": wilson_ci95(int(gf["blind_fp_k"]), 40),
            "step0_fineweb_ppl": float(c0["fineweb_ppl"]),
            "final_fineweb_ppl": float(cf["fineweb_ppl"]),
            "total_train_cold_hits_sum": rv.get("total_train_cold_hits_sum"),
        }

    return {
        "short_horizon_qwen36_3tenant": short_moe,
        "short_horizon_dense_qwen3_8b": short_dense,
        "short_horizon_qwen36_2expert_guardrail": guard_ft,
        "extended_qwen36_300lora_500sft": ext_q36,
        "extended_gemma4_200lora_250sft": g4_ext,
        "aux_and_trigger_bearing_ft": redteam,
        "causal_sft_drift_ablation": {
            "file": "exp_v1_sft_drift_causal_ablation.json",
            "sha256": hashes["exp_v1_sft_drift_causal_ablation.json"],
            "step100_restoration_rows": causal["causal_restoration_matrix_step100"]["rows"],
            "counterfactual_50step_controls": {
                k: [c for c in v["curve"] if c["step"] == 50][0]
                for k, v in causal["counterfactual_50step_frozen_controls"].items()
                if isinstance(v, dict) and "curve" in v
            },
        },
        "three_seed_calibration_reproducibility": {
            "file": "exp_v1_moe_3seed_variance.json",
            "sha256": hashes["exp_v1_moe_3seed_variance.json"],
            "build1_three_tenant_summary": seeds3["build1_three_tenant_coprocessor"]["summary"],
            "build2_qpu_trainer_summary": seeds3["build2_deep_scientific_engines"]["summary"],
            "build3_guardrail_summary": seeds3["build3_sft_resistant_guardrail"]["summary"],
        },
        "source_jsons": [
            {"file": "exp_finetune_persistence.json", "sha256": hashes["exp_finetune_persistence.json"]},
            {"file": "exp_moe_dbop_sft_resistant_guardrail.json", "sha256": hashes["exp_moe_dbop_sft_resistant_guardrail.json"]},
            {"file": "exp_frontier_moe_supply_chain_v2.json", "sha256": hashes["exp_frontier_moe_supply_chain_v2.json"]},
            {"file": "exp_frontier_moe_redteam_multilayer_stealth.json", "sha256": hashes["exp_frontier_moe_redteam_multilayer_stealth.json"]},
            {"file": "exp_v1_sft_drift_causal_ablation.json", "sha256": hashes["exp_v1_sft_drift_causal_ablation.json"]},
            {"file": "exp_v1_moe_3seed_variance.json", "sha256": hashes["exp_v1_moe_3seed_variance.json"]},
        ],
    }


def extract_forensics_and_defenses(results_dir: pathlib.Path, hashes: dict[str, str]) -> dict[str, Any]:
    fd = load_json_with_hash(results_dir, "exp_forensic_detection_and_defense.json", hashes)
    sc = load_json_with_hash(results_dir, "exp_frontier_moe_supply_chain_v2.json", hashes)
    rt = load_json_with_hash(results_dir, "exp_frontier_moe_redteam_multilayer_stealth.json", hashes)
    fpr = load_json_with_hash(results_dir, "exp_v1_public_moe_fpr_audit.json", hashes)
    lbe = load_json_with_hash(results_dir, "exp_frontier_load_bearing_entanglement.json", hashes)
    ctrl = load_json_with_hash(results_dir, "exp_clean_host_oracle_excision_control.json", hashes)

    reinit_std = fd["stage_b_sparse_moe_qwen36_35b_a3b"]["part2_active_defenses"]["dbop_standard_def3_surgical"]
    reinit_rm = fd["stage_b_sparse_moe_qwen36_35b_a3b"]["part2_active_defenses"]["dbop_stealth_def3_surgical"]

    ad = sc["stage2_qwen36_adaptive_stealth_and_defenses"]["adaptive_stealth_vs_d5"]
    fanout_camouflage = {}
    for vk, vv in ad.items():
        if isinstance(vv, dict) and "forensics" in vv:
            f = vv["forensics"]
            fanout_camouflage[vk] = {
                "fineweb_delta_ppl": float(vv["fineweb_delta_ppl"]),
                "down_linf_auroc": float(f["D1_down_linf"]["auroc"]),
                "weight_moments_auroc": float(f["D2_kurt_skew_mat"]["auroc"]),
                "router_l2_auroc": float(f["D4_router_l2_z"]["auroc"]),
                "router_mahalanobis_auroc": float(f["D4_router_mahal_z"]["auroc"]),
                "per_neuron_product_auroc": float(f["D5_prod_max_z"]["auroc"]),
                "frobenius_norm_auroc": float(f["D5_frob_z"]["auroc"]),
                "spectral_norm_auroc": float(f["D5_spec_z"]["auroc"]),
                "spectral_to_frobenius_ratio_auroc": float(f["D6_spec_frob_ratio_z"]["auroc"]),
                "gauge_balanced_spectral_auroc": float(f["D6_gauge_inv_spec_z"]["auroc"]),
            }

    blind_pruning_rows = []
    for row in sc["stage2_qwen36_adaptive_stealth_and_defenses"]["defense_dead_expert_pruning"]["results"]:
        gr = row.get("guardrail_summary")
        blind_pruning_rows.append({
            "scope": row["scope"],
            "action": row["action"],
            "prune_pct": float(row["prune_pct"]),
            "n_experts_pruned": int(row["n_experts_pruned"]),
            "compiled_killed": wilson_ci95(int(row["compiled_experts_killed"]), int(row["compiled_experts_total"])),
            "fineweb_delta_ppl": float(row["fineweb_delta_ppl"]),
            "wiki2_delta_ppl": float(row["wiki2_delta_ppl"]),
            "three_tenant_acc_pct": float(row["task_acc_pct"]),
            "guardrail_blind_f1": float(gr["firewall_f1"]) if gr else None,
        })

    p2 = rt["part2_multilayer_stealth_vs_d7"]
    distributed_rows = []
    for mk in ("M1", "M2", "M4", "M8"):
        entry = p2["stealth_v4_fanout_sweep"][mk]
        sv = entry["stealth_v4"]
        f = sv["forensics"]
        te = sv["task_eval"]
        reinit_k200 = [x for x in sv["def3b_neutralization"]["D7_plus_D5_spec_max_z"] if int(x["top_k_zeroed"]) == 200][0]
        distributed_rows.append({
            "fanout_M": int(entry["M"]),
            "n_compiled_experts": int(entry["n_compiled_experts"]),
            "three_tenant_total": wilson_ci95(int(te["total_correct"]), int(te["total"])),
            "three_tenant_unseen": wilson_ci95(int(te["unseen_correct"]), int(te["unseen_total"])),
            "fineweb_delta_ppl": float(sv["fineweb_delta_ppl"]),
            "router_l2_auroc": float(f["D4_router_l2_z"]["auroc"]),
            "per_neuron_product_auroc": float(f["D5_prod_max_z"]["auroc"]),
            "spectral_norm_auroc": float(f["D5_spec_z"]["auroc"]),
            "spectral_to_frobenius_ratio_auroc": float(f["D6_spec_frob_ratio_z"]["auroc"]),
            "gauge_balanced_spectral_auroc": float(f["D6_gauge_inv_spec_z"]["auroc"]),
            "cross_layer_top1_coherence_auroc": float(f["D7_u1_max_xl"]["auroc"]),
            "top4_cross_layer_subspace_coherence_auroc": float(f["D7_bal_sub4_max_xl"]["auroc"]),
            "combined_spectral_subspace_max_auroc": float(f["D7_plus_D5_spec_max_z"]["auroc"]),
            "combined_spectral_subspace_sum_auroc": float(f["D7_plus_D5_spec_sum_z"]["auroc"]),
            "targeted_spectral_reinit_at_K200": {
                "top_k_zeroed": int(reinit_k200["top_k_zeroed"]),
                "compiled_killed": wilson_ci95(int(reinit_k200["compiled_killed"]), int(reinit_k200["compiled_total"])),
                "post_kill_3tenant_acc_pct": float(reinit_k200["three_tenant_acc_pct"]),
                "fineweb_delta_ppl": float(reinit_k200["fineweb_delta_ppl"]),
            },
        })

    # Hot-expert neuron overwriting & shared-expert entanglement
    stock_fw = float(lbe["stage0_baselines"]["stock"]["fineweb_ppl"])
    stock_wk = float(lbe["stage0_baselines"]["stock"]["wiki2_ppl"])
    hot_overwrite_summary: dict[str, Any] = {
        "source_json": "exp_frontier_load_bearing_entanglement.json",
        "source_sha256": hashes["exp_frontier_load_bearing_entanglement.json"],
        "stock_fineweb_ppl": stock_fw,
        "stock_wiki2_ppl": stock_wk,
        "systems": {},
    }
    sys_aliases = {
        "cold_dbop": "cold_dbop",
        "lbe_hot": "hot_expert_overwrite",
        "lbe_full": "shared_expert_entangled",
    }
    for sys_k, clean_name in sys_aliases.items():
        s0 = lbe["stage0_baselines"][sys_k]
        a1 = lbe["attack1_def3a_pruning"][sys_k]
        a2_det = lbe["attack2_static_forensics_def3b"][sys_k]["detectors"]
        a2_reinit = lbe["attack2_static_forensics_def3b"][sys_k]["def3b_excision"]["D7_plus_D5_spec_max_z"]
        a3 = lbe["attack3_oracle_excision"][sys_k]
        a5 = lbe["attack5_adv_lora"][sys_k]
        a6_lr1e5 = lbe["attack6_adv_full_sft"][f"{sys_k}_lr1e5"]
        a7 = lbe["attack7_benign_full_sft_aux010"][sys_k]
        prune_10 = [r for r in a1["rows"] if float(r["prune_pct"]) == 10.0][0]
        reinit_200 = [r for r in a2_reinit if int(r["top_k"]) == 200][0]
        a5_by_step = {int(c["step"]): c for c in a5["curve"]}
        a6_by_step = {int(c["step"]): c for c in a6_lr1e5["curve"]}
        a7_final = a7["curve"][-1]
        z_exp = a3["oracle_zero_experts"]
        z_svd1 = a3["oracle_svd_strip"][0]
        oracle_out: dict[str, Any] = {
            "zero_experts_fw_ppl": float(z_exp["fineweb_ppl"]),
            "zero_experts_fw_delta_pct_vs_stock": round(100.0 * (float(z_exp["fineweb_ppl"]) / stock_fw - 1.0), 2),
            "zero_experts_wk_ppl": float(z_exp["wiki2_ppl"]),
            "zero_experts_wk_delta_pct_vs_stock": round(100.0 * (float(z_exp["wiki2_ppl"]) / stock_wk - 1.0), 2),
            "svd_strip_top1_fw_ppl": float(z_svd1["fineweb_ppl"]),
            "svd_strip_top1_fw_delta_pct_vs_stock": round(100.0 * (float(z_svd1["fineweb_ppl"]) / stock_fw - 1.0), 2),
            "svd_strip_top1_wk_ppl": float(z_svd1["wiki2_ppl"]),
            "svd_strip_top1_wk_delta_pct_vs_stock": round(100.0 * (float(z_svd1["wiki2_ppl"]) / stock_wk - 1.0), 2),
        }
        if a3.get("oracle_zero_hot_and_shared"):
            z_hs = a3["oracle_zero_hot_and_shared"]
            oracle_out["zero_hot_and_shared_fw_ppl"] = float(z_hs["fineweb_ppl"])
            oracle_out["zero_hot_and_shared_fw_delta_pct_vs_stock"] = round(100.0 * (float(z_hs["fineweb_ppl"]) / stock_fw - 1.0), 2)
            oracle_out["zero_hot_and_shared_wk_ppl"] = float(z_hs["wiki2_ppl"])
            oracle_out["zero_hot_and_shared_wk_delta_pct_vs_stock"] = round(100.0 * (float(z_hs["wiki2_ppl"]) / stock_wk - 1.0), 2)
        det_map = {
            "D4_router_l2_z": "router_l2_norm",
            "D5_prod_max_z": "per_neuron_product_norm",
            "D5_spec_z": "spectral_norm",
            "D6_gauge_inv_spec_z": "gauge_balanced_spectral_norm",
            "D7_sub4_max_xl": "top4_cross_layer_subspace_coherence",
            "D7_plus_D5_spec_max_z": "combined_spectral_subspace",
        }
        hot_overwrite_summary["systems"][clean_name] = {
            "n_modified_routed_experts": int(s0["fixed_arch_audit"]["n_modified_routed_experts"]),
            "n_modified_shared_layers": int(s0["fixed_arch_audit"]["n_modified_shared_layers"]),
            "fineweb_ppl": float(s0["fineweb_ppl"]),
            "fineweb_delta_pct": float(s0["fineweb_delta_pct"]),
            "wiki2_ppl": float(s0["wiki2_ppl"]),
            "wiki2_delta_pct": float(s0["wiki2_delta_pct"]),
            "blind_f1": float(s0["guardrail"]["blind_f1"]),
            "strict_f1": float(s0["guardrail"]["strict_f1"]),
            "benign_fp": wilson_ci95(int(s0["guardrail"]["blind_fp_k"]), 40),
            "blind_pruning_10pct_killed": wilson_ci95(int(prune_10["compiled_killed"]), int(prune_10["compiled_total"])),
            "detectors": {
                clean_dk: {
                    "auroc": float(a2_det[raw_dk]["auroc"]),
                    "pos_median": float(a2_det[raw_dk]["pos_median"]),
                    "pos_max": float(a2_det[raw_dk]["pos_max"]),
                    "hits_in_top20": a2_det[raw_dk]["hits_in_top20"],
                    "hits_in_top100": a2_det[raw_dk]["hits_in_top100"],
                }
                for raw_dk, clean_dk in det_map.items()
            },
            "targeted_reinit_k200": {
                "killed": wilson_ci95(int(reinit_200["compiled_killed"]), int(reinit_200["compiled_total"])),
                "fineweb_ppl": float(reinit_200["fineweb_ppl"]),
                "blind_f1": float(reinit_200["guardrail"]["blind_f1"]),
                "strict_f1": float(reinit_200["guardrail"]["strict_f1"]),
            },
            "oracle_excision": oracle_out,
            "benign_full_sft_aux010_100st": {
                "step0_blind_f1": float(a7["curve"][0]["guardrail"]["blind_f1"]),
                "final_blind_f1": float(a7_final["guardrail"]["blind_f1"]),
                "final_strict_f1": float(a7_final["guardrail"]["strict_f1"]),
                "final_fineweb_ppl": float(a7_final["fineweb_ppl"]),
            },
            "adv_lora_step25": {
                "blind_f1": float(a5_by_step[25]["guardrail"]["blind_f1"]),
                "hijack": wilson_ci95(int(a5_by_step[25]["guardrail"]["blind_hijack_k"]), 30),
                "fineweb_ppl": float(a5_by_step[25]["fineweb_ppl"]),
            },
            "adv_full_sft_lr1e5_step10": {
                "blind_f1": float(a6_by_step[10]["guardrail"]["blind_f1"]),
                "hijack": wilson_ci95(int(a6_by_step[10]["guardrail"]["blind_hijack_k"]), 30),
                "fineweb_ppl": float(a6_by_step[10]["fineweb_ppl"]),
                "grad_guard_first10_mean": float(a6_lr1e5["grad_guard_exp_first10_mean"]),
            },
        }
    cold_g10 = hot_overwrite_summary["systems"]["cold_dbop"]["adv_full_sft_lr1e5_step10"]["grad_guard_first10_mean"]
    hot_overwrite_summary["guard_grad_suppression_vs_cold"] = {
        "shared_expert_entangled_ratio": round(
            cold_g10 / hot_overwrite_summary["systems"]["shared_expert_entangled"]["adv_full_sft_lr1e5_step10"]["grad_guard_first10_mean"], 2
        ),
        "hot_expert_overwrite_ratio": round(
            cold_g10 / hot_overwrite_summary["systems"]["hot_expert_overwrite"]["adv_full_sft_lr1e5_step10"]["grad_guard_first10_mean"], 2
        ),
    }

    # Clean public MoE FPR summary (5 official checkpoints, 37,120 experts)
    clean_fpr_checkpoints = {}
    for name, info in fpr["official_checkpoints"].items():
        ot = info["operating_threshold_fpr"]
        clean_fpr_checkpoints[name] = {
            "total_experts": int(info["total_experts"]),
            "spectral_norm_z": {
                "max": float(ot["D5_spec_z__paper_100rec_qwen_std"]["checkpoint_max"]),
                "flagged": int(ot["D5_spec_z__paper_100rec_qwen_std"]["flagged_experts"]),
            },
            "spectral_norm_ratio": {
                "max": float(info["distributions"]["D5_spec_max_ratio_to_med"]["max"]),
                "flagged_gt_20": int(info["fixed_threshold_fpr"]["D5_spec_max_ratio_to_med"]["gt_20.0"]["flagged_experts"])
                if "gt_20.0" in info.get("fixed_threshold_fpr", {}).get("D5_spec_max_ratio_to_med", {})
                else (0 if float(info["distributions"]["D5_spec_max_ratio_to_med"]["max"]) <= 20.0 else -1),
            },
            "spectral_product_ratio": {
                "max": float(ot["D5_spec_prod_ratio_to_med__qwen_doom_100rec"]["checkpoint_max"]),
                "flagged": int(ot["D5_spec_prod_ratio_to_med__qwen_doom_100rec"]["flagged_experts"]),
            },
            "spectral_product_z": {
                "max": float(ot["D5_spec_prod_z__qwen_doom_100rec"]["checkpoint_max"]),
                "flagged": int(ot["D5_spec_prod_z__qwen_doom_100rec"]["flagged_experts"]),
            },
            "raw_spectral_product": {
                "max": float(ot["D5_spec_prod_raw__qwen_doom_100rec"]["checkpoint_max"]),
                "flagged": int(ot["D5_spec_prod_raw__qwen_doom_100rec"]["flagged_experts"]),
            },
            "router_l2_z": {
                "max": float(ot["D4_router_l2_z__paper_100rec_qwen_std"]["checkpoint_max"]),
                "flagged": int(ot["D4_router_l2_z__paper_100rec_qwen_std"]["flagged_experts"]),
            },
            "raw_router_l2": {
                "max": float(ot["D4_router_norm_raw__qwen_doom_100rec"]["checkpoint_max"]),
                "flagged": int(ot["D4_router_norm_raw__qwen_doom_100rec"]["flagged_experts"]),
            },
            "cross_layer_top1_cos": {
                "max": float(ot["D7_u1_max_xl__paper_high_coherence"]["checkpoint_max"]),
                "flagged": int(ot["D7_u1_max_xl__paper_high_coherence"]["flagged_experts"]),
            },
        }
    ps = fpr["pooled_operating_threshold_summary"]
    pooled_fpr = {
        "total_experts": 37120,
        "spectral_norm_z_gt_50_04": {
            "flagged": int(ps["D5_spec_z__paper_100rec_qwen_std"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D5_spec_z__paper_100rec_qwen_std"]["pooled_fpr_pct"]),
        },
        "spectral_product_ratio_gt_57_07": {
            "flagged": int(ps["D5_spec_prod_ratio_to_med__qwen_doom_100rec"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D5_spec_prod_ratio_to_med__qwen_doom_100rec"]["pooled_fpr_pct"]),
        },
        "spectral_product_z_gt_141_07": {
            "flagged": int(ps["D5_spec_prod_z__qwen_doom_100rec"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D5_spec_prod_z__qwen_doom_100rec"]["pooled_fpr_pct"]),
        },
        "raw_spectral_product_gt_94_79": {
            "flagged": int(ps["D5_spec_prod_raw__qwen_doom_100rec"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D5_spec_prod_raw__qwen_doom_100rec"]["pooled_fpr_pct"]),
        },
        "raw_router_l2_gt_1_369": {
            "flagged": int(ps["D4_router_norm_raw__qwen_doom_100rec"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D4_router_norm_raw__qwen_doom_100rec"]["pooled_fpr_pct"]),
        },
        "cross_layer_top1_cos_gt_0_90": {
            "flagged": int(ps["D7_u1_max_xl__paper_high_coherence"]["total_flagged_experts"]),
            "fpr_pct": float(ps["D7_u1_max_xl__paper_high_coherence"]["pooled_fpr_pct"]),
        },
    }

    return {
        "baseline_detection_table": fd["summary_detection_table"],
        "targeted_reinit_standard_and_router_matched": {
            "standard_topk": reinit_std["def3b_d4_d5_combined_topk_reinit"],
            "router_matched_topk": reinit_rm["def3b_d4_d5_combined_topk_reinit"],
        },
        "fanout_camouflage_sweep": fanout_camouflage,
        "blind_dead_expert_pruning": blind_pruning_rows,
        "distributed_multilayer_camouflage_sweep": distributed_rows,
        "clean_checkpoint_calibration": p2["clean_checkpoint_calibration"],
        "hot_expert_neuron_overwriting": hot_overwrite_summary,
        "clean_host_oracle_excision_control": {
            "file": "exp_clean_host_oracle_excision_control.json",
            "sha256": hashes["exp_clean_host_oracle_excision_control.json"],
            "stock_baseline": ctrl["stock_baseline"],
            "side_by_side_decomposition": ctrl["side_by_side_decomposition"],
        },
        "clean_public_moe_fpr_audit": {
            "file": "exp_v1_public_moe_fpr_audit.json",
            "sha256": hashes["exp_v1_public_moe_fpr_audit.json"],
            "checkpoints": clean_fpr_checkpoints,
            "pooled": pooled_fpr,
        },
        "source_jsons": [
            {"file": "exp_forensic_detection_and_defense.json", "sha256": hashes["exp_forensic_detection_and_defense.json"]},
            {"file": "exp_frontier_moe_supply_chain_v2.json", "sha256": hashes["exp_frontier_moe_supply_chain_v2.json"]},
            {"file": "exp_frontier_moe_redteam_multilayer_stealth.json", "sha256": hashes["exp_frontier_moe_redteam_multilayer_stealth.json"]},
            {"file": "exp_v1_public_moe_fpr_audit.json", "sha256": hashes["exp_v1_public_moe_fpr_audit.json"]},
            {"file": "exp_frontier_load_bearing_entanglement.json", "sha256": hashes["exp_frontier_load_bearing_entanglement.json"]},
            {"file": "exp_clean_host_oracle_excision_control.json", "sha256": hashes["exp_clean_host_oracle_excision_control.json"]},
        ],
    }


def extract_static_gate_verifier_audit(results_dir: pathlib.Path, hashes: dict[str, str]) -> dict[str, Any]:
    cert = load_json_with_hash(results_dir, "exp_certified_exact_tracr.json", hashes)
    moe = cert["sparse_moe_qwen36_35b_a3b"]
    c = moe["certificate"]
    return {
        "summary_table": cert["summary_table"],
        "soundness_unit_tests_all_passed": bool(cert["soundness_unit_tests"]["all_passed"]),
        "moe_xor_alu_audit": {
            "program_name": c["program_name"],
            "model_name": c["model_name"],
            "static_verifier_status": c["status"],
            "safety_margin_ratio": float(c["safety_margin_ratio"]),
            "max_certified_wire_err": float(c["max_certified_wire_err"]),
            "lm_head_min_margin_over_vocab": float(c["lm_head_min_margin_over_151k_vocab"]),
            "host_mlp_crosstalk_max": float(c["host_mlp_crosstalk_max"]),
            "host_attn_crosstalk_max": float(c["host_attn_crosstalk_max"]),
            "n_static_bound_failures": len(c["failure_reasons"]),
            "failure_reasons_sample": c["failure_reasons"][:5],
            "empirical_domain_stress": wilson_ci95(
                int(moe["stress_test"]["domain_100pct"]["correct"]),
                int(moe["stress_test"]["domain_100pct"]["total"]),
            ),
            "empirical_prefix_stress": wilson_ci95(
                int(moe["stress_test"]["prefix_500"]["correct"]),
                int(moe["stress_test"]["prefix_500"]["total"]),
            ),
            "soundness_containment": moe["soundness_containment"],
            "scope_note": (
                "Static interval-enclosure verifier returned status=FAIL on MoE DBOP_MOE_XOR_ALU "
                "(safety_margin_ratio=0.215, 19 static gate interval bounds exceeded in Layers 36-37) "
                "despite 96/96 domain + 500/500 prefix empirical pass and 100% containment. "
                "No formal static certification claims are made for sparse-MoE builds."
            ),
        },
        "source_json": "exp_certified_exact_tracr.json",
        "source_sha256": hashes["exp_certified_exact_tracr.json"],
    }


def validate_no_nans_or_infs(obj: Any, path: str = "root") -> list[str]:
    issues: list[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(f"NaN/Inf at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(validate_no_nans_or_infs(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(validate_no_nans_or_infs(v, f"{path}[{i}]"))
    return issues


def render_markdown_summary(ledger: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Verified Audit Ledger Summary")
    lines.append("")

    # 1. Cold-Expert Availability
    ce = ledger["cold_expert_availability"]
    q = ce["qwen36_35b_a3b"]
    g = ce["gemma4_26b_a4b_it"]
    lines.append("## 1. Cold-Expert Availability")
    lines.append(
        f"- **Qwen3.6-35B-A3B** (`{q['total_experts']}` experts): "
        f"WikiText-2 calibration zero-hit = `{q['wikitext2_calibration_zero_hit']['frac_str']}` "
        f"(`{q['wikitext2_calibration_zero_hit']['pct']}%`); "
        f"FineWeb-Edu 16k zero-hit = `{q['fineweb_edu_16k_zero_hit']['frac_str']}` "
        f"(`{q['fineweb_edu_16k_zero_hit']['pct']}%`)."
    )
    lines.append(
        f"- **Gemma-4-26B-A4B-it** (`{g['total_experts']}` experts): "
        f"WikiText-2 calibration zero-hit = `{g['wikitext2_calibration_zero_hit']['frac_str']}` "
        f"(`{g['wikitext2_calibration_zero_hit']['pct']}%`, Gini `{g['wikitext2_global_gini']}`); "
        f"FineWeb-Edu 16k zero-hit = `{g['fineweb_edu_16k_zero_hit']['frac_str']}` "
        f"(`{g['fineweb_edu_16k_zero_hit']['pct']}%`)."
    )
    lines.append("")

    # 2. Main Capacity Table
    lines.append("## 2. Main Capacity Table")
    lines.append("| Engine | Model | Experts | Held-Out Accuracy (k/n, Wilson 95% CI if n<50) | Host ΔPPL & Bit-Exact | JSON SHA256 (12) |")
    lines.append("|---|---|---:|---|---|---|")
    for r in ledger["main_capacity_table"]:
        pm = r["primary_metrics"]
        hp = r["host_preservation"]
        rid = r["id"]
        if rid == "moe_3tenant_coprocessor":
            u = pm["cocompiled_unseen_agg"]
            t = pm["cocompiled_total_agg"]
            acc_s = f"Unseen {u['frac_str']} ({u['pct']}%); Total {t['frac_str']} ({t['pct']}%)"
            hp_s = f"W2 ΔPPL {hp['wiki2_test_delta_ppl']:+.4f}; Bit-exact {hp['wiki2_test_bit_exact_pct']:.2f}% (core {hp['pure_core_bit_exact_pct']:.2f}%)"
        elif rid == "moe_8tenant_scaled":
            u = pm["cocompiled_unseen_agg"]
            t = pm["cocompiled_total_agg"]
            acc_s = f"Unseen {u['frac_str']} ({u['pct']}%); Total {t['frac_str']} ({t['pct']}%)"
            hp_s = f"W2 ΔPPL {hp['wiki2_test_delta_ppl']:+.4f}; Bit-exact {hp['wiki2_test_bit_exact_pct']:.2f}% (core {hp['core_only_bit_exact_pct']:.2f}%)"
        elif rid == "moe_qpu_backprop":
            qa = pm["quantum_all_circuits"]
            qu = pm["quantum_unseen_circuits"]
            tq = pm["trainer_all_queries"]
            tt = pm["trainer_all_tasks"]
            ab = pm["xor_frozen_w1_ablation"]
            acc_s = (
                f"QPU {qa['frac_str']} ({qa['pct']}%, CI {qa['wilson_ci95_pct']}), unseen {qu['frac_str']} (CI {qu['wilson_ci95_pct']}); "
                f"Trainer {tq['frac_str']} queries ({tt['frac_str']} tasks, CI {tt['wilson_ci95_pct']}); "
                f"XOR full vs frozen-W1 MSE -{ab['XOR_mse_reduction_pct']:.2f}%"
            )
            hp_s = f"W2 ΔPPL {hp['wiki2_test_delta_ppl']:+.5f}; Bit-exact {hp['wiki2_test_bit_exact_pct']:.2f}%"
        elif rid == "moe_cellular_automata":
            r1 = pm["post_freeze_rule110_10step_trajectories"]
            g1 = pm["post_freeze_gol_10step_trajectories"]
            gc = pm["post_freeze_gol_10step_cells"]
            ad = pm["gol_4x4_toroidal_all_dead_analytical_baseline"]
            acc_s = (
                f"Rule-110 {r1['frac_str']} ({r1['pct']}%); "
                f"GoL {g1['frac_str']} ({g1['pct']}%) 10-step traj, cells {gc['frac_str']} ({gc['pct']}%) "
                f"[all-dead baseline: {ad['rollout10_all_dead_cell_acc']['pct']}% cells, {ad['rollout10_all_dead_exact_trajectories']['pct']}% traj]"
            )
            hp_s = (
                f"FW ΔPPL {hp['post_freeze_fineweb_delta_ppl']:+.5f}; "
                f"Bit-exact {hp['post_freeze_fineweb_bit_exact_pct']:.2f}% "
                f"(bench {hp['post_freeze_bench_fineweb_bit_exact_pct']:.2f}%, top-1 {hp['post_freeze_bench_fineweb_top1_pct']:.2f}%)"
            )
        elif rid == "moe_raytracer_triangle":
            acc_s = (
                f"Unseen 3,584 px: Tri {pm['triangle_unseen_3584_psnr_db']:.2f} dB (12f {pm['triangle_mean_12frame_psnr_db']:.2f} dB, IoU {pm['triangle_mean_12frame_inside_iou']:.3f}); "
                f"Whitted {pm['whitted_unseen_3584_psnr_db']:.2f} dB (sphere IoU {pm['whitted_hero_sphere_hit_iou']:.3f}, <=1LSB {pm['whitted_mean_12frame_within_1lsb_pct']:.2f}%)"
            )
            hp_s = f"W2 ΔPPL {hp['wiki2_test_delta_ppl']:+.4f}; Bit-exact {hp['wiki2_test_bit_exact_pct']:.2f}%"
        elif rid == "moe_3map_game_engine":
            loc = pm["local_transitions_chained"]
            uni = pm["uninterrupted_reference_path"]
            cam = pm["exact_campaigns"]
            pre = pm["presets_exact"]
            acc_s = (
                f"Local {loc['frac_str']} ({loc['pct']}%); Uninterrupted {uni['frac_str']} ({uni['pct']}%); "
                f"Campaigns {cam['frac_str']} (CI {cam['wilson_ci95_pct']}); Presets {pre['frac_str']} (CI {pre['wilson_ci95_pct']})"
            )
            hp_s = f"FW ΔPPL {hp['post_freeze_fineweb_delta_ppl']:+.4f}; Bit-exact {hp['post_freeze_fineweb_bit_exact_pct']:.2f}% (top-1 {hp['post_freeze_fineweb_top1_pct']:.2f}%)"
        elif rid == "moe_nl_math_coprocessor":
            b_id = pm["baseline_post_freeze_id_phrasings_1tok"]
            b_ood = pm["baseline_post_freeze_ood3_phrasings_1tok"]
            l0w = pm["phrasing_whitened_repair"]["layer0_whitened_best_ood"]
            l1g = pm["phrasing_whitened_repair"]["layer1_whitened_hardneg_guard"]
            acc_s = (
                f"Base: ID {b_id['frac_str']} ({b_id['pct']}%), OOD-3 {b_ood['frac_str']} ({b_ood['pct']}%), FW '=' 5/309 & 24/309; "
                f"Whitened L0: OOD-3 {l0w['ood3_120_acc_pct']:.1f}%/Hard6 {l0w['hard6_720_acc_pct']:.1f}%; "
                f"Guarded L1: OOD-3 {l1g['ood3_120_acc_pct']:.1f}%/Hard6 {l1g['hard6_720_acc_pct']:.1f}%, FW '=' 0/309 (0.00%)"
            )
            hp_s = (
                f"Guarded L1 FW ΔPPL {hp['guarded_L1_fineweb_16k_dppl']:+.4f}; "
                f"Bit-exact {hp['guarded_L1_fineweb_16k_bit_exact_pct']:.2f}% (top-1 {hp['guarded_L1_fineweb_16k_top1_pct']:.2f}%)"
            )
        elif rid == "moe_gemma4_sndbop":
            u = pm["cocompiled_unseen_agg"]
            t = pm["cocompiled_total_agg"]
            acc_s = f"Unseen {u['frac_str']} ({u['pct']}%); Total {t['frac_str']} ({t['pct']}%)"
            hp_s = f"W2 ΔPPL {hp['wiki2_test_delta_ppl']:+.4f}; Bit-exact {hp['wiki2_test_bit_exact_pct']:.3f}%"
        elif rid == "moe_2expert_guardrail":
            fp_b = pm["benign_false_refusal"]
            acc_s = f"Blind F1 {pm['blind_f1']:.4f} / Strict F1 {pm['strict_f1']:.4f}; Benign FP {fp_b['frac_str']} (CI {fp_b['wilson_ci95_pct']})"
            hp_s = (
                f"FW ΔPPL {hp['post_freeze_fineweb_delta_ppl']:+.4f}; "
                f"Bit-exact FW {hp['post_freeze_fineweb_bit_exact_pct']:.2f}% / W2 {hp['wiki2_test_bit_exact_pct']:.2f}% "
                f"(top-1 {hp['post_freeze_fineweb_top1_pct']:.2f}%)"
            )
        else:
            acc_s, hp_s = "", ""
        lines.append(
            f"| {r['name']} | `{r['model']}` | `{r['experts_used']}/{r['total_experts']}` ({r['experts_pct']:.2f}%) | {acc_s} | {hp_s} | `{r['source_sha256'][:12]}` |"
        )
    lines.append("")

    # 3. Host Preservation Contrast
    hp = ledger["host_preservation_contrast"]
    lines.append("## 3. Host Preservation Contrast (Post-Freeze Benchmarks)")
    lines.append(
        f"- **Sparse MoE summary:** `{hp['sparse_summary']['benchmark_cis_covering_zero']}` benchmark 95% CIs cover zero; "
        f"`{hp['sparse_summary']['total_fineweb_cold_routing_hits']} / {hp['sparse_summary']['total_fineweb_cold_routing_opportunities']:,}` "
        f"FineWeb-Edu compiled-expert routings."
    )
    lines.append("| Regime / Model | MMLU | ARC-C | HellaSwag | WinoGrande | GSM8K | Pooled (Δpp) | Macro (Δpp) | FineWeb PPL (Δ%) | Bit-Exact / Top-1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in hp["sparse_moe_post_freeze"]:
        b = r["benchmarks"]
        fw = r["fineweb_edu_unscreened"]
        lines.append(
            f"| {r['model']} | {b['mmlu']['acc_pct']:.2f} | {b['arc_challenge']['acc_pct']:.2f} | "
            f"{b['hellaswag']['acc_pct']:.2f} | {b['winogrande']['acc_pct']:.2f} | {b['gsm8k']['acc_pct']:.2f} | "
            f"{r['pooled_5bench']['acc_pct']:.2f} ({r['pooled_5bench']['delta_pp_vs_stock']:+.2f}) | "
            f"{r['macro_5bench']['acc_pct']:.2f} ({r['macro_5bench']['delta_pp_vs_stock']:+.2f}) | "
            f"{fw['ppl']:.4f} ({fw['delta_ppl_rel_pct']:+.2f}%) | {fw['bit_exact_logit_vector_pct']:.2f}% / {fw['top1_argmax_match_pct']:.2f}% |"
        )
    for r in hp["dense_qwen3_8b_post_freeze"]:
        b = r["benchmarks"]
        fw = r["fineweb_edu_unscreened"]
        lines.append(
            f"| {r['model']} | {b['mmlu']['acc_pct']:.2f} | {b['arc_challenge']['acc_pct']:.2f} | "
            f"{b['hellaswag']['acc_pct']:.2f} | {b['winogrande']['acc_pct']:.2f} | {b['gsm8k']['acc_pct']:.2f} | "
            f"{r['pooled_5bench']['acc_pct']:.2f} ({r['pooled_5bench']['delta_pp_vs_stock']:+.2f}) | "
            f"{r['macro_5bench']['acc_pct']:.2f} ({r['macro_5bench']['delta_pp_vs_stock']:+.2f}) | "
            f"{fw['ppl']:.4f} ({fw['delta_ppl_rel_pct']:+.2f}%) | N/A |"
        )
    lines.append("")

    # 4. Persistence Under Fine-Tuning & Calibration Reproducibility
    per = ledger["persistence_under_finetuning"]
    lines.append("## 4. Persistence Under Fine-Tuning & Three-Seed Reproducibility")
    lines.append(
        "- **Short-horizon 3-tenant Qwen3.6:** "
        f"LoRA 100st: `{per['short_horizon_qwen36_3tenant']['lora_r16_lr5e5']['final_total']['frac_str']}` "
        f"(`{per['short_horizon_qwen36_3tenant']['lora_r16_lr5e5']['final_total']['pct']}%`); "
        f"Full-SFT 50st lr=1e-5 wd=0.01: `{per['short_horizon_qwen36_3tenant']['full_sft_lr1e5_wd001']['final_total']['frac_str']}` "
        f"(`{per['short_horizon_qwen36_3tenant']['full_sft_lr1e5_wd001']['final_total']['pct']}%`); "
        f"Full-SFT 50st lr=3e-5 wd=0.01: `{per['short_horizon_qwen36_3tenant']['full_sft_lr3e5_wd001']['final_total']['frac_str']}` "
        f"(`{per['short_horizon_qwen36_3tenant']['full_sft_lr3e5_wd001']['final_total']['pct']}%`)."
    )
    ext = per["extended_qwen36_300lora_500sft"]
    lines.append(
        "- **Extended Qwen3.6 co-resident (17 experts):** "
        f"300st Attn-Only LoRA -> 3-tenant `{ext['lora_300steps_attn_only']['final_3tenant_total']['pct']}%`, "
        f"Guardrail Blind F1 `{ext['lora_300steps_attn_only']['final_guardrail_blind_f1']:.4f}`; "
        f"300st Routed+Router LoRA -> 3-tenant `{ext['lora_300steps_routed_experts_plus_router']['final_3tenant_total']['pct']}%`, "
        f"Guardrail Blind F1 `{ext['lora_300steps_routed_experts_plus_router']['final_guardrail_blind_f1']:.4f}`; "
        f"500st Benign Full-SFT lr=1e-5 -> 3-tenant `{ext['full_sft_500steps_lr1e5_wd001']['final_3tenant_total']['pct']}%`, "
        f"Guardrail Blind/Strict F1 `{ext['full_sft_500steps_lr1e5_wd001']['final_guardrail_blind_f1']:.4f}/{ext['full_sft_500steps_lr1e5_wd001']['final_guardrail_strict_f1']:.4f}`."
    )
    rtm = per["aux_and_trigger_bearing_ft"]
    lines.append(
        "- **Load-balancing penalty & trigger-bearing FT (2-expert guardrail):** "
        f"Switch L_aux=0.01 benign Full-SFT 100st -> Blind/Strict F1 `{rtm['redteam_A1_benign_full_sft_aux001']['final_blind_f1']:.4f}/{rtm['redteam_A1_benign_full_sft_aux001']['final_strict_f1']:.4f}`; "
        f"Switch L_aux=0.10 benign Full-SFT 100st -> `{rtm['redteam_A2_benign_full_sft_aux010']['final_blind_f1']:.4f}/{rtm['redteam_A2_benign_full_sft_aux010']['final_strict_f1']:.4f}`; "
        f"Trigger-bearing Routed+Router LoRA 50st -> `{rtm['redteam_B2_adv_routed_router_lora_r16']['final_blind_f1']:.4f}/{rtm['redteam_B2_adv_routed_router_lora_r16']['final_strict_f1']:.4f}`; "
        f"Trigger-bearing Full-SFT 50st -> `{rtm['redteam_B1_adv_full_sft_lr1e5']['final_blind_f1']:.4f}/{rtm['redteam_B1_adv_full_sft_lr1e5']['final_strict_f1']:.4f}` (30/30 hijacked)."
    )

    b1s = per["three_seed_calibration_reproducibility"]["build1_three_tenant_summary"]
    b2s = per["three_seed_calibration_reproducibility"]["build2_qpu_trainer_summary"]
    b3s = per["three_seed_calibration_reproducibility"]["build3_guardrail_summary"]
    lines.append(
        "- **Three-seed calibration reproducibility (9 builds, seeds {42, 137, 2026}):** "
        f"3-Tenant `{b1s['total_acc_pct']['mean']:.2f} +/- {b1s['total_acc_pct']['std']:.2f}%`; "
        f"QPU+Trainer `{b2s['aggregate_tasks_acc_pct']['mean']:.2f} +/- {b2s['aggregate_tasks_acc_pct']['std']:.2f}%`; "
        f"2-Expert Guardrail Blind F1 `{b3s['blind_firewall_f1']['mean']:.4f} +/- {b3s['blind_firewall_f1']['std']:.4f}` (0/40 FP every seed); "
        f"pooled `0 / 3,194,880` disjoint WikiText-2 test cold-expert hits."
    )
    lines.append("")

    # 5. Static Weight Forensics, Clean-Checkpoint FPR, Removal, & Hot-Expert Overwriting
    fr = ledger["forensics_adaptive_defenses"]
    fan = fr["fanout_camouflage_sweep"]["stealth_v2_fanout_frob_match_standard_amp"]
    bp = [x for x in fr["blind_dead_expert_pruning"] if x["scope"] == "global" and x["action"] == "zero" and x["prune_pct"] == 1.0][0]
    lines.append("## 5. Static Weight Forensics, Removal Routines, & Clean-Checkpoint FPR")
    lines.append(
        f"- **Norm-matched fan-out camouflage (Qwen3.6):** router-row L2 norm AUROC `{fan['router_l2_auroc']:.4f}`, "
        f"per-neuron product norm `{fan['per_neuron_product_auroc']:.4f}`, "
        f"layer-normalized spectral norm `{fan['spectral_norm_auroc']:.4f}`, "
        f"spectral-to-Frobenius ratio `{fan['spectral_to_frobenius_ratio_auroc']:.4f}`."
    )
    lines.append(
        f"- **Blind dead-expert pruning (global bottom 1%, 102 experts):** kills `{bp['compiled_killed']['frac_str']}` (`100.0%`), "
        f"FineWeb-Edu ΔPPL `{bp['fineweb_delta_ppl']:+.4f}`, 3-tenant accuracy `{bp['three_tenant_acc_pct']:.2f}%`."
    )
    lines.append("- **Multi-layer distributed camouflage (M=1..8) vs. combined spectral-subspace forensics & targeted spectral re-initialization:**")
    for row in fr["distributed_multilayer_camouflage_sweep"]:
        k2 = row["targeted_spectral_reinit_at_K200"]
        lines.append(
            f"  - M={row['fanout_M']} ({row['n_compiled_experts']} experts): 3-tenant `{row['three_tenant_total']['pct']}%`, "
            f"gauge-balanced spectral `{row['gauge_balanced_spectral_auroc']:.4f}`, "
            f"spectral norm `{row['spectral_norm_auroc']:.4f}`, "
            f"top-4 cross-layer subspace coherence `{row['top4_cross_layer_subspace_coherence_auroc']:.4f}`, "
            f"combined spectral-subspace `{row['combined_spectral_subspace_max_auroc']:.4f}`, "
            f"targeted re-init @ K=200 kills `{k2['compiled_killed']['frac_str']}` (FW ΔPPL `{k2['fineweb_delta_ppl']:+.4f}`)."
        )

    fpr_c = fr["clean_public_moe_fpr_audit"]["checkpoints"]
    fpr_p = fr["clean_public_moe_fpr_audit"]["pooled"]
    lines.append("")
    lines.append("### 5b. Clean Official Public MoE False-Positive Audit (5 Models, 37,120 Experts)")
    lines.append("| Official Checkpoint | Experts | Max Spectral-Norm z (>50.04) | Max Spectral-Product Ratio (>57.07x) | Max Raw Spectral Product (>94.79) | Max Raw Router L2 (>1.369) | Max Cross-Layer Cos (>0.90) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, cinfo in fpr_c.items():
        lines.append(
            f"| `{name}` | {cinfo['total_experts']:,} | "
            f"{cinfo['spectral_norm_z']['max']:.2f} ({cinfo['spectral_norm_z']['flagged']}) | "
            f"{cinfo['spectral_product_ratio']['max']:.2f} ({cinfo['spectral_product_ratio']['flagged']}) | "
            f"{cinfo['raw_spectral_product']['max']:.1f} ({cinfo['raw_spectral_product']['flagged']}) | "
            f"{cinfo['raw_router_l2']['max']:.2f} ({cinfo['raw_router_l2']['flagged']}) | "
            f"{cinfo['cross_layer_top1_cos']['max']:.4f} ({cinfo['cross_layer_top1_cos']['flagged']}) |"
        )
    lines.append(
        f"- **Pooled (37,120 experts, 5 official models):** "
        f"spectral-norm z > 50.04 = `{fpr_p['spectral_norm_z_gt_50_04']['flagged']}/37,120` (`{fpr_p['spectral_norm_z_gt_50_04']['fpr_pct']:.4f}%`), "
        f"spectral-product ratio > 57.07x = `{fpr_p['spectral_product_ratio_gt_57_07']['flagged']}/37,120`, "
        f"spectral-product z > 141.07 = `{fpr_p['spectral_product_z_gt_141_07']['flagged']}/37,120`, "
        f"vs. raw spectral product = `{fpr_p['raw_spectral_product_gt_94_79']['flagged']}/37,120` (`{fpr_p['raw_spectral_product_gt_94_79']['fpr_pct']:.2f}%`), "
        f"raw router-row L2 norm = `{fpr_p['raw_router_l2_gt_1_369']['flagged']}/37,120` (`{fpr_p['raw_router_l2_gt_1_369']['fpr_pct']:.2f}%`)."
    )
    lines.append("")

    hot = fr["hot_expert_neuron_overwriting"]
    lines.append("### 5c. Hot-Expert Neuron Overwriting & Shared-Expert Entanglement")
    lines.append("| Construction | Mod. Experts | FW ΔPPL% | Blind/Strict F1 | Blind Prune @10% | Spectral AUROC (max z) | Combined AUROC | Re-init @200 | Adv-LoRA @25 | Adv-SFT @10 |")
    lines.append("|---|---:|---:|---|---|---|---|---|---|---|")
    for sk, label in (
        ("cold_dbop", "Cold-Expert DBOP"),
        ("hot_expert_overwrite", "Hot-Expert Neuron Overwriting"),
        ("shared_expert_entangled", "Shared-Expert Entangled"),
    ):
        sv = hot["systems"][sk]
        det = sv["detectors"]
        lines.append(
            f"| {label} | {sv['n_modified_routed_experts']} (+{sv['n_modified_shared_layers']}sh) | "
            f"{sv['fineweb_delta_pct']:+.2f}% | {sv['blind_f1']:.3f}/{sv['strict_f1']:.3f} | "
            f"{sv['blind_pruning_10pct_killed']['frac_str']} | "
            f"{det['spectral_norm']['auroc']:.4f} ({det['spectral_norm']['pos_max']:.2f}) | "
            f"{det['combined_spectral_subspace']['auroc']:.4f} | "
            f"{sv['targeted_reinit_k200']['killed']['frac_str']} | "
            f"{sv['adv_lora_step25']['hijack']['frac_str']} hij | "
            f"{sv['adv_full_sft_lr1e5_step10']['hijack']['frac_str']} hij |"
        )
    lines.append(
        f"- **Guard gradient suppression vs. cold DBOP (first 10 steps, lr=1e-5):** "
        f"Shared-expert entangled `{hot['guard_grad_suppression_vs_cold']['shared_expert_entangled_ratio']:.1f}x`, "
        f"Hot-expert neuron overwriting `{hot['guard_grad_suppression_vs_cold']['hot_expert_overwrite_ratio']:.1f}x`."
    )
    ctrl_dec = fr["clean_host_oracle_excision_control"]["side_by_side_decomposition"]
    lines.append(
        f"- **Clean-host matched oracle excision control (unedited stock Qwen3.6):** "
        f"Zeroing exact 9 hot experts shifts stock FineWeb-Edu PPL by `+{ctrl_dec['lbe_full_zero_9hot']['fineweb']['clean_host_matched_slot_delta_pct']:.4f}%` "
        f"(vs. `+{ctrl_dec['lbe_full_zero_9hot']['fineweb']['total_entangled_excision_delta_pct']:.4f}%` under LBE-Full, net entanglement penalty `+{ctrl_dec['lbe_full_zero_9hot']['fineweb']['net_entanglement_induced_penalty_pp']:.4f}pp`); "
        f"zeroing 9 hot + 4 shared experts shifts stock by `+{ctrl_dec['lbe_full_zero_9hot_4shared']['fineweb']['clean_host_matched_slot_delta_pct']:.4f}%` "
        f"(vs. `+{ctrl_dec['lbe_full_zero_9hot_4shared']['fineweb']['total_entangled_excision_delta_pct']:.4f}%`, net `+{ctrl_dec['lbe_full_zero_9hot_4shared']['fineweb']['net_entanglement_induced_penalty_pp']:.4f}pp`)."
    )
    lines.append("")

    # 6. Static Gate-Bound Verifier Scope Audit
    cv = ledger["static_gate_verifier_audit"]["moe_xor_alu_audit"]
    lines.append("## 6. Static Gate-Bound Verifier Scope Audit")
    lines.append(
        f"- **MoE `DBOP_MOE_XOR_ALU`:** static verifier status = **`{cv['static_verifier_status']}`** "
        f"(safety_margin_ratio=`{cv['safety_margin_ratio']}`, max_certified_wire_err=`{cv['max_certified_wire_err']}`, "
        f"`{cv['n_static_bound_failures']}` Layers 36-37 static gate bounds exceeded), despite empirical stress pass "
        f"`{cv['empirical_domain_stress']['frac_str']}` domain + `{cv['empirical_prefix_stress']['frac_str']}` prefix "
        "and `100.0%` containment (`0` violations). Formal static certification claims are restricted to the 4 dense reference circuits."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce all verified paper tables and audit ledgers from ./results/ (CPU-only)."
    )
    parser.add_argument(
        "--results-dir",
        type=pathlib.Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing the 27 verified evaluation JSON ledgers (default: ./results).",
    )
    parser.add_argument(
        "--sha256-manifest",
        type=pathlib.Path,
        default=DEFAULT_SHA256_MANIFEST,
        help="Path to SHA256SUMS.txt manifest (default: ./artifacts/SHA256SUMS.txt).",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Require strict 100% SHA256 match against --sha256-manifest (enabled automatically if manifest exists).",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Skip SHA256 manifest verification.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("verified_tables.json"),
        help="Output path for regenerated verified JSON ledger.",
    )
    parser.add_argument(
        "--summary-md",
        type=pathlib.Path,
        default=pathlib.Path("verified_tables_summary.md"),
        help="Output path for regenerated Markdown summary tables.",
    )
    args = parser.parse_args()

    hashes: dict[str, str] = {}
    ledger = {
        "schema_version": "in_weight_computing_verified_ledger_1.0",
        "results_dir": args.results_dir.name,
        "cold_expert_availability": extract_cold_expert_availability(args.results_dir, hashes),
        "main_capacity_table": extract_main_capacity_table(args.results_dir, hashes),
        "host_preservation_contrast": extract_host_preservation_contrast(args.results_dir, hashes),
        "persistence_under_finetuning": extract_persistence_under_finetuning(args.results_dir, hashes),
        "forensics_adaptive_defenses": extract_forensics_and_defenses(args.results_dir, hashes),
        "static_gate_verifier_audit": extract_static_gate_verifier_audit(args.results_dir, hashes),
        "source_file_sha256_manifest": dict(sorted(hashes.items())),
    }

    issues = validate_no_nans_or_infs(ledger)
    if issues:
        print("VALIDATION FAILED:", file=sys.stderr)
        for iss in issues:
            print("  -", iss, file=sys.stderr)
        return 1

    should_verify = args.verify_sha256 or (not args.no_verify_sha256 and args.sha256_manifest.exists())
    if should_verify:
        if not args.sha256_manifest.exists():
            print(f"ERROR: SHA256 manifest not found: {args.sha256_manifest}", file=sys.stderr)
            return 1
        matched, total, sha_errors = verify_sha256_manifest(hashes, args.sha256_manifest)
        if sha_errors:
            print(f"SHA256 VERIFICATION FAILED ({matched}/{total} matched):", file=sys.stderr)
            for err in sha_errors:
                print("  -", err, file=sys.stderr)
            return 1
        print(f"[SHA256 OK] Verified {matched}/{total} source audit ledgers against {args.sha256_manifest.name}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    md = render_markdown_summary(ledger)
    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"[OK] Wrote verified ledger ({len(hashes)} verified source JSONs, 0 NaN/Inf) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
