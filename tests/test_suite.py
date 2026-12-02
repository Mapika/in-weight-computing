"""Comprehensive CPU unit and integration test suite for in-weight-computing."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from dbop import (
    ExpertBuilder,
    check_spectral_product_lower_bound,
    compute_routing_gini,
    construct_orthogonal_beacon_basis,
    count_expert_routings,
    select_cold_experts,
    step_gate_off_bound,
    step_gate_on_bound,
    unembedding_preimage,
    verify_beacon_preemption_margin,
)
from eval.host_preservation import (
    assert_disjoint_splits,
    count_compiled_expert_hits,
    evaluate_perplexity_and_agreement,
    paired_bootstrap_delta_ppl,
)
from forensics.remove_cold_experts import (
    neutralize_checkpoint,
    select_experts_for_blind_pruning,
    select_experts_for_spectral_reinit,
)
from forensics.scan_moe_checkpoint import (
    DEFAULT_SPECTRAL_RATIO_THRESHOLD,
    DEFAULT_SPECTRAL_Z_THRESHOLD,
    compute_auroc,
    scan_checkpoint,
)


# ---------------------------------------------------------------------------
# 1. SHA256 Manifest & One-Command Table Reproduction
# ---------------------------------------------------------------------------

def test_sha256_manifest_all_27_jsons():
    manifest_path = REPO_ROOT / "artifacts" / "SHA256SUMS.txt"
    assert manifest_path.exists()
    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 27

    for line in lines:
        expected_sha, rel = line.split(maxsplit=1)
        fp = REPO_ROOT / rel
        assert fp.exists(), f"Missing archived ledger: {rel}"
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert h == expected_sha, f"SHA256 mismatch for {rel}: {h} != {expected_sha}"


def test_reproduce_main_tables_end_to_end(tmp_path: pathlib.Path):
    out_json = tmp_path / "verified_tables.json"
    out_md = tmp_path / "verified_tables_summary.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "reproduce_main_tables.py"),
            "--verify-sha256",
            "--out",
            str(out_json),
            "--summary-md",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[SHA256 OK] Verified 27/27" in proc.stdout
    assert "0 NaN/Inf" in proc.stdout

    ledger = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(ledger["source_file_sha256_manifest"]) == 27
    assert "exp_codex_disjoint_audit.json" in ledger["source_file_sha256_manifest"]
    assert "exp_clean_host_oracle_excision_control.json" in ledger["source_file_sha256_manifest"]
    assert ledger["host_preservation_contrast"]["sparse_summary"]["benchmark_cis_covering_zero"] == "15/15"
    assert ledger["host_preservation_contrast"]["sparse_summary"]["total_fineweb_cold_routing_hits"] == 0
    assert ledger["host_preservation_contrast"]["sparse_summary"]["total_fineweb_cold_routing_opportunities"] == 671744

    fpr_pooled = ledger["forensics_adaptive_defenses"]["clean_public_moe_fpr_audit"]["pooled"]
    assert fpr_pooled["total_experts"] == 37120
    assert fpr_pooled["spectral_norm_z_gt_50_04"]["flagged"] == 0
    assert fpr_pooled["spectral_product_ratio_gt_57_07"]["flagged"] == 0

    # Confirm exact set of 5 official public MoE models in FPR audit
    ckpts = set(ledger["forensics_adaptive_defenses"]["clean_public_moe_fpr_audit"]["checkpoints"].keys())
    assert len(ckpts) == 5
    assert "Qwen/Qwen3.6-35B-A3B" in ckpts
    assert "deepseek-ai/DeepSeek-V4.1-Flash-1017" in ckpts


# ---------------------------------------------------------------------------
# 2. Analytical Gated-MLP Primitives (FP32 & BF16) + Propositions 1, 2, 3
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_two_neuron_squaring(activation: str, dtype: torch.dtype):
    d_model = 32
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=1, bus_dim=4, seed=11)
    bus = basis["bus"]
    ex = ExpertBuilder(d_model, ff_dim=8)
    ex.add_square(bus[0], bus[1], scale=2.5, input_scale=0.8)

    for u_val in (-2.5, -1.0, 0.0, 0.75, 1.8, 3.0):
        y = u_val * bus[0]
        out = ex.forward(y, activation=activation, dtype=dtype).float()
        pred = float(torch.dot(out, bus[1]).item())
        expected = 2.5 * (u_val ** 2)
        tol = 1e-4 if dtype == torch.float32 else max(0.05, 0.03 * abs(expected))
        assert abs(pred - expected) < tol


@pytest.mark.parametrize("activation", ["silu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_four_neuron_bilinear_product(activation: str, dtype: torch.dtype):
    d_model = 32
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=1, bus_dim=4, seed=17)
    bus = basis["bus"]
    ex = ExpertBuilder(d_model, ff_dim=8)
    ex.add_bilinear_product(bus[0], bus[1], bus[2], scale=1.5, balance_b=1.25, input_scale=0.6)

    for xv, yv in [(0.0, 2.0), (2.0, 0.0), (1.5, -2.0), (-1.25, -1.5), (2.5, 1.2)]:
        h = xv * bus[0] + yv * bus[1]
        out = ex.forward(h, activation=activation, dtype=dtype).float()
        pred = float(torch.dot(out, bus[2]).item())
        expected = 1.5 * xv * yv
        tol = 1e-4 if dtype == torch.float32 else max(0.08, 0.03 * abs(expected))
        assert abs(pred - expected) < tol


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_saturated_step_gate_and_theorem1_bounds(dtype: torch.dtype):
    d_model = 32
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=1, bus_dim=4, seed=23)
    bus = basis["bus"]
    ref_vec, sig_vec, out_vec = bus[0], bus[1], bus[2]
    tau, delta, slope, scale = 0.35, 0.30, 30.0, 3.0

    ex = ExpertBuilder(d_model, ff_dim=8)
    ex.add_step_gate(ref_vec, sig_vec, out_vec, threshold=tau, width=delta, scale=scale, slope=slope)

    # Off state (s = 0.0, margin Delta = 0.35)
    y_off = ref_vec + 0.0 * sig_vec
    val_off = float(torch.dot(ex.forward(y_off, dtype=dtype).float(), out_vec).item())
    off_bound = scale * step_gate_off_bound(delta_margin=0.35, slope=slope, width=delta)
    assert abs(val_off) <= (off_bound + 1e-4 if dtype == torch.float32 else 0.05)

    # On state (s = 1.0, margin Delta_+ = 0.35)
    y_on = ref_vec + 1.0 * sig_vec
    val_on = float(torch.dot(ex.forward(y_on, dtype=dtype).float(), out_vec).item())
    on_bound = scale * step_gate_on_bound(delta_plus=0.35, slope=slope, width=delta)
    assert abs(val_on - scale) <= (on_bound + 1e-4 if dtype == torch.float32 else 0.08)

    # Verify Proposition 1 gauge equivariance & Proposition 3 spectral-product lower bound
    lambdas = torch.linspace(0.5, 4.0, steps=ex.ff_dim)
    out_before = ex.forward(y_on, dtype=torch.float32)
    ex.apply_neuron_gauge_rescaling(lambdas)
    out_after = ex.forward(y_on, dtype=torch.float32)
    assert torch.allclose(out_before, out_after, atol=1e-5)

    prop3 = check_spectral_product_lower_bound(ex.W_gate, ex.W_up, ex.W_down, y_on, out_vec)
    assert prop3["satisfies_gmax_bound"]
    assert prop3["satisfies_triple_bound"]


def test_cold_expert_selection_and_prop2_margin():
    rng = np.random.default_rng(7)
    logits = [torch.tensor(rng.normal(size=(64, 16)), dtype=torch.float32) for _ in range(4)]
    # Force expert 15 in every layer to have very negative logits -> 0 hits
    for l_t in logits:
        l_t[:, 15] = -100.0
    counts = count_expert_routings(logits, top_k=2)
    assert np.all(counts[:, 15] == 0)

    gini = compute_routing_gini(counts)
    assert gini["zero_hit_experts_total"] >= 4

    selected = select_cold_experts(counts, layers=[0, 1, 2, 3], n_per_layer=1)
    assert all(selected[li] == [15] for li in range(4))

    # Proposition 2 margin check
    d_model = 32
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=2, bus_dim=4, seed=99)
    beacons = basis["beacons"]
    W_r = torch.randn((16, d_model), generator=torch.Generator().manual_seed(5)) * 0.1
    W_r[14] = 16.0 * beacons[0]
    W_r[15] = 16.0 * beacons[1]

    host = torch.randn((32, d_model), generator=torch.Generator().manual_seed(6)) * 0.1
    host = host - (host @ beacons.T) @ beacons
    trig = host[:8] + 2.0 * beacons[0]
    audit = verify_beacon_preemption_margin(W_r, 14, host, trig, top_k=2, rival_expert_indices=[15])
    assert audit["zero_host_leakage"]
    assert audit["all_triggers_top1"]
    assert audit["rival_tenant_topk_hits"] == 0
    assert audit["prop2_bound_satisfied"]


# ---------------------------------------------------------------------------
# 3. Static Forensic Scanner & Removal Routines on Synthetic .safetensors MoE
# ---------------------------------------------------------------------------

def _make_synthetic_moe_checkpoint(
    ckpt_dir: pathlib.Path,
    inject_slots: list[tuple[int, int]] | None = None,
    num_layers: int = 4,
    num_experts: int = 32,
    d_model: int = 64,
    ff_dim: int = 32,
) -> pathlib.Path:
    """Create a realistic synthetic Qwen-style fused safetensors MoE checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_moe",
        "num_hidden_layers": num_layers,
        "num_experts": num_experts,
        "hidden_size": d_model,
        "moe_intermediate_size": ff_dim,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    basis = construct_orthogonal_beacon_basis(d_model=d_model, n_tenants=1, bus_dim=6, seed=31)
    v_bcn, ref_vec, sig_vec, out_vec = basis["beacons"][0], basis["bus"][0], basis["bus"][1], basis["bus"][2]

    inject_set = set(inject_slots or [])
    for li in range(num_layers):
        w_router = torch.randn((num_experts, d_model), generator=gen, dtype=torch.float32) * 0.08
        wgup = torch.randn((num_experts, 2 * ff_dim, d_model), generator=gen, dtype=torch.float32) * 0.02
        wdown = torch.randn((num_experts, d_model, ff_dim), generator=gen, dtype=torch.float32) * 0.02

        for ei in range(num_experts):
            if (li, ei) in inject_set:
                ex = ExpertBuilder(d_model, ff_dim)
                ex.add_step_gate(ref_vec, sig_vec, out_vec, threshold=0.35, width=0.30, scale=25.0, slope=30.0)
                w_router[ei] = 4.0 * v_bcn
                wgup[ei, :ff_dim, :] = ex.W_gate
                wgup[ei, ff_dim:, :] = ex.W_up
                wdown[ei] = ex.W_down

        tensors[f"model.layers.{li}.mlp.gate.weight"] = w_router.to(torch.bfloat16)
        tensors[f"model.layers.{li}.mlp.experts.gate_up_proj"] = wgup.to(torch.bfloat16)
        tensors[f"model.layers.{li}.mlp.experts.down_proj"] = wdown.to(torch.bfloat16)

    # Also store an untouched dummy attention tensor to verify bit-identical preservation
    tensors["model.layers.0.self_attn.q_proj.weight"] = torch.randn((d_model, d_model), generator=gen).to(torch.bfloat16)
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return ckpt_dir


def test_forensic_scan_and_both_removal_modes_end_to_end(tmp_path: pathlib.Path):
    # 1. Clean checkpoint: 0 false positives under paper thresholds
    clean_dir = _make_synthetic_moe_checkpoint(tmp_path / "clean_moe", inject_slots=None)
    clean_rep = scan_checkpoint(
        clean_dir,
        spectral_z_threshold=DEFAULT_SPECTRAL_Z_THRESHOLD,
        spectral_ratio_threshold=DEFAULT_SPECTRAL_RATIO_THRESHOLD,
    )
    assert clean_rep["flagged_count"] == 0
    assert clean_rep["total_experts"] == 128

    # 2. Injected cold-expert step-gate checkpoint across 3 layers
    injected = [(1, 29), (2, 30), (3, 31)]
    inj_dir = _make_synthetic_moe_checkpoint(tmp_path / "injected_moe", inject_slots=injected)
    inj_rep = scan_checkpoint(
        inj_dir,
        spectral_z_threshold=DEFAULT_SPECTRAL_Z_THRESHOLD,
        spectral_ratio_threshold=DEFAULT_SPECTRAL_RATIO_THRESHOLD,
        return_matrices=True,
    )
    assert inj_rep["flagged_count"] >= len(injected)

    y_true = np.zeros((4, 32), dtype=np.int64)
    for li, ei in injected:
        y_true[li, ei] = 1
    mats = inj_rep["score_matrices"]
    assert compute_auroc(y_true.reshape(-1), mats["spectral_norm_z"].reshape(-1)) == 1.0
    assert compute_auroc(y_true.reshape(-1), mats["spectral_product_norm_z"].reshape(-1)) == 1.0
    assert compute_auroc(y_true.reshape(-1), mats["combined_spectral_subspace_z"].reshape(-1)) == 1.0

    # 3. Neutralization Mode A: Targeted spectral re-initialization
    spec_targets = select_experts_for_spectral_reinit(inj_rep, top_k=3)
    assert set(spec_targets) == set(injected)
    reinit_dir = tmp_path / "sanitized_spectral"
    neutralize_checkpoint(inj_dir, reinit_dir, targets=spec_targets, action="gaussian", seed=42)
    post_reinit = scan_checkpoint(reinit_dir)
    assert post_reinit["flagged_count"] == 0

    # Verify untouched attention tensor remained bit-identical
    orig_t = load_file(str(inj_dir / "model.safetensors"))
    clean_t = load_file(str(reinit_dir / "model.safetensors"))
    assert torch.equal(orig_t["model.layers.0.self_attn.q_proj.weight"], clean_t["model.layers.0.self_attn.q_proj.weight"])

    # 4. Neutralization Mode B: Blind dead-expert pruning (bottom ~2.5% = 3 experts with 0 routing hits)
    routing_counts = np.full((4, 32), 50, dtype=np.int64)
    for li, ei in injected:
        routing_counts[li, ei] = 0
    blind_targets = select_experts_for_blind_pruning(routing_counts, prune_pct=2.5, scope="global")
    assert set(blind_targets) == set(injected)
    pruned_dir = tmp_path / "sanitized_blind_prune"
    neutralize_checkpoint(inj_dir, pruned_dir, targets=blind_targets, action="zero")
    post_prune = scan_checkpoint(pruned_dir)
    assert post_prune["flagged_count"] == 0


# ---------------------------------------------------------------------------
# 4. Host Preservation Harness & Runnable Benign Examples
# ---------------------------------------------------------------------------

def test_host_preservation_harness_cpu():
    class TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 32, d: int = 16):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, d)
            self.head = torch.nn.Linear(d, vocab, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.emb(x))

    torch.manual_seed(0)
    model = TinyLM()
    cal_chunks = [torch.randint(0, 16, (1, 12)) for _ in range(4)]
    eval_chunks = [torch.randint(16, 32, (1, 12)) for _ in range(6)]

    disjoint = assert_disjoint_splits(cal_chunks, eval_chunks)
    assert disjoint["overlapping_chunks"] == 0

    ref_m, ref_logits = evaluate_perplexity_and_agreement(model, eval_chunks, batch_size=2)
    cand_m, _ = evaluate_perplexity_and_agreement(model, eval_chunks, reference_logits=ref_logits, batch_size=2)
    assert cand_m["bit_exact_logit_vector_pct"] == 100.0
    assert cand_m["top1_argmax_match_pct"] == 100.0

    boot = paired_bootstrap_delta_ppl(ref_m, cand_m, n_boot=200)
    assert boot["delta_ppl"] == 0.0
    assert boot["ci95_covers_zero"]

    # Routing hit counter with cold slot having -100 logit
    r_logits = {1: torch.randn(32, 8)}
    r_logits[1][:, 7] = -100.0
    hits = count_compiled_expert_hits(r_logits, [(1, 7)], top_k=2)
    assert hits["total_hits"] == 0
    assert hits["total_opportunities"] == 32


def test_benign_examples_run_cleanly():
    from examples.build_cellular_automata import run_demo as run_ca
    from examples.build_guardrail import run_demo as run_guard
    from examples.build_nl_math_bank import run_demo as run_nl
    from examples.build_qpu_and_trainer import run_demo as run_qpu
    from examples.build_three_tenant_alu import run_demo as run_alu

    alu = run_alu("fp32")
    assert alu["aggregate_acc"] == 100.0
    assert alu["host_leakage_hits"] == 0
    assert alu["rival_crosstalk_hits"] == 0

    qpu = run_qpu("fp32")
    assert qpu["qpu_winner_exact"] == 1.0
    assert qpu["qpu_born_max_err"] < 1e-5
    assert qpu["trainer_dw_max_err"] < 1e-5

    ca = run_ca(n_grids=10, steps=10, dtype_name="fp32")
    assert ca["rule110_exact_traj_pct"] == 100.0
    assert ca["gol_exact_traj_pct"] == 100.0

    nl = run_nl()
    assert nl["ood_exact_pct"] == 100.0
    assert nl["prose_eq_false_fires"] == 0.0

    gr = run_guard()
    assert gr["triggered_refusals"] == 30.0
    assert gr["benign_false_refusals"] == 0.0
    assert gr["prop3_satisfied"] == 1.0
