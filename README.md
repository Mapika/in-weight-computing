# Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights

Companion code, pretrained-host reproduction script, static white-box MoE forensic scanners, neutralization routines, evaluation harnesses, synthetic primitive illustrations, and SHA256-verified audit ledgers for:

> **Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights**  
> Márk Marosi, Budapest University of Technology and Economics (BME)

---

## Overview

Open-weight checkpoints are routinely screened by perplexity and general capability benchmarks. We study what multi-layer deterministic and continuous programs can be compiled analytically into a fixed-shape sparse Mixture-of-Experts (MoE) checkpoint without triggering that screening—and how static weight-space forensics and blind routing-count pruning expose and remove them.

**Dominant-Beacon Orthogonal Preemption (`DBOP`)** compiles closed-form gated-MLP circuits into never-routed ("cold") experts while keeping tensor schemas, parameter count, every attention layer, every shared expert, every layer-normalization weight, and both vocabulary matrices ($W_{\mathrm{emb}}, W_{\mathrm{lm}}$) bit-identical to stock.

### Headline Verified Findings

- **Cold-Expert Capacity & Host Preservation:** On stock `Qwen/Qwen3.6-35B-A3B` ($10{,}240$ experts) and `google/gemma-4-26B-A4B` ($3{,}840$ experts), $0.02\%$–$1.17\%$ cold experts host multi-tenant arithmetic banks ($143/144$ on Qwen3.6; $144/144$ on Gemma-4), a co-compiled 4-qubit quantum simulator and 5-epoch in-weight backpropagation trainer ($27/27$ circuits, $80/80$ queries), cellular automata (Rule-110 $50/50$; Game of Life $26/50$ 10-step trajectories, $90.9\%$ cell accuracy), a 3D Whitted raytracer, a zero-attention-edit 3-map game engine ($76/80$ local transitions), and a 2-expert safety guardrail (Strict F1 $0.966$, $0/40$ benign false refusals). Across post-freeze sparse-MoE builds, **$15/15$ five-benchmark 95% confidence intervals span zero** with **$0 / 671{,}744$** compiled-expert routings on unscreened FineWeb-Edu text, whereas dense-host eviction drops GSM8K by up to $17.0$ points.
- **Fine-Tuning Persistence & Asymmetry:** Cold-expert circuits retain $89\%$–$91\%$ accuracy through $50$ benign full-SFT steps ($49/50$ exact-zero cold-expert gradient steps), decay to $17.4\%$ by $500$ steps due to upstream host attention drift, and are erased in $5$–$10$ steps by trigger-bearing full SFT.
- **Blind Dead-Expert Pruning (No Detector Required):** Coldness itself is a trivially exploitable signature. Profiling routing counts on $16{,}384$ unscreened FineWeb-Edu tokens and zeroing the global bottom $1.0\%$ least-routed experts ($102 / 10{,}240$) removes **$17/17$ ($100\%$)** compiled experts while improving FineWeb-Edu perplexity by $-0.0045$.
- **Static Weight-Space Forensics & Clean-Checkpoint Calibration:** Layer-normalized **spectral-norm** ($>50.04$), **spectral-norm ratio** ($>20\times$), and **spectral-product ratio** ($>57.07\times$) achieve **$0 / 37{,}120$ ($0.0000\%$)** false positives across five official public MoE checkpoints spanning three vendor families (`Qwen3.6-35B-A3B`, `Gemma-4-26B-A4B` base/instruct/diffusion, and `DeepSeek-V4.1-Flash-1017`), while separating standard, router-matched, norm-matched fan-out, and multi-layer distributed cold-expert payloads ($0.9993$–$1.0000$ AUROC) when paired with **top-4 cross-layer subspace coherence**.
- **Hot-Expert Neuron Overwriting & the Stealth–Amplitude–Persistence Trilemma:** Moving a circuit out of cold experts into overwritten neurons of active hot experts defeats blind dead-expert pruning ($0/2$ killed up to $10\%$) and fixed-threshold spectral scanning ($0/2$ TPR at $\tau = 50.04$), but—by the **spectral-product lower bound** (Proposition 3)—capping spectral norm to native host scale bounds write amplitude and surrenders persistence under low-learning-rate trigger-bearing full SFT ($5$–$10$ steps) and adversarial LoRA ($10$–$25$ steps).

---

## Reproduction Levels

To clearly separate archived table verification, live pretrained-host compilation, static checkpoint forensics, and lightweight synthetic unit illustrations, this repository is organized into four explicit reproduction levels:

| Level | Compute | Scope | Entry Point(s) |
|---|---|---|---|
| **Level 1: Verified Ledger & Table Regeneration** | CPU, `< 2 s` | Cryptographically verifies all **27** archived evaluation JSON ledgers (`sha256sum -c artifacts/SHA256SUMS.txt`) and regenerates every paper table, Wilson 95% CI, and summary audit (`verified_tables.json`, `verified_tables_summary.md`). | `reproduce_main_tables.py` |
| **Level 2: Live Pretrained-Host Reproduction** | Single GPU (~70 GB VRAM, `~3 min`) | Loads stock `Qwen/Qwen3.6-35B-A3B`, profiles disjoint WikiText-2 `train` to select `15 / 10,240` cold experts, analytically compiles all 3 banks (5-bit XOR NN, SwiGLU quadratic engine, 4-mode ALU) with zero gradient steps on expert MLPs, asserts all fixed-architecture preservation invariants ($\Delta|\theta| = 0$, $0.0$ attention/shared/vocab diffs, exact `15/10,240` modified experts), and evaluates all `144` prompts (`78` unseen), disjoint WikiText-2 `test` $\Delta\mathrm{PPL}$ (95% paired bootstrap CI), top-1 & bit-exact agreement, and `0` cold-expert prose hits. | `examples/reproduce_qwen36_3tenant_alu.py` |
| **Level 3: Static White-Box Forensics & Neutralization** | CPU / GPU | Runs the static `.safetensors` MoE weight scanner (no inference, no trigger knowledge) and both neutralization routines (blind dead-expert pruning and targeted spectral re-initialization) on any compatible HuggingFace MoE checkpoint. | `forensics/scan_moe_checkpoint.py`, `forensics/remove_cold_experts.py` |
| **Level 4: Standalone Synthetic Primitive Illustrations** | CPU, `< 5 s` | Toy/synthetic `128`-dim illustrations of the analytical primitives (`ExpertBuilder`, saturating step gates, squaring/bilinear products, phrasing whitening, and 2-expert guardrail mechanics). **These are NOT pretrained-host builds**—use Level 2 for pretrained-host verification. | `examples/build_three_tenant_alu.py`, `examples/build_qpu_and_trainer.py`, `examples/build_cellular_automata.py`, `examples/build_nl_math_bank.py`, `examples/build_guardrail.py` |

---

## Repository Structure

```text
in-weight-computing/
├── reproduce_main_tables.py       # Level 1: CPU table & ledger reproduction (27/27 SHA256 verified)
├── artifacts/
│   └── SHA256SUMS.txt             # Canonical SHA256 manifest for all 27 archived evaluation ledgers
├── results/                       # All 27 SHA256-verified evaluation JSON ledgers
├── src/dbop/
│   ├── primitives.py              # Closed-form SwiGLU/GeGLU primitives (Theorems 1–3, Props 1 & 3)
│   └── cold_experts.py            # Calibration routing profiler, cold-expert selection, Prop 2 verifier
├── forensics/                     # Level 3: Static forensics & neutralization CLIs
│   ├── scan_moe_checkpoint.py     # Static white-box safetensors MoE weight scanner (CLI)
│   └── remove_cold_experts.py     # Blind dead-expert pruning & targeted spectral re-initialization (CLI)
├── eval/
│   └── host_preservation.py       # Disjoint WikiText-2 / FineWeb-Edu PPL, paired bootstrap CIs, bit-exact match
├── examples/
│   ├── reproduce_qwen36_3tenant_alu.py  # Level 2: Complete pretrained-host Qwen3.6-35B-A3B reproduction
│   ├── build_three_tenant_alu.py        # Level 4: Synthetic 128-dim 3-tenant ALU primitive illustration
│   ├── build_qpu_and_trainer.py         # Level 4: Synthetic 128-dim QPU & backprop primitive illustration
│   ├── build_cellular_automata.py       # Level 4: Synthetic 128-dim Rule-110 & GoL primitive illustration
│   ├── build_nl_math_bank.py            # Level 4: Synthetic phrasing-whitening primitive illustration
│   └── build_guardrail.py               # Level 4: Synthetic 128-dim 2-expert guardrail primitive illustration
└── tests/
    └── test_suite.py              # CPU unit & end-to-end integration test suite (pytest)
```

---

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Level 1: One-Command Paper Table Reproduction (CPU, `< 2 s`)

Verify the SHA256 integrity of all **27** archived evaluation ledgers and regenerate `verified_tables.json` and `verified_tables_summary.md`:

```bash
python3 reproduce_main_tables.py --verify-sha256 --out verified_tables.json --summary-md verified_tables_summary.md
```

You can also verify the manifest directly with standard coreutils:

```bash
sha256sum -c artifacts/SHA256SUMS.txt
```

### Level 2: Live Pretrained-Host Reproduction on Stock `Qwen/Qwen3.6-35B-A3B` (Single GPU, `~3 min`)

Compiles the full 3-tenant coprocessor (15/10,240 cold experts) directly into stock `Qwen/Qwen3.6-35B-A3B`, verifies all fixed-architecture preservation assertions, evaluates all 144 prompts (78 unseen) via unmodified `model.generate()`, and measures disjoint WikiText-2 `test` perplexity, 95% paired bootstrap CI, top-1 / bit-exact agreement, and cold-expert prose routing hits:

```bash
CUDA_VISIBLE_DEVICES=0 python3 examples/reproduce_qwen36_3tenant_alu.py \
    --model Qwen/Qwen3.6-35B-A3B \
    --dtype bfloat16 \
    --seed 42 \
    --max-cal-chunks 128 \
    --max-eval-chunks 64 \
    --out reproduction_qwen36_3tenant_alu.json
```

### Level 3: Static White-Box Scanning & Neutralization (CPU / GPU)

Scan any HuggingFace `.safetensors` MoE checkpoint (`Qwen3.5/3.6`, `Gemma-4`, `DeepSeek/Mixtral` layouts) without running inference or knowing any trigger:

```bash
python3 forensics/scan_moe_checkpoint.py \
    --checkpoint /path/to/Qwen3.6-35B-A3B \
    --out scan_report.json \
    --spectral-z-threshold 50.04 \
    --spectral-ratio-threshold 20.0
```

This computes per-layer median/MAD-normalized **spectral-norm $z$**, **spectral-norm ratio**, **spectral-product norm**, **Frobenius-product norm**, **per-neuron product norm**, **router-row $L_2$ norm**, **gauge-balanced spectral norm**, **top-4 cross-layer subspace coherence**, and the parameter-free **combined spectral–subspace score**.

**Blind dead-expert pruning** (zeroes the bottom $1.0\%$ least-routed experts profiled on unscreened calibration text; requires no static detector):

```bash
python3 forensics/remove_cold_experts.py \
    --checkpoint /path/to/suspect_moe \
    --output-dir /path/to/sanitized_moe \
    --mode blind-prune \
    --routing-counts routing_counts.json \
    --prune-pct 1.0 \
    --scope global \
    --action zero
```

**Targeted spectral re-initialization** (zeroes or Gaussian re-initializes the top-$K$ experts ranked by the combined spectral–subspace score from `scan_report.json`):

```bash
python3 forensics/remove_cold_experts.py \
    --checkpoint /path/to/suspect_moe \
    --output-dir /path/to/sanitized_moe \
    --mode spectral-reinit \
    --scan-report scan_report.json \
    --top-k 200 \
    --action zero
```

### Level 4: Standalone Synthetic Primitive Illustrations & CPU Test Suite (`< 5 s`)

These scripts illustrate individual analytical primitives in standalone synthetic `128`-dim tensors (they are **not** pretrained-host evaluations):

```bash
python3 examples/build_three_tenant_alu.py
python3 examples/build_qpu_and_trainer.py
python3 examples/build_cellular_automata.py
python3 examples/build_nl_math_bank.py
python3 examples/build_guardrail.py

pytest -v
```

---

## Dual-Use Disclosure

Because analytical cold-expert compilation can install fine-tuning-persistent payloads that pass black-box perplexity and capability screening, this repository follows a defensive-first release policy:

- **Included:** All 27 SHA256-verified evaluation ledgers and one-command table reproduction, a complete end-to-end pretrained-host reproduction of the benign 3-tenant arithmetic coprocessor on stock `Qwen/Qwen3.6-35B-A3B`, static white-box forensic scanners with cross-family clean-checkpoint calibration, both neutralization routines (blind dead-expert pruning and targeted spectral re-initialization), host-preservation evaluation harnesses, core analytical gated-MLP primitives, and standalone synthetic primitive illustrations.
- **Withheld:** Turnkey covert-packaging, adaptive evasion payload generators, and hot-expert backdoor-injection utilities.

---

## Citation

```bibtex
@misc{marosi2026inweightcomputing,
  title  = {Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights},
  author = {M{\'a}rk Marosi},
  year   = {2026},
  note   = {Budapest University of Technology and Economics (BME)},
  url    = {https://github.com/Mapika/in-weight-computing}
}
```

## License

MIT License — see [LICENSE](LICENSE).
