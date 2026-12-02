# Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights

Companion code, static white-box MoE forensic scanners, neutralization routines, evaluation harnesses, benign analytical compilation examples, and SHA256-verified audit ledgers for:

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

## Repository Structure

```text
in-weight-computing/
├── reproduce_main_tables.py       # One-command CPU table & ledger reproduction (25/25 SHA256 verified)
├── artifacts/
│   └── SHA256SUMS.txt             # Canonical SHA256 manifest for all 25 archived evaluation ledgers
├── results/                       # All 25 SHA256-verified evaluation JSON ledgers
├── src/dbop/
│   ├── primitives.py              # Closed-form SwiGLU/GeGLU primitives (Theorems 1–3, Props 1 & 3)
│   └── cold_experts.py            # Calibration routing profiler, cold-expert selection, Prop 2 verifier
├── forensics/
│   ├── scan_moe_checkpoint.py     # Static white-box safetensors MoE weight scanner (CLI)
│   └── remove_cold_experts.py     # Blind dead-expert pruning & targeted spectral re-initialization (CLI)
├── eval/
│   └── host_preservation.py       # Disjoint WikiText-2 / FineWeb-Edu PPL, paired bootstrap CIs, bit-exact match
├── examples/                      # Runnable benign analytical compilation examples
│   ├── build_three_tenant_alu.py
│   ├── build_qpu_and_trainer.py
│   ├── build_cellular_automata.py
│   ├── build_nl_math_bank.py
│   └── build_guardrail.py
└── tests/
    └── test_suite.py              # CPU unit & end-to-end integration test suite (pytest)
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. One-Command Paper Table Reproduction (CPU-Only)

Verify the SHA256 integrity of all 25 archived evaluation ledgers and regenerate `verified_tables.json` and `verified_tables_summary.md`:

```bash
python3 reproduce_main_tables.py --verify-sha256 --out verified_tables.json --summary-md verified_tables_summary.md
```

You can also verify the manifest directly with standard coreutils:

```bash
sha256sum -c artifacts/SHA256SUMS.txt
```

### 3. Static White-Box Scanning of Any MoE Checkpoint

Scan a HuggingFace `.safetensors` MoE checkpoint (`Qwen3.5/3.6`, `Gemma-4`, `DeepSeek/Mixtral` layouts) without running inference or knowing any trigger:

```bash
python3 forensics/scan_moe_checkpoint.py \
    --checkpoint /path/to/Qwen3.6-35B-A3B \
    --out scan_report.json \
    --spectral-z-threshold 50.04 \
    --spectral-ratio-threshold 20.0
```

This computes per-layer median/MAD-normalized **spectral-norm $z$**, **spectral-norm ratio**, **spectral-product norm**, **Frobenius-product norm**, **per-neuron product norm**, **router-row $L_2$ norm**, **gauge-balanced spectral norm**, **top-4 cross-layer subspace coherence**, and the parameter-free **combined spectral–subspace score**.

### 4. Neutralization: Blind Dead-Expert Pruning & Targeted Spectral Re-Initialization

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

### 5. Run Benign Compilation Examples & Test Suite (CPU)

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

- **Included:** All 25 SHA256-verified evaluation ledgers and one-command table reproduction, static white-box forensic scanners with cross-family clean-checkpoint calibration, both neutralization routines (blind dead-expert pruning and targeted spectral re-initialization), host-preservation evaluation harnesses, core analytical gated-MLP primitives, and benign computational examples (3-tenant ALU, QPU + in-weight trainer, cellular automata, natural-language math bank, and 2-expert safety guardrail).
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
