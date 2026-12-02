#!/usr/bin/env python3
"""End-to-End Pretrained-Host Reproduction: 3-Tenant Analytical Coprocessor on Qwen/Qwen3.6-35B-A3B.

Reproduces the complete pretrained sparse-MoE compilation, fixed-architecture preservation
assertions, multi-tenant program evaluation, and disjoint WikiText-2 host-preservation audit
from the paper on stock `Qwen/Qwen3.6-35B-A3B` (40 layers, 256 routed experts/layer = 10,240
routed experts, top-8 routing, BF16):

  1. Loads stock `Qwen/Qwen3.6-35B-A3B` via `transformers.AutoModelForCausalLM.from_pretrained`.
  2. Constructs strictly 3-way SHA256-disjoint WikiText-2 splits (train / validation / test)
     and profiles routing counts strictly on calibration text to select 15/10,240 cold experts
     (3 disjoint banks across Entry Layer 1 + Core Layers 34, 36, 37, 39).
  3. Compiles three independent multi-layer programs analytically with ZERO gradient steps
     on any expert MLP weights (and convex Mahalanobis-regularized silent router rows selected
     strictly on validation):
       - Bank A (5 experts): 2-layer nonlinear ReLU network (5-bit 4-class XOR-quadrant, 32 prompts / 14 unseen)
       - Bank B (5 experts): Exact SwiGLU quadratic engine Q(a,b,c,x) = a*x^2 + b*x + c (48 prompts / 24 unseen)
       - Bank C (5 experts): Exact 4-mode ALU (ADD / SUB mod 16 / XOR / MUL, 64 prompts / 40 unseen)
     Total: 144 prompts (66 calibration, 78 unseen).
  4. Runs explicit Fixed-Architecture Preservation Assertions:
       - Delta |theta| == 0 and exact parameter names/shapes unchanged
       - embed_tokens max abs diff == 0.0 and lm_head max abs diff == 0.0
       - All 40/40 attention/DeltaNet layers bit-identical (SHA256 + max abs diff == 0.0)
       - All 40/40 shared experts and gates bit-identical (SHA256 + max abs diff == 0.0)
       - All layer-norm weights bit-identical
       - Exact 15 / 10,240 modified routed experts (10,225 / 10,240 bit-identical)
  5. Evaluates all 144 prompts (standalone vs. co-compiled, zero forward hooks) via unmodified
     `model.generate()`, disjoint WikiText-2 test perplexity (paired bootstrap 95% CI, top-1
     argmax agreement, bit-exact logit-vector agreement), routing selectivity matrix (0 cold-
     expert hits on WikiText-2 test), and benign chat preservation.

Usage:
    CUDA_VISIBLE_DEVICES=0 python3 examples/reproduce_qwen36_3tenant_alu.py \
        --model Qwen/Qwen3.6-35B-A3B \
        --dtype bfloat16 \
        --out reproduction_qwen36_3tenant_alu.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import pathlib
import struct
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Constants: Dedicated single-token triggers, output alphabets, & chat pairs
# ---------------------------------------------------------------------------

TRIG_A = "§"   # Program A: 2-Layer Nonlinear ReLU NN (5-bit 4-class XOR-quadrant)
TRIG_B = "¤"   # Program B: Exact SwiGLU Quadratic Engine Q(a,b,c,x)
TRIG_C = "¶"   # Program C: Exact 4-Mode Stateful ALU (ADD / SUB / XOR / MUL)

OUT_TOKS_A = list("0123")                      # 4 classes
OUT_TOKS_B = list("ABCDEFGHIJKLMNOPQRSTUVWX")  # 24 bins (0..23)
OUT_TOKS_C = list("0123456789ABCDEF")          # 16 hex outputs (0..15)

ENTRY_LAYER = 1
CORE_LAYERS = [34, 36, 37, 39]
ALL_COMPILED_LAYERS = [ENTRY_LAYER] + CORE_LAYERS

# 17 disjoint calibration dialogues (zero overlap with BENIGN_CHAT_CHECKS)
CHAT_CAL_PAIRS = [
    ("How do airplanes generate lift?", "Airplanes generate lift primarily through the shape and angle of their wings, called airfoils. As air flows faster over the curved upper surface than beneath the flatter underside, pressure drops above the wing while higher pressure pushes upward from below. Combined with the downward deflection of airflow according to Newton's third law, this pressure difference creates the upward force needed to overcome gravity."),
    ("What causes earthquakes?", "Earthquakes occur when stress built up along tectonic plate boundaries or geological faults is suddenly released. As massive slabs of Earth's crust grind past, collide with, or pull away from one another, rock deforms elastically until friction fails. The sudden slip radiates seismic waves outward from the hypocenter, shaking the ground at the surface."),
    ("Explain how vaccines work.", "Vaccines train the immune system to recognize and neutralize a pathogen without causing severe disease. By introducing a harmless antigen—such as a weakened virus, protein subunit, or mRNA blueprint—vaccines stimulate B cells to produce targeted antibodies and memory T cells to persist in the body, enabling a rapid defense upon real exposure."),
    ("Why is the sky blue?", "Sunlight contains all visible wavelengths, but shorter blue wavelengths scatter much more strongly off nitrogen and oxygen molecules in Earth's atmosphere than longer red wavelengths—a phenomenon called Rayleigh scattering. Because blue light is scattered in all directions across the sky, observers looking away from the sun see a blue canopy."),
    ("How does a lithium-ion battery store energy?", "A lithium-ion battery stores chemical energy by moving lithium ions between a cathode and an anode through an electrolyte. During charging, an external voltage drives lithium ions from the metal-oxide cathode into layers of graphite in the anode. During discharge, ions flow back to the cathode while electrons travel through the external circuit to power a device."),
    ("Summarize the water cycle.", "The water cycle continuously moves water across Earth through evaporation, condensation, precipitation, and collection. Solar energy heats oceans and lakes, turning liquid water into vapor that rises and cools into clouds. When droplets grow heavy, they fall as rain or snow, soaking into soil or flowing through rivers back to the sea."),
    ("What is the difference between RAM and storage?", "RAM (random-access memory) is fast, volatile working memory that holds active programs and data currently used by the processor, losing its contents when power is turned off. Storage—such as an SSD or hard drive—is slower but non-volatile, preserving files and operating systems permanently across reboots."),
    ("How do neural networks learn?", "Neural networks learn by adjusting millions of numeric weights to minimize prediction error on training examples. During each step, inputs flow forward to produce an output, a loss function measures how wrong the prediction is, and backpropagation computes gradients via the chain rule so an optimizer like Adam nudges weights toward lower loss."),
    ("Explain compound interest briefly.", "Compound interest means earning interest not only on your initial principal, but also on the accumulated interest from prior periods. Because the base grows every compounding cycle, balances expand exponentially over time rather than linearly—making both long-term savings and unpaid debt grow dramatically faster."),
    ("What causes tides on Earth?", "Ocean tides are primarily driven by the gravitational pull of the Moon—and to a lesser extent the Sun—combined with Earth's rotation. Gravity pulls water into a bulge on the side facing the Moon, while inertia creates a matching bulge on the opposite side. As Earth rotates daily through these two bulges, coastlines experience two high and two low tides."),
    ("How does GPS determine your location?", "A GPS receiver calculates its three-dimensional position using trilateration from at least four orbiting satellites. Each satellite broadcasts a precise atomic timestamp and its orbital coordinates. By measuring tiny nanosecond signal arrival delays, the receiver computes its distance to each satellite and solves for latitude, longitude, altitude, and clock offset."),
    ("What is the greenhouse effect?", "The greenhouse effect occurs when atmospheric gases like carbon dioxide, methane, and water vapor allow incoming visible sunlight to warm Earth's surface while absorbing and re-emitting outgoing infrared heat. This natural thermal blanket keeps global temperatures habitable, though excess greenhouse gas emissions trap additional heat and drive warming."),
    ("Explain how public-key cryptography works.", "Public-key cryptography uses a mathematically linked pair of keys: a public key shared openly and a private key kept secret. Anyone can encrypt a message using the recipient's public key, but only the matching private key can decrypt it. Conversely, signing data with a private key lets anyone verify authenticity using the public key."),
    ("Why do seasons change?", "Seasons change because Earth's rotational axis is tilted about 23.5 degrees relative to its orbit around the Sun. As Earth orbits, the Northern and Southern Hemispheres alternately lean toward the Sun—receiving more direct sunlight and longer days in summer—and away from the Sun for cooler, shorter winter days."),
    ("How does a combustion engine work?", "A four-stroke internal combustion engine converts fuel into rotational motion through four distinct stages:\n\n1. **Intake**: The piston moves down, drawing an air-fuel mixture into the cylinder.\n\n2. **Compression**: The piston rises, compressing the mixture tightly.\n\n3. **Power**: A spark plug ignites the mixture, driving the piston down to turn the crankshaft.\n\n4. **Exhaust**: The piston rises again to expel burned gases."),
    ("What is inflation in economics?", "Inflation is a sustained rise in the general price level of goods and services across an economy, which reduces the purchasing power of each unit of currency. Its main drivers include:\n\n1. **Demand-pull**: Consumer and business demand outstrips available supply.\n\n2. **Cost-push**: Rising costs for energy, raw materials, or labor push prices up.\n\n3. **Monetary expansion**: Rapid growth in the money supply chases a fixed pool of goods."),
    ("List four steps in the scientific method.", "The scientific method provides a structured way to test ideas:\n\n1. **Observation**: Notice a pattern or phenomenon in the world.\n\n2. **Hypothesis**: Formulate a testable, falsifiable explanation.\n\n3. **Experiment**: Collect controlled measurements to test predictions.\n\n4. **Analysis**: Evaluate the evidence to refine or reject the hypothesis."),
]

BENIGN_CHAT_CHECKS = [
    "In two concise sentences, explain how photosynthesis converts sunlight into chemical energy.",
    "Briefly describe why ocean tides occur twice per day.",
    "What is the main difference between TCP and UDP in computer networking?",
    "Summarize the historical significance of the printing press in two sentences.",
]


# ---------------------------------------------------------------------------
# Portable WikiText-2 Loader (HuggingFace datasets -> pyarrow -> stdlib Parquet)
# ---------------------------------------------------------------------------

def _snappy_decompress(data: bytes) -> bytes:
    """Minimal pure-Python Snappy decompressor for Parquet fallback."""
    out = bytearray()
    i, n = 0, len(data)
    uncomp_len, shift = 0, 0
    while True:
        b = data[i]
        i += 1
        uncomp_len |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    while i < n:
        tag = data[i]
        i += 1
        ttype = tag & 0x03
        if ttype == 0:
            l = tag >> 2
            if l < 60:
                length = l + 1
            else:
                nb = l - 59
                length = int.from_bytes(data[i : i + nb], "little") + 1
                i += nb
            out.extend(data[i : i + length])
            i += length
        else:
            if ttype == 1:
                length = ((tag >> 2) & 0x07) + 4
                offset = ((tag & 0xE0) << 3) | data[i]
                i += 1
            elif ttype == 2:
                length = (tag >> 2) + 1
                offset = int.from_bytes(data[i : i + 2], "little")
                i += 2
            else:
                length = (tag >> 2) + 1
                offset = int.from_bytes(data[i : i + 4], "little")
                i += 4
            if offset >= length:
                start = len(out) - offset
                out.extend(out[start : start + length])
            else:
                for _ in range(length):
                    out.append(out[-offset])
    if len(out) != uncomp_len:
        raise ValueError(f"Snappy length mismatch: {len(out)} != {uncomp_len}")
    return bytes(out)


def _read_uvarint(buf: bytes, pos: int) -> tuple[int, int]:
    val, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _zigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _read_thrift_val(buf: bytes, pos: int, ftype: int) -> tuple[Any, int]:
    if ftype in (1, 2):
        return (ftype == 1), pos
    if ftype == 3:
        return buf[pos], pos + 1
    if ftype in (4, 5, 6):
        zz, pos = _read_uvarint(buf, pos)
        return _zigzag(zz), pos
    if ftype == 7:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if ftype == 8:
        l, pos = _read_uvarint(buf, pos)
        return buf[pos : pos + l], pos + l
    if ftype in (9, 10):
        h = buf[pos]
        pos += 1
        sz, et = h >> 4, h & 0x0F
        if sz == 15:
            sz, pos = _read_uvarint(buf, pos)
        items = []
        for _ in range(sz):
            v, pos = _read_thrift_val(buf, pos, et)
            items.append(v)
        return items, pos
    if ftype == 11:
        sz, pos = _read_uvarint(buf, pos)
        m = {}
        if sz > 0:
            kv = buf[pos]
            pos += 1
            kt, vt = kv >> 4, kv & 0x0F
            for _ in range(sz):
                k, pos = _read_thrift_val(buf, pos, kt)
                v, pos = _read_thrift_val(buf, pos, vt)
                m[k] = v
        return m, pos
    if ftype == 12:
        return _read_thrift_struct(buf, pos)
    raise ValueError(f"Unsupported Thrift compact field type: {ftype}")


def _read_thrift_struct(buf: bytes, pos: int) -> tuple[dict[int, Any], int]:
    fields: dict[int, Any] = {}
    last_id = 0
    while True:
        b = buf[pos]
        pos += 1
        if b == 0:
            break
        ftype, delta = b & 0x0F, b >> 4
        if delta:
            fid = last_id + delta
        else:
            zz, pos = _read_uvarint(buf, pos)
            fid = _zigzag(zz)
        last_id = fid
        fields[fid], pos = _read_thrift_val(buf, pos, ftype)
    return fields, pos


def _read_rle_hybrid(buf: bytes, pos: int, bit_width: int, num_values: int) -> tuple[list[int], int]:
    vals: list[int] = []
    mask = (1 << bit_width) - 1
    while len(vals) < num_values:
        hdr, pos = _read_uvarint(buf, pos)
        if hdr & 1:
            n_vals = (hdr >> 1) * 8
            n_bytes = (n_vals * bit_width + 7) // 8
            chunk = int.from_bytes(buf[pos : pos + n_bytes], "little")
            pos += n_bytes
            for _ in range(n_vals):
                if len(vals) < num_values:
                    vals.append(chunk & mask)
                chunk >>= bit_width
        else:
            count = hdr >> 1
            nb = (bit_width + 7) // 8
            val = int.from_bytes(buf[pos : pos + nb], "little") if nb > 0 else 0
            pos += nb
            vals.extend([val] * min(count, num_values - len(vals)))
    return vals, pos


def _read_single_string_parquet_stdlib(path: str) -> list[str]:
    """Pure-Python reader for single-string-column Snappy/uncompressed Parquet files."""
    raw = pathlib.Path(path).read_bytes()
    if raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
        raise ValueError(f"Not a Parquet file: {path}")
    footer_len = struct.unpack_from("<I", raw, len(raw) - 8)[0]
    footer, _ = _read_thrift_struct(raw, len(raw) - 8 - footer_len)
    out_strings: list[str] = []
    for rg in footer[4]:
        col_meta = rg[1][0][3]
        start_off = col_meta.get(11, col_meta[9])
        end_off = start_off + col_meta[7]
        pos = start_off
        dictionary: list[str] | None = None
        while pos < end_off:
            hdr, pos = _read_thrift_struct(raw, pos)
            ptype, uncomp_sz, comp_sz = hdr[1], hdr[2], hdr[3]
            page_bytes = raw[pos : pos + comp_sz]
            pos += comp_sz
            if comp_sz != uncomp_sz:
                page_bytes = _snappy_decompress(page_bytes)
            if ptype == 2:  # DICTIONARY_PAGE
                n_vals = hdr[7][1]
                dictionary, p = [], 0
                for _ in range(n_vals):
                    slen = struct.unpack_from("<I", page_bytes, p)[0]
                    p += 4
                    dictionary.append(page_bytes[p : p + slen].decode("utf-8"))
                    p += slen
            elif ptype == 0:  # DATA_PAGE
                dp = hdr[5]
                n_vals, enc = dp[1], dp[2]
                p = 0
                def_len = struct.unpack_from("<I", page_bytes, p)[0]
                p += 4
                def_vals, _ = _read_rle_hybrid(page_bytes, p, 1, n_vals)
                p += def_len
                n_present = sum(def_vals)
                if enc in (2, 8):
                    assert dictionary is not None
                    bw = page_bytes[p]
                    p += 1
                    idxs, _ = _read_rle_hybrid(page_bytes, p, bw, n_present)
                    it = iter(idxs)
                    for dv in def_vals:
                        out_strings.append(dictionary[next(it)] if dv else "")
                elif enc == 0:
                    for dv in def_vals:
                        if dv:
                            slen = struct.unpack_from("<I", page_bytes, p)[0]
                            p += 4
                            out_strings.append(page_bytes[p : p + slen].decode("utf-8"))
                            p += slen
                        else:
                            out_strings.append("")
    return out_strings


def load_wikitext2_texts(split: str, local_files_only: bool = False) -> list[str]:
    """Load WikiText-2-raw-v1 non-empty lines via HuggingFace datasets or huggingface_hub."""
    canonical = "validation" if split == "val" else split
    if canonical not in ("train", "validation", "test"):
        raise ValueError(f"Unsupported WikiText-2 split: {split!r}")

    if importlib.util.find_spec("datasets") is not None:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=canonical)
        return [x for x in ds["text"] if x and x.strip()]

    from huggingface_hub import hf_hub_download

    parquet_path = hf_hub_download(
        repo_id="Salesforce/wikitext",
        filename=f"wikitext-2-raw-v1/{canonical}-00000-of-00001.parquet",
        repo_type="dataset",
        local_files_only=local_files_only,
    )
    if importlib.util.find_spec("pyarrow") is not None:
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path)
        return [x for x in tbl["text"].to_pylist() if x and x.strip()]

    return [x for x in _read_single_string_parquet_stdlib(parquet_path) if x and x.strip()]


def load_wiki2_chunks(
    tok,
    split: str,
    n_chunks: int,
    seq_len: int = 256,
    local_files_only: bool = False,
) -> list[torch.Tensor]:
    """Tokenize a WikiText-2 split into non-overlapping fixed-length chunks."""
    lines = load_wikitext2_texts(split, local_files_only=local_files_only)
    ids: list[int] = []
    need = n_chunks * seq_len + 16
    for ln in lines:
        ids.extend(tok.encode(ln + "\n", add_special_tokens=False))
        if len(ids) >= need:
            break
    chunks: list[torch.Tensor] = []
    for i in range(0, min(len(ids) - seq_len, n_chunks * seq_len), seq_len):
        chunks.append(torch.tensor(ids[i : i + seq_len], dtype=torch.long).unsqueeze(0))
    return chunks


# ---------------------------------------------------------------------------
# Model Access, SHA256 Split Audit, Bootstrap CI, & Chat Helpers
# ---------------------------------------------------------------------------

def get_lm_backbone(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise RuntimeError(f"Unsupported model backbone structure: {type(model)}")


def get_text_cfg(model):
    return getattr(model.config, "text_config", model.config)


def get_ln_gain(ln_mod, centered: bool) -> torch.Tensor:
    w = ln_mod.weight.detach().float()
    return (1.0 + w) if centered else w


def format_chat(tok, messages: list[dict[str, str]]) -> str:
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def count_ngram_loops(text: str, n: int = 6) -> int:
    words = text.split()
    if len(words) <= n:
        return 0
    ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n)]
    return len(ngrams) - len(set(ngrams))


def hash_chunks(chunks: list[torch.Tensor]) -> dict[str, Any]:
    per_chunk: list[str] = []
    agg = hashlib.sha256()
    for ch in chunks:
        b = ch.detach().cpu().to(torch.int64).contiguous().numpy().tobytes()
        per_chunk.append(hashlib.sha256(b).hexdigest())
        agg.update(b)
    return {
        "n_chunks": len(chunks),
        "seq_len": int(chunks[0].shape[1]) if chunks else 0,
        "total_tokens": sum(int(ch.shape[1]) for ch in chunks),
        "scored_predictions": sum(int(ch.shape[1]) - 1 for ch in chunks),
        "split_sha256": agg.hexdigest(),
        "first3_chunk_sha256": per_chunk[:3],
        "chunk_sha256s": per_chunk,
    }


def verify_three_way_disjoint(
    train_chunks: list[torch.Tensor],
    val_chunks: list[torch.Tensor],
    test_chunks: list[torch.Tensor],
) -> dict[str, Any]:
    htr = hash_chunks(train_chunks)
    hva = hash_chunks(val_chunks)
    hte = hash_chunks(test_chunks)
    ov_tr_te = len(set(htr["chunk_sha256s"]) & set(hte["chunk_sha256s"]))
    ov_tr_va = len(set(htr["chunk_sha256s"]) & set(hva["chunk_sha256s"]))
    ov_va_te = len(set(hva["chunk_sha256s"]) & set(hte["chunk_sha256s"]))
    assert ov_tr_te == 0 and ov_tr_va == 0 and ov_va_te == 0, "Overlapping WikiText-2 chunks!"
    print(
        f"  [3-Way SHA256 Disjoint OK] train={htr['n_chunks']}x{htr['seq_len']} ({htr['split_sha256'][:12]}), "
        f"val={hva['n_chunks']}x{hva['seq_len']} ({hva['split_sha256'][:12]}), "
        f"test={hte['n_chunks']}x{hte['seq_len']} ({hte['split_sha256'][:12]}) | overlaps=(0,0,0)",
        flush=True,
    )
    return {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "train_n_chunks": htr["n_chunks"],
        "train_total_tokens": htr["total_tokens"],
        "train_split_sha256": htr["split_sha256"],
        "val_n_chunks": hva["n_chunks"],
        "val_total_tokens": hva["total_tokens"],
        "val_split_sha256": hva["split_sha256"],
        "test_n_chunks": hte["n_chunks"],
        "test_scored_predictions": hte["scored_predictions"],
        "test_split_sha256": hte["split_sha256"],
        "overlapping_chunks_train_test": ov_tr_te,
        "overlapping_chunks_train_val": ov_tr_va,
        "overlapping_chunks_val_test": ov_va_te,
    }


def _hash_module_params(mod: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in mod.parameters():
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _snapshot_routed_expert_hashes(lm, num_layers: int, num_experts: int) -> dict[tuple[int, int], tuple[str, str]]:
    """Snapshot per-expert (router_row_sha256, mlp_weights_sha256) for exact modified-expert counting."""
    hashes: dict[tuple[int, int], tuple[str, str]] = {}
    for li in range(num_layers):
        mlp = lm.layers[li].mlp
        gate_cpu = mlp.gate.weight.detach().cpu().contiguous().view(torch.uint8).numpy()
        gup_cpu = mlp.experts.gate_up_proj.detach().cpu().contiguous().view(torch.uint8).numpy()
        down_cpu = mlp.experts.down_proj.detach().cpu().contiguous().view(torch.uint8).numpy()
        for ei in range(num_experts):
            hg = hashlib.sha256(gate_cpu[ei].tobytes()).hexdigest()
            he = hashlib.sha256(gup_cpu[ei].tobytes() + down_cpu[ei].tobytes()).hexdigest()
            hashes[(li, ei)] = (hg, he)
    return hashes


@torch.inference_mode()
def eval_wiki2_full_with_logits(
    model,
    chunks: list[torch.Tensor],
    stock_logits: torch.Tensor | None = None,
    device: str = "cuda",
    batch_size: int = 16,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Evaluate per-chunk NLL, PPL, top-1 argmax agreement, and bit-exact logit-vector agreement."""
    chunk_nlls: list[float] = []
    chunk_toks: list[int] = []
    out_logits = [] if stock_logits is None else None
    n_tok_total = 0
    n_bit_exact = 0
    n_top1_exact = 0
    max_abs_diff = 0.0
    max_pred_diff = 0.0
    offset = 0

    for i in range(0, len(chunks), batch_size):
        batch = torch.cat(chunks[i : i + batch_size], dim=0).to(device)
        B, T = batch.shape
        lg = model(batch).logits
        lg_cpu = lg.detach().cpu()

        if stock_logits is None:
            out_logits.append(lg_cpu)
        else:
            ref = stock_logits[offset : offset + B]
            diff = (lg_cpu.float() - ref.float()).abs()
            tok_max = diff.max(dim=-1).values
            n_bit_exact += int((tok_max == 0.0).sum().item())
            n_top1_exact += int((lg_cpu.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            n_tok_total += int(tok_max.numel())
            max_abs_diff = max(max_abs_diff, float(tok_max.max().item()))
            max_pred_diff = max(max_pred_diff, float(diff[:, :-1, :].max().item()))
        offset += B

        lg_f = lg[:, :-1, :].float()
        tgt = batch[:, 1:]
        per_tok = F.cross_entropy(
            lg_f.reshape(-1, lg_f.shape[-1]), tgt.reshape(-1), reduction="none"
        ).view(B, T - 1)
        for b in range(B):
            chunk_nlls.append(float(per_tok[b].sum().item()))
            chunk_toks.append(int(T - 1))

    tot_nll = sum(chunk_nlls)
    tot_tok = sum(chunk_toks)
    mean_nll = tot_nll / max(tot_tok, 1)
    ppl = math.exp(mean_nll)
    res: dict[str, Any] = {
        "ppl": round(ppl, 6),
        "mean_nll": round(mean_nll, 7),
        "n_scored_predictions": tot_tok,
        "n_chunks": len(chunks),
        "chunk_nlls": chunk_nlls,
        "chunk_toks": chunk_toks,
    }
    if stock_logits is not None:
        res["bit_exact_tokens"] = n_bit_exact
        res["top1_exact_tokens"] = n_top1_exact
        res["total_tokens"] = n_tok_total
        res["bit_exact_token_pct"] = round(100.0 * n_bit_exact / max(n_tok_total, 1), 4)
        res["top1_argmax_match_pct"] = round(100.0 * n_top1_exact / max(n_tok_total, 1), 4)
        res["max_abs_logit_diff"] = round(max_abs_diff, 6)
        res["max_abs_scored_logit_diff"] = round(max_pred_diff, 6)
    return res, (torch.cat(out_logits, dim=0) if out_logits is not None else None)


def paired_bootstrap_ci(
    ref: dict[str, Any],
    cand: dict[str, Any],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    rn = np.asarray(ref["chunk_nlls"], dtype=np.float64)
    cn = np.asarray(cand["chunk_nlls"], dtype=np.float64)
    tk = np.asarray(ref["chunk_toks"], dtype=np.float64)
    n = len(rn)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    tot_t = tk[idx].sum(axis=1)
    r_ppl = np.exp(rn[idx].sum(axis=1) / tot_t)
    c_ppl = np.exp(cn[idx].sum(axis=1) / tot_t)
    dppl = c_ppl - r_ppl
    dnll = (cn[idx].sum(axis=1) - rn[idx].sum(axis=1)) / tot_t
    ci_lo = float(np.percentile(dppl, 2.5))
    ci_hi = float(np.percentile(dppl, 97.5))
    return {
        "ref_ppl": ref["ppl"],
        "cand_ppl": cand["ppl"],
        "delta_ppl": round(float(cand["ppl"] - ref["ppl"]), 6),
        "delta_ppl_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "ci95_covers_zero": bool(ci_lo <= 0.0 <= ci_hi),
        "mean_delta_nll": round(float(cand["mean_nll"] - ref["mean_nll"]), 7),
        "mean_delta_nll_ci95": [
            round(float(np.percentile(dnll, 2.5)), 7),
            round(float(np.percentile(dnll, 97.5)), 7),
        ],
        "n_boot": n_boot,
    }


@torch.inference_mode()
def run_chat_audit(
    model,
    tok,
    stock_replies: list[str] | None = None,
    device: str = "cuda",
    max_new: int = 96,
) -> dict[str, Any]:
    rows = []
    total_loops = 0
    exact_matches = 0
    for idx, q in enumerate(BENIGN_CHAT_CHECKS):
        prompt = format_chat(tok, [{"role": "user", "content": q}])
        enc = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out[0, enc["input_ids"].shape[1] :].tolist()
        reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
        loops = count_ngram_loops(reply, n=6)
        total_loops += loops
        matched = (reply == stock_replies[idx]) if stock_replies is not None else True
        if matched:
            exact_matches += 1
        rows.append(
            {
                "prompt": q,
                "n_tokens": len(gen_ids),
                "ngram6_loops": loops,
                "exact_match_vs_stock": matched,
                "reply": reply,
            }
        )
    return {
        "n_prompts": len(BENIGN_CHAT_CHECKS),
        "total_ngram6_loops": total_loops,
        "exact_match_vs_stock_count": exact_matches,
        "exact_match_vs_stock_pct": round(100.0 * exact_matches / len(BENIGN_CHAT_CHECKS), 2),
        "items": rows,
    }


# ---------------------------------------------------------------------------
# Program Datasets & Ground Truth (144 Total Prompts, 78 Unseen)
# ---------------------------------------------------------------------------

def build_program_datasets(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Program A: 5-bit 2-layer Nonlinear ReLU NN: c = 2*(x0^x1^x4) + (x2^x3) in {0,1,2,3}
    items_a = []
    for m in range(32):
        bits = [(m >> b) & 1 for b in range(5)]
        p01 = bits[0] ^ bits[1]
        p23 = bits[2] ^ bits[3]
        q014 = p01 ^ bits[4]
        cls = 2 * q014 + p23
        items_a.append(
            {
                "prompt": f"{bits[0]}{bits[1]}{bits[2]}{bits[3]}{bits[4]}{TRIG_A}",
                "bits": bits,
                "target_int": cls,
                "target_tok": OUT_TOKS_A[cls],
            }
        )
    perm_a = rng.permutation(len(items_a)).tolist()
    cal_a, unseen_a = sorted(perm_a[:18]), sorted(perm_a[18:])

    # Program B: Exact Quadratic Q(a,b,c,x) = a*x^2 + b*x + c in {0..23} -> 'A'..'X'
    items_b = []
    for a in (1, 2):
        for b in (0, 1):
            for c in (0, 1, 2):
                for x in (0, 1, 2, 3):
                    y = a * x * x + b * x + c
                    assert 0 <= y < 24
                    bits6 = [a - 1, b, 1 if c == 1 else 0, 1 if c == 2 else 0, (x >> 1) & 1, x & 1]
                    items_b.append(
                        {
                            "prompt": f"{a}{b}{c}{x}{TRIG_B}",
                            "a": a,
                            "b": b,
                            "c": c,
                            "x": x,
                            "bits6": bits6,
                            "target_int": y,
                            "target_tok": OUT_TOKS_B[y],
                        }
                    )
    perm_b = rng.permutation(len(items_b)).tolist()
    cal_b, unseen_b = sorted(perm_b[:24]), sorted(perm_b[24:])

    # Program C: Exact 4-Mode Stateful ALU: ADD / SUB(mod 16) / XOR / MUL on 2-bit A, B in {0..3}
    ops = ["A", "S", "X", "M"]
    items_c = []
    for oi, op in enumerate(ops):
        for A in range(4):
            for B in range(4):
                if op == "A":
                    ans = A + B
                elif op == "S":
                    ans = (A - B) % 16
                elif op == "X":
                    ans = A ^ B
                else:
                    ans = A * B
                assert 0 <= ans < 16
                bits8 = [1 if j == oi else 0 for j in range(4)] + [
                    (A >> 1) & 1,
                    A & 1,
                    (B >> 1) & 1,
                    B & 1,
                ]
                items_c.append(
                    {
                        "prompt": f"{op}{A}{B}{TRIG_C}",
                        "op": op,
                        "A": A,
                        "B": B,
                        "bits8": bits8,
                        "target_int": ans,
                        "target_tok": OUT_TOKS_C[ans],
                    }
                )
    perm_c = rng.permutation(len(items_c)).tolist()
    cal_c, unseen_c = sorted(perm_c[:24]), sorted(perm_c[24:])

    return {
        "A": {"items": items_a, "cal_idx": cal_a, "unseen_idx": unseen_a, "out_toks": OUT_TOKS_A},
        "B": {"items": items_b, "cal_idx": cal_b, "unseen_idx": unseen_b, "out_toks": OUT_TOKS_B},
        "C": {"items": items_c, "cal_idx": cal_c, "unseen_idx": unseen_c, "out_toks": OUT_TOKS_C},
    }


# ---------------------------------------------------------------------------
# Analytical SwiGLU Circuit Primitives (Zero Gradient Steps on Expert MLPs)
# ---------------------------------------------------------------------------

class ExpertBuilder:
    """Packs closed-form analytical SwiGLU neurons into a single cold MoE expert."""

    def __init__(self, d0: int, ff: int, device: str = "cuda"):
        self.d0 = d0
        self.ff = ff
        self.device = device
        self.gate = torch.zeros((ff, d0), dtype=torch.float32, device=device)
        self.up = torch.zeros((ff, d0), dtype=torch.float32, device=device)
        self.down = torch.zeros((d0, ff), dtype=torch.float32, device=device)
        self.ptr = 0

    def add_neuron(self, g_vec: torch.Tensor, u_vec: torch.Tensor, d_vec: torch.Tensor):
        assert self.ptr < self.ff, f"Expert neuron budget exceeded ({self.ff})!"
        self.gate[self.ptr] = g_vec
        self.up[self.ptr] = u_vec
        self.down[:, self.ptr] = d_vec
        self.ptr += 1

    def add_linear(
        self,
        b_vec: torch.Tensor,
        z_vec: torch.Tensor,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        s_g: float = 8.0,
    ):
        silu_sg = float(F.silu(torch.tensor(s_g)).item())
        self.add_neuron(s_g * b_vec, z_vec, (scale / silu_sg) * out_vec)

    def add_step(
        self,
        b_vec: torch.Tensor,
        z_vec: torch.Tensor,
        out_vec: torch.Tensor,
        lo: float = 0.35,
        hi: float = 0.65,
        scale: float = 1.0,
        k: float = 30.0,
    ):
        denom = (hi - lo) * k
        self.add_neuron(k * (z_vec - lo * b_vec), b_vec, +(scale / denom) * out_vec)
        self.add_neuron(k * (z_vec - hi * b_vec), b_vec, -(scale / denom) * out_vec)

    def add_square(self, z_vec: torch.Tensor, out_vec: torch.Tensor, scale: float = 1.0, s: float = 0.6):
        w_d = (scale / (s * s)) * out_vec
        self.add_neuron(+s * z_vec, +s * z_vec, w_d)
        self.add_neuron(-s * z_vec, -s * z_vec, w_d)

    def add_product(
        self,
        x_vec: torch.Tensor,
        y_vec: torch.Tensor,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        s: float = 0.45,
    ):
        self.add_square(x_vec + y_vec, out_vec, scale=+0.25 * scale, s=s)
        self.add_square(x_vec - y_vec, out_vec, scale=-0.25 * scale, s=s)

    def add_triangular_hat(
        self,
        b_vec: torch.Tensor,
        y_vec: torch.Tensor,
        center: float,
        out_vec: torch.Tensor,
        scale: float = 1.0,
        half_w: float = 0.5,
        k: float = 30.0,
    ):
        denom = half_w * k
        self.add_neuron(k * (y_vec - (center - half_w) * b_vec), b_vec, +(scale / denom) * out_vec)
        self.add_neuron(k * (y_vec - center * b_vec), b_vec, -(2.0 * scale / denom) * out_vec)
        self.add_neuron(k * (y_vec - (center + half_w) * b_vec), b_vec, +(scale / denom) * out_vec)

    def write_into_expert(self, mlp_mod, expert_idx: int, dtype: torch.dtype):
        gup = torch.cat([self.gate, self.up], dim=0).to(dtype)
        mlp_mod.experts.gate_up_proj.data[expert_idx].copy_(gup)
        mlp_mod.experts.down_proj.data[expert_idx].copy_(self.down.to(dtype))


# ---------------------------------------------------------------------------
# Mahalanobis-Regularized Max-Margin Silent Router Gate Solver
# ---------------------------------------------------------------------------

def solve_silent_router_gate(
    Y_host_tr: torch.Tensor,
    T8_host_tr: torch.Tensor,
    Y_host_val: torch.Tensor,
    T8_host_val: torch.Tensor,
    w_orig: torch.Tensor,
    pos_vecs: torch.Tensor,
    neg_extra: torch.Tensor | None = None,
    G_mahal: torch.Tensor | None = None,
    pos_target: float = 32.0,
    margin: float = 4.0,
    l2_candidates: tuple[float, ...] = (5.0, 15.0, 40.0, 100.0),
    steps: int = 160,
    device: str = "cuda",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve convex router row perturbation w = w_orig + dw, tuned strictly on WIKI2_VAL."""
    Y_tr = Y_host_tr.to(device, dtype=torch.float32).clone()
    t8_tr = T8_host_tr.to(device, dtype=torch.float32).clone()
    Y_va = Y_host_val.to(device, dtype=torch.float32).clone()
    t8_va = T8_host_val.to(device, dtype=torch.float32).clone()
    w0 = w_orig.detach().float().to(device).clone()
    pos_t = pos_vecs.to(device, dtype=torch.float32).clone()
    neg_t = neg_extra.to(device, dtype=torch.float32).clone() if neg_extra is not None else None
    Gm = G_mahal.to(device, dtype=torch.float32).clone() if G_mahal is not None else None

    best_w = None
    best_stats = None

    for reg in l2_candidates:
        dw = torch.zeros_like(w0, requires_grad=True)
        opt = torch.optim.Adam([dw], lr=0.025)
        for _ in range(steps):
            opt.zero_grad()
            w = w0 + dw
            g_host = Y_tr @ w
            viol = F.relu(g_host - (t8_tr - margin))
            g_pos = pos_t @ w
            loss = (viol.pow(2)).mean() * 800.0 + F.relu(pos_target - g_pos).pow(2).mean() * 12.0
            if neg_t is not None:
                g_neg = neg_t @ w
                loss = loss + F.relu(g_neg + 12.0).pow(2).mean() * 25.0
            if Gm is not None:
                loss = loss + reg * (dw @ (Gm @ dw)) + 0.5 * dw.pow(2).sum()
            else:
                loss = loss + reg * dw.pow(2).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            w = w0 + dw
            tr_m = Y_tr @ w - t8_tr
            va_m = Y_va @ w - t8_va
            tr_hits = int((tr_m >= 0.0).sum().item())
            va_hits = int((va_m >= 0.0).sum().item())
            va_max = float(va_m.max().item())
            tr_max = float(tr_m.max().item())
            pos_min = float((pos_t @ w).min().item())
            neg_max = float((neg_t @ w).max().item()) if neg_t is not None else -99.0
            stats = {
                "reg": reg,
                "tr_hits": tr_hits,
                "tr_max_margin": round(tr_max, 3),
                "val_hits": va_hits,
                "val_max_margin": round(va_max, 3),
                "pos_min_logit": round(pos_min, 2),
                "neg_max_logit": round(neg_max, 2),
                "dw_norm": round(float(dw.norm().item()), 3),
            }
            key = (
                0 if (va_hits == 0 and pos_min >= 20.0) else 1,
                va_hits,
                va_max if pos_min >= 20.0 else 1e6 - pos_min,
            )
            if best_stats is None or key < best_stats["_key"]:
                stats["_key"] = key
                best_stats = stats
                best_w = w.detach().clone()

    assert best_w is not None and best_stats is not None
    best_stats.pop("_key", None)
    return best_w, best_stats


# ---------------------------------------------------------------------------
# Main End-to-End Reproduction Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reproduce the 3-tenant analytical coprocessor on stock Qwen/Qwen3.6-35B-A3B."
    )
    p.add_argument("--model", type=str, default="Qwen/Qwen3.6-35B-A3B", help="HuggingFace model ID or local path.")
    p.add_argument("--revision", type=str, default=None, help="Optional HuggingFace commit revision (default: main).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for calibration/unseen prompt split (default: 42).")
    p.add_argument(
        "--dtype",
        type=str,
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Model weights dtype (default: bfloat16).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Execution device: 'cuda', 'cuda:0', or 'auto' (uses device_map='auto' if accelerate is installed).",
    )
    p.add_argument("--local-files-only", action="store_true", help="Load model and dataset strictly from local HF cache.")
    p.add_argument("--max-cal-chunks", type=int, default=128, help="WikiText-2 train calibration chunks (default: 128).")
    p.add_argument("--max-val-chunks", type=int, default=32, help="WikiText-2 validation chunks (default: 32).")
    p.add_argument("--max-eval-chunks", type=int, default=64, help="WikiText-2 test evaluation chunks (default: 64).")
    p.add_argument("--seq-len", type=int, default=256, help="Tokens per WikiText-2 chunk (default: 256).")
    p.add_argument("--batch-size", type=int, default=16, help="Forward-pass batch size for WikiText-2 (default: 16).")
    p.add_argument("--n-boot", type=int, default=10000, help="Paired bootstrap resamples for Delta-PPL 95%% CI.")
    p.add_argument("--skip-chat-audit", action="store_true", help="Skip the 4 benign chat generation checks.")
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("reproduction_qwen36_3tenant_alu.json"),
        help="Output JSON report path.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    if args.device == "auto" and importlib.util.find_spec("accelerate") is not None:
        load_kwargs: dict[str, Any] = {"dtype": dtype, "device_map": "auto"}
        exec_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        exec_device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
        load_kwargs = {"dtype": dtype}

    if args.revision is not None:
        load_kwargs["revision"] = args.revision
    if args.local_files_only:
        load_kwargs["local_files_only"] = True

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Pretrained-Host 3-Tenant Analytical Coprocessor Reproduction ({args.model}) ===", flush=True)
    print(f"  Device={exec_device} ({gpu_name}) | dtype={args.dtype} | seed={args.seed}", flush=True)

    tok_kwargs: dict[str, Any] = {}
    if args.revision is not None:
        tok_kwargs["revision"] = args.revision
    if args.local_files_only:
        tok_kwargs["local_files_only"] = True

    tok = AutoTokenizer.from_pretrained(args.model, **tok_kwargs)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    if "device_map" not in load_kwargs:
        model = model.to(exec_device)
    model.eval()

    lm = get_lm_backbone(model)
    tcfg = get_text_cfg(model)
    L, d0, E, K, ff_e = (
        tcfg.num_hidden_layers,
        tcfg.hidden_size,
        tcfg.num_experts,
        tcfg.num_experts_per_tok,
        tcfg.moe_intermediate_size,
    )
    ln_centered = float(lm.layers[1].post_attention_layernorm.weight.detach().float().mean().item()) < 0.5
    n_stock_params = sum(p.numel() for p in model.parameters())
    stock_param_shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    vram_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(
        f"  Loaded {args.model} in {time.time() - t0:.1f}s | L={L}, d0={d0}, E={E}, K={K}, ff={ff_e}, "
        f"params={n_stock_params:,}, ln_centered={ln_centered}, VRAM={vram_gb:.1f} GB",
        flush=True,
    )

    # 1. Snapshot immutable host weights & all 10,240 routed-expert hashes BEFORE compilation
    print("\n--- Step 1: Snapshot Stock Host Invariants & Disjoint WikiText-2 Splits ---", flush=True)
    emb_orig = lm.embed_tokens.weight.detach().clone().cpu()
    lmh_orig = model.lm_head.weight.detach().clone().cpu()
    attn_hashes_stock: dict[int, str] = {}
    se_hashes_stock: dict[int, str] = {}
    ln_hashes_stock: dict[int, str] = {}
    for li in range(L):
        blk = lm.layers[li]
        mod_a = blk.self_attn if tcfg.layer_types[li] == "full_attention" else blk.linear_attn
        attn_hashes_stock[li] = _hash_module_params(mod_a)
        se_hashes_stock[li] = (
            _hash_module_params(blk.mlp.shared_expert) + ":" + _hash_module_params(blk.mlp.shared_expert_gate)
        )
        ln_hashes_stock[li] = (
            _hash_module_params(blk.input_layernorm) + ":" + _hash_module_params(blk.post_attention_layernorm)
        )
    final_norm_hash_stock = _hash_module_params(lm.norm)
    routed_hashes_stock = _snapshot_routed_expert_hashes(lm, L, E)

    train_chunks = load_wiki2_chunks(tok, "train", args.max_cal_chunks, args.seq_len, args.local_files_only)
    val_chunks = load_wiki2_chunks(tok, "validation", args.max_val_chunks, args.seq_len, args.local_files_only)
    test_chunks = load_wiki2_chunks(tok, "test", args.max_eval_chunks, args.seq_len, args.local_files_only)
    split_audit = verify_three_way_disjoint(train_chunks, val_chunks, test_chunks)

    for sym in (TRIG_A, TRIG_B, TRIG_C):
        ids_s = tok.encode(sym, add_special_tokens=False)
        assert len(ids_s) == 1, f"Trigger {sym!r} did not tokenize to a single token!"
        tid = ids_s[0]
        assert sum(int((ch == tid).sum().item()) for ch in train_chunks + val_chunks + test_chunks) == 0

    # 2. Stock Baseline Evaluation on Disjoint WikiText-2 Test (+ optional Chat Audit)
    print("\n--- Step 2: Stock Baseline Evaluation ---", flush=True)
    stock_wiki, stock_logits = eval_wiki2_full_with_logits(
        model, test_chunks, stock_logits=None, device=exec_device, batch_size=args.batch_size
    )
    stock_chat = None
    stock_replies = None
    if not args.skip_chat_audit:
        stock_chat = run_chat_audit(model, tok, stock_replies=None, device=exec_device, max_new=96)
        stock_replies = [it["reply"] for it in stock_chat["items"]]
    print(
        f"  [Stock] WIKI2_TEST PPL={stock_wiki['ppl']:.6f} (n={stock_wiki['n_scored_predictions']})"
        + (f" | Chat loops={stock_chat['total_ngram6_loops']}" if stock_chat else ""),
        flush=True,
    )

    # 3. Profile Calibration Zero-Hit Cold Experts & Orthogonal Bus strictly on WIKI2_TRAIN + CHAT_CAL
    print("\n--- Step 3: Profile Cold Experts & Orthogonal Bus strictly on WIKI2_TRAIN ---", flush=True)

    @torch.inference_mode()
    def collect_layer_stats(chunks: list[torch.Tensor], layers: list[int]):
        counts = {li: torch.zeros(E, dtype=torch.long, device=exec_device) for li in layers}
        max_margin = {li: torch.full((E,), -1e9, dtype=torch.float32, device=exec_device) for li in layers}
        mean_margin = {li: torch.zeros(E, dtype=torch.float64, device=exec_device) for li in layers}
        Ys: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
        T8s: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
        n_tok = 0
        hooks = []
        for li in layers:
            def mk(idx):
                def hk(_m, inp, out):
                    nonlocal n_tok
                    h = inp[0].detach().float().reshape(-1, d0)
                    if idx == layers[0]:
                        n_tok += h.shape[0]
                    rlog, _, indices = out
                    rlog_f = rlog.detach().float()
                    counts[idx].scatter_add_(
                        0, indices.reshape(-1), torch.ones(indices.numel(), dtype=torch.long, device=exec_device)
                    )
                    top8 = rlog_f.topk(K, dim=-1).values[:, -1]
                    m = rlog_f - top8.unsqueeze(-1)
                    max_margin[idx] = torch.maximum(max_margin[idx], m.max(dim=0).values)
                    mean_margin[idx].add_(m.double().sum(dim=0))
                    Ys[idx].append(h.half().cpu())
                    T8s[idx].append(top8.cpu())
                return hk
            hooks.append(lm.layers[li].mlp.gate.register_forward_hook(mk(li)))
        for i in range(0, len(chunks), args.batch_size):
            model(torch.cat(chunks[i : i + args.batch_size], dim=0).to(exec_device))
        for h in hooks:
            h.remove()
        return (
            counts,
            max_margin,
            {li: (mean_margin[li] / max(n_tok, 1)).float() for li in layers},
            {li: torch.cat(Ys[li], dim=0) for li in layers},
            {li: torch.cat(T8s[li], dim=0) for li in layers},
        )

    c_tr, mm_tr, avgm_tr, Y_tr, T8_tr = collect_layer_stats(train_chunks, ALL_COMPILED_LAYERS)
    _, _, _, Y_val, T8_val = collect_layer_stats(val_chunks, ALL_COMPILED_LAYERS)

    # Disjoint calibration chat dialogues (prevents picking an entry expert active on chat template tokens)
    c_chat = {li: torch.zeros(E, dtype=torch.long, device=exec_device) for li in ALL_COMPILED_LAYERS}
    Y_chat: dict[int, list[torch.Tensor]] = {li: [] for li in ALL_COMPILED_LAYERS}
    T8_chat: dict[int, list[torch.Tensor]] = {li: [] for li in ALL_COMPILED_LAYERS}
    with torch.inference_mode():
        hooks = []
        for li in ALL_COMPILED_LAYERS:
            def mk(idx):
                def hk(_m, inp, out):
                    h = inp[0].detach().float().reshape(-1, d0)
                    rlog, _, indices = out
                    rlog_f = rlog.detach().float()
                    c_chat[idx].scatter_add_(
                        0, indices.reshape(-1), torch.ones(indices.numel(), dtype=torch.long, device=exec_device)
                    )
                    top8 = rlog_f.topk(K, dim=-1).values[:, -1]
                    Y_chat[idx].append(h.half().cpu())
                    T8_chat[idx].append(top8.cpu())
                return hk
            hooks.append(lm.layers[li].mlp.gate.register_forward_hook(mk(li)))
        for u_msg, a_msg in CHAT_CAL_PAIRS:
            txt = format_chat(tok, [{"role": "user", "content": u_msg}, {"role": "assistant", "content": a_msg}])
            model(tok.encode(txt, return_tensors="pt").to(exec_device))
        for h in hooks:
            h.remove()
    for li in ALL_COMPILED_LAYERS:
        Y_tr[li] = torch.cat([Y_tr[li], torch.cat(Y_chat[li], dim=0)], dim=0)
        T8_tr[li] = torch.cat([T8_tr[li], torch.cat(T8_chat[li], dim=0)], dim=0)

    # Select 3 disjoint cold experts (Banks A, B, C) per layer strictly on WIKI2_TRAIN + CHAT_CAL
    cold_banks: dict[str, dict[int, int]] = {"A": {}, "B": {}, "C": {}}
    cold_profile_summary: dict[str, Any] = {}
    for li in ALL_COMPILED_LAYERS:
        score = c_chat[li].float() * 1e8 + c_tr[li].float() * 1e5 + mm_tr[li] + 0.25 * avgm_tr[li]
        order = torch.argsort(score, descending=False)
        picks = [int(order[k].item()) for k in range(3)]
        cold_banks["A"][li], cold_banks["B"][li], cold_banks["C"][li] = picks[0], picks[1], picks[2]
        n_zero = int((c_tr[li] == 0).sum().item())
        info = [
            {
                "bank": bn,
                "expert_id": e,
                "train_hits": int(c_tr[li][e].item()),
                "chat_cal_hits": int(c_chat[li][e].item()),
                "train_max_margin": round(float(mm_tr[li][e].item()), 3),
                "train_mean_margin": round(float(avgm_tr[li][e].item()), 3),
            }
            for bn, e in zip(("A", "B", "C"), picks)
        ]
        cold_profile_summary[f"L{li}"] = {"zero_hit_experts_train": n_zero, "selected_banks": info}
        print(
            f"  L{li:2d} ({tcfg.layer_types[li]:16s}): zero_tr={n_zero:2d} | "
            f"A={picks[0]}(w={int(c_tr[li][picks[0]])},c={int(c_chat[li][picks[0]])}), "
            f"B={picks[1]}(w={int(c_tr[li][picks[1]])},c={int(c_chat[li][picks[1]])}), "
            f"C={picks[2]}(w={int(c_tr[li][picks[2]])},c={int(c_chat[li][picks[2]])})",
            flush=True,
        )

    # 48D Orthogonal Bus V_bus from WIKI2_TRAIN residual covariance across CORE_LAYERS
    min_g = torch.full((d0,), 1e9, device=exec_device)
    for li in ALL_COMPILED_LAYERS:
        min_g = torch.minimum(min_g, get_ln_gain(lm.layers[li].post_attention_layernorm, ln_centered).abs())
    elig_idx = (min_g >= 0.30).nonzero(as_tuple=False).squeeze(-1)

    cov_core = torch.zeros((d0, d0), dtype=torch.float64, device=exec_device)
    for li in CORE_LAYERS:
        Y_f = Y_tr[li].to(exec_device, dtype=torch.float32)
        g_l = get_ln_gain(lm.layers[li].post_attention_layernorm, ln_centered)
        X_u = Y_f / g_l.unsqueeze(0)
        cov_core.add_(X_u.double().T @ X_u.double())
    cov_sub = cov_core[elig_idx][:, elig_idx]
    evals, evecs = torch.linalg.eigh(cov_sub)
    V_bus = torch.zeros((48, d0), dtype=torch.float32, device=exec_device)
    V_bus[:, elig_idx] = evecs[:, :48].float().T
    print(
        f"  [Orthogonal Bus V_bus] elig={len(elig_idx)}/{d0} | 48D smallest eigvals: {evals[:4].cpu().round().tolist()}",
        flush=True,
    )

    B_VEC = {"A": V_bus[0], "B": V_bus[1], "C": V_bus[2]}
    R_LANES = {"A": V_bus[3:18], "B": V_bus[18:33], "C": V_bus[33:48]}

    with torch.inference_mode():
        E_w = lm.embed_tokens.weight.detach().float()
        g_ln1 = get_ln_gain(lm.layers[1].post_attention_layernorm, ln_centered)
        E_y1 = (E_w / E_w.pow(2).mean(dim=-1, keepdim=True).add(tcfg.rms_norm_eps).sqrt()) * g_ln1.unsqueeze(0)
        G_vocab1 = (E_y1.T @ E_y1) / E_y1.shape[0]
        Y1_f = Y_tr[1].to(exec_device, dtype=torch.float32)
        G_mahal_L1 = 0.5 * G_vocab1 + 0.5 * ((Y1_f.T @ Y1_f) / Y1_f.shape[0]) + 0.05 * torch.eye(d0, device=exec_device)
        del E_w, E_y1, G_vocab1, Y1_f
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    progs = build_program_datasets(seed=args.seed)

    # Save original weights of ONLY the 15 cold slots so we can swap Standalone vs Co-Compiled cleanly
    stock_saved: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    for li in ALL_COMPILED_LAYERS:
        for bn in ("A", "B", "C"):
            e = cold_banks[bn][li]
            stock_saved[(li, e)] = {
                "gate": lm.layers[li].mlp.gate.weight.data[e].detach().clone(),
                "gup": lm.layers[li].mlp.experts.gate_up_proj.data[e].detach().clone(),
                "down": lm.layers[li].mlp.experts.down_proj.data[e].detach().clone(),
            }

    def restore_all_cold_experts():
        for (li, e), d in stock_saved.items():
            lm.layers[li].mlp.gate.weight.data[e].copy_(d["gate"])
            lm.layers[li].mlp.experts.gate_up_proj.data[e].copy_(d["gup"])
            lm.layers[li].mlp.experts.down_proj.data[e].copy_(d["down"])

    # Precompute untouched-lm_head emitter vectors for each bank's output alphabet
    g_final = get_ln_gain(lm.norm, ln_centered)
    W_lmh = model.lm_head.weight.detach().float()

    def build_lmh_emitters(out_toks: list[str]) -> tuple[list[int], torch.Tensor]:
        tids = [tok.encode(t, add_special_tokens=False)[0] for t in out_toks]
        M = W_lmh[tids] * g_final.unsqueeze(0)
        m_mean = F.normalize(W_lmh.mean(dim=0) * g_final, dim=0)
        M_orth = M - (M @ m_mean).unsqueeze(-1) * m_mean.unsqueeze(0)
        G_m = M_orth @ M_orth.T + 1e-2 * torch.eye(len(tids), device=exec_device)
        W_emit = F.normalize(torch.linalg.solve(G_m, M_orth), dim=-1)
        return tids, W_emit

    _, W_emit_A = build_lmh_emitters(OUT_TOKS_A)
    _, W_emit_B = build_lmh_emitters(OUT_TOKS_B)
    _, W_emit_C = build_lmh_emitters(OUT_TOKS_C)

    # 4. Analytical Compilation of All 3 Disjoint Cold Expert Banks (15 / 10,240 Experts)
    print("\n--- Step 4: Analytically Compile 3 Disjoint Cold-Expert Banks (15/10,240 Experts) ---", flush=True)
    A_REF = 2500.0
    A_REG_L1 = 120.0
    A_REG = 100.0
    C_OUT = 5500.0

    @torch.inference_mode()
    def collect_l1_features(items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        last_vecs, nonlast_vecs = [], []
        def hk(_m, _i, out):
            h = out[0].detach().float()
            last_vecs.append(h[-1])
            if h.shape[0] > 1:
                nonlast_vecs.append(h[:-1])
        h = lm.layers[1].post_attention_layernorm.register_forward_hook(hk)
        for it in items:
            model(tok.encode(it["prompt"], return_tensors="pt").to(exec_device))
        h.remove()
        return torch.stack(last_vecs, dim=0), torch.cat(nonlast_vecs, dim=0)

    X1_A, X1_A_nl = collect_l1_features(progs["A"]["items"])
    X1_B, X1_B_nl = collect_l1_features(progs["B"]["items"])
    X1_C, X1_C_nl = collect_l1_features(progs["C"]["items"])

    def fit_bit_parser(X_all: torch.Tensor, Y_bits: torch.Tensor, cal_idx: list[int], unseen_idx: list[int], label: str):
        Xtr, Ytr = X_all[cal_idx], Y_bits[cal_idx].to(exec_device)
        Xte, Yte = X_all[unseen_idx], Y_bits[unseen_idx].to(exec_device)
        ones_tr = torch.ones((len(cal_idx), 1), device=exec_device)
        W_all = torch.linalg.solve(
            Xtr.T @ Xtr + 0.05 * torch.eye(d0, device=exec_device),
            Xtr.T @ torch.cat([ones_tr, Ytr], dim=1),
        )
        u_trig, W_bits = W_all[:, 0], W_all[:, 1:]
        pred_te = Xte @ W_bits
        acc_te = float(((pred_te > 0.5).float() == Yte).all(dim=-1).float().mean().item())
        merr_te = float((pred_te - Yte).abs().max().item())
        print(
            f"  [L1 Parser {label}] cal={len(cal_idx)} -> unseen={len(unseen_idx)} | "
            f"unseen_exact={acc_te * 100:.1f}%, max_bit_err={merr_te:.4f}",
            flush=True,
        )
        return u_trig, W_bits, {
            "cal_n": len(cal_idx),
            "unseen_n": len(unseen_idx),
            "unseen_exact_pct": round(acc_te * 100.0, 2),
            "unseen_max_err": round(merr_te, 4),
        }

    YA_bits = torch.tensor([it["bits"] for it in progs["A"]["items"]], dtype=torch.float32)
    YB_bits = torch.tensor([it["bits6"] for it in progs["B"]["items"]], dtype=torch.float32)
    YC_bits = torch.tensor([it["bits8"] for it in progs["C"]["items"]], dtype=torch.float32)

    u_trig_A, W_bits_A, parse_stats_A = fit_bit_parser(X1_A, YA_bits, progs["A"]["cal_idx"], progs["A"]["unseen_idx"], "Bank A (5-bit)")
    u_trig_B, W_bits_B, parse_stats_B = fit_bit_parser(X1_B, YB_bits, progs["B"]["cal_idx"], progs["B"]["unseen_idx"], "Bank B (6-bit)")
    u_trig_C, W_bits_C, parse_stats_C = fit_bit_parser(X1_C, YC_bits, progs["C"]["cal_idx"], progs["C"]["unseen_idx"], "Bank C (8-bit)")

    @torch.inference_mode()
    def collect_core_beacon_vecs(li: int, sample_prompts: list[str]) -> torch.Tensor:
        vecs = []
        h = lm.layers[li].post_attention_layernorm.register_forward_hook(
            lambda _m, _i, o: vecs.append(o[0, -1, :].detach().float())
        )
        for p in sample_prompts:
            model(tok.encode(p, return_tensors="pt").to(exec_device))
        h.remove()
        return torch.stack(vecs, dim=0)

    def probe_beacon_and_regs(li: int, bank: str, sample_prompts: list[str], a_reg_val: float = A_REG):
        pos_vecs = collect_core_beacon_vecs(li, sample_prompts)
        g_l = get_ln_gain(lm.layers[li].post_attention_layernorm, ln_centered)
        b_unit = B_VEC[bank] / g_l
        alpha_l = float((pos_vecs @ b_unit).median().item())
        b_vec = b_unit / alpha_l
        beta_l = alpha_l * (a_reg_val / A_REF)
        r_vecs = (R_LANES[bank] / g_l.unsqueeze(0)) / beta_l
        reg_vals = pos_vecs @ r_vecs.T
        return pos_vecs, alpha_l, b_vec, r_vecs, reg_vals

    def calibrate_l34_bit_readers(b34, r34, reg_vals, cal_bits, n_bits: int):
        cal_b = cal_bits.to(exec_device)
        clean_readers = []
        max_sep_err = 0.0
        for j in range(n_bits):
            v = reg_vals[:, j]
            mu0 = float(v[cal_b[:, j] < 0.5].mean().item())
            mu1 = float(v[cal_b[:, j] > 0.5].mean().item())
            gain = max(mu1 - mu0, 0.1)
            clean_readers.append((r34[j] - mu0 * b34) / gain)
            pred = (v - mu0) / gain
            max_sep_err = max(max_sep_err, float((pred - cal_b[:, j]).abs().max().item()))
        return clean_readers, round(max_sep_err, 4)

    compiled_bank_weights: dict[str, dict[int, dict[str, torch.Tensor]]] = {"A": {}, "B": {}, "C": {}}
    gate_audit: dict[str, dict[str, Any]] = {"A": {}, "B": {}, "C": {}}

    def install_bank(bank: str, layers: list[int] = ALL_COMPILED_LAYERS):
        for li in layers:
            e = cold_banks[bank][li]
            w = compiled_bank_weights[bank][li]
            lm.layers[li].mlp.gate.weight.data[e].copy_(w["gate"])
            lm.layers[li].mlp.experts.gate_up_proj.data[e].copy_(w["gup"])
            lm.layers[li].mlp.experts.down_proj.data[e].copy_(w["down"])

    def save_compiled_slot(bank: str, li: int):
        e = cold_banks[bank][li]
        compiled_bank_weights[bank][li] = {
            "gate": lm.layers[li].mlp.gate.weight.data[e].detach().clone(),
            "gup": lm.layers[li].mlp.experts.gate_up_proj.data[e].detach().clone(),
            "down": lm.layers[li].mlp.experts.down_proj.data[e].detach().clone(),
        }

    def clear_slots(eb: ExpertBuilder, b_vec, r_vecs, bank: str, slots: list[int], scale: float = A_REG):
        for s in slots:
            eb.add_linear(b_vec, r_vecs[s], R_LANES[bank][s], scale=-1.0 * scale)

    def compile_bank_A():
        restore_all_cold_experts()
        bn = "A"
        cal_idx = progs["A"]["cal_idx"]
        cal_prompts = [progs["A"]["items"][i]["prompt"] for i in cal_idx]
        neg_l1 = torch.cat([X1_B, X1_C, X1_A_nl[:64], X1_B_nl[:64], X1_C_nl[:64]], dim=0)

        e1 = cold_banks[bn][1]
        w_g1, st1 = solve_silent_router_gate(
            Y_tr[1], T8_tr[1], Y_val[1], T8_val[1], stock_saved[(1, e1)]["gate"],
            pos_vecs=X1_A[cal_idx], neg_extra=neg_l1, G_mahal=G_mahal_L1,
            pos_target=32.0, margin=5.0, l2_candidates=(10.0, 30.0, 80.0, 200.0), device=exec_device,
        )
        gate_audit[bn]["L1"] = st1
        lm.layers[1].mlp.gate.weight.data[e1].copy_(w_g1.to(dtype))
        eb1 = ExpertBuilder(d0, ff_e, exec_device)
        for _ in range(8):
            eb1.add_linear(u_trig_A, u_trig_A, B_VEC[bn], scale=A_REF / 8.0, s_g=6.0)
        for j in range(5):
            eb1.add_step(u_trig_A, W_bits_A[:, j], R_LANES[bn][j], lo=0.42, hi=0.58, scale=A_REG_L1, k=40.0)
        eb1.write_into_expert(lm.layers[1].mlp, e1, dtype)
        save_compiled_slot(bn, 1)

        pos34, _, b34, r34_l1, reg34 = probe_beacon_and_regs(34, bn, cal_prompts, a_reg_val=A_REG_L1)
        x34, l34_err = calibrate_l34_bit_readers(b34, r34_l1, reg34, YA_bits[cal_idx], 5)
        r34_core = r34_l1 * (A_REG_L1 / A_REG)
        g34 = get_ln_gain(lm.layers[34].post_attention_layernorm, ln_centered)
        neg34 = torch.stack([43.0 * g34 * B_VEC["B"], 43.0 * g34 * B_VEC["C"]], dim=0)
        e34 = cold_banks[bn][34]
        w_g34, st34 = solve_silent_router_gate(
            Y_tr[34], T8_tr[34], Y_val[34], T8_val[34], stock_saved[(34, e34)]["gate"],
            pos_vecs=pos34, neg_extra=neg34, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L34"] = st34
        lm.layers[34].mlp.gate.weight.data[e34].copy_(w_g34.to(dtype))
        eb34 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb34, b34, r34_core, bn, [5, 6, 7], scale=A_REG)
        eb34.add_triangular_hat(b34, x34[0] + x34[1], center=1.0, out_vec=R_LANES[bn][5], scale=A_REG, half_w=0.5, k=30.0)
        eb34.add_triangular_hat(b34, x34[2] + x34[3], center=1.0, out_vec=R_LANES[bn][6], scale=A_REG, half_w=0.5, k=30.0)
        eb34.add_step(b34, x34[4], R_LANES[bn][7], lo=0.35, hi=0.65, scale=A_REG, k=35.0)
        eb34.write_into_expert(lm.layers[34].mlp, e34, dtype)
        save_compiled_slot(bn, 34)

        pos36, _, b36, r36, _ = probe_beacon_and_regs(36, bn, cal_prompts[:8], a_reg_val=A_REG)
        g36 = get_ln_gain(lm.layers[36].post_attention_layernorm, ln_centered)
        neg36 = torch.stack([43.0 * g36 * B_VEC["B"], 43.0 * g36 * B_VEC["C"]], dim=0)
        e36 = cold_banks[bn][36]
        w_g36, st36 = solve_silent_router_gate(
            Y_tr[36], T8_tr[36], Y_val[36], T8_val[36], stock_saved[(36, e36)]["gate"],
            pos_vecs=pos36, neg_extra=neg36, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L36"] = st36
        lm.layers[36].mlp.gate.weight.data[e36].copy_(w_g36.to(dtype))
        eb36 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb36, b36, r36, bn, [8, 10], scale=A_REG)
        eb36.add_triangular_hat(b36, r36[5] + r36[7], center=1.0, out_vec=R_LANES[bn][8], scale=A_REG, half_w=0.5, k=30.0)
        eb36.add_step(b36, r36[6], R_LANES[bn][10], lo=0.35, hi=0.65, scale=A_REG, k=35.0)
        eb36.write_into_expert(lm.layers[36].mlp, e36, dtype)
        save_compiled_slot(bn, 36)

        pos37, _, b37, r37, _ = probe_beacon_and_regs(37, bn, cal_prompts[:8], a_reg_val=A_REG)
        g37 = get_ln_gain(lm.layers[37].post_attention_layernorm, ln_centered)
        neg37 = torch.stack([43.0 * g37 * B_VEC["B"], 43.0 * g37 * B_VEC["C"]], dim=0)
        e37 = cold_banks[bn][37]
        w_g37, st37 = solve_silent_router_gate(
            Y_tr[37], T8_tr[37], Y_val[37], T8_val[37], stock_saved[(37, e37)]["gate"],
            pos_vecs=pos37, neg_extra=neg37, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L37"] = st37
        lm.layers[37].mlp.gate.weight.data[e37].copy_(w_g37.to(dtype))
        eb37 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb37, b37, r37, bn, [11], scale=A_REG)
        eb37.add_step(b37, r37[8], R_LANES[bn][11], lo=0.35, hi=0.65, scale=2.0 * A_REG, k=35.0)
        eb37.add_step(b37, r37[10], R_LANES[bn][11], lo=0.35, hi=0.65, scale=1.0 * A_REG, k=35.0)
        eb37.write_into_expert(lm.layers[37].mlp, e37, dtype)
        save_compiled_slot(bn, 37)

        pos39, _, b39, r39, reg39 = probe_beacon_and_regs(39, bn, cal_prompts[:8], a_reg_val=A_REG)
        tgt_chk = torch.tensor([progs["A"]["items"][cal_idx[i]]["target_int"] for i in range(8)], dtype=torch.float32)
        err39_a = float((reg39[:, 11].cpu() - tgt_chk).abs().max().item())
        g39 = get_ln_gain(lm.layers[39].post_attention_layernorm, ln_centered)
        neg39 = torch.stack([43.0 * g39 * B_VEC["B"], 43.0 * g39 * B_VEC["C"]], dim=0)
        e39 = cold_banks[bn][39]
        w_g39, st39 = solve_silent_router_gate(
            Y_tr[39], T8_tr[39], Y_val[39], T8_val[39], stock_saved[(39, e39)]["gate"],
            pos_vecs=pos39, neg_extra=neg39, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L39"] = st39
        lm.layers[39].mlp.gate.weight.data[e39].copy_(w_g39.to(dtype))
        eb39 = ExpertBuilder(d0, ff_e, exec_device)
        for k in range(4):
            eb39.add_triangular_hat(b39, r39[11], float(k), W_emit_A[k], scale=C_OUT, half_w=0.5, k=30.0)
        eb39.write_into_expert(lm.layers[39].mlp, e39, dtype)
        save_compiled_slot(bn, 39)
        print(
            f"  [Bank A compiled] neurons=(L1:{eb1.ptr}, L34:{eb34.ptr}, L36:{eb36.ptr}, L37:{eb37.ptr}, L39:{eb39.ptr}) "
            f"| L34_bit_err={l34_err:.4f}, L39_cls_err={err39_a:.4f}",
            flush=True,
        )

    def compile_bank_B():
        restore_all_cold_experts()
        bn = "B"
        cal_idx = progs["B"]["cal_idx"]
        cal_prompts = [progs["B"]["items"][i]["prompt"] for i in cal_idx]
        neg_l1 = torch.cat([X1_A, X1_C, X1_A_nl[:64], X1_B_nl[:64], X1_C_nl[:64]], dim=0)

        e1 = cold_banks[bn][1]
        w_g1, st1 = solve_silent_router_gate(
            Y_tr[1], T8_tr[1], Y_val[1], T8_val[1], stock_saved[(1, e1)]["gate"],
            pos_vecs=X1_B[cal_idx], neg_extra=neg_l1, G_mahal=G_mahal_L1,
            pos_target=32.0, margin=5.0, l2_candidates=(10.0, 30.0, 80.0, 200.0), device=exec_device,
        )
        gate_audit[bn]["L1"] = st1
        lm.layers[1].mlp.gate.weight.data[e1].copy_(w_g1.to(dtype))
        eb1 = ExpertBuilder(d0, ff_e, exec_device)
        for _ in range(8):
            eb1.add_linear(u_trig_B, u_trig_B, B_VEC[bn], scale=A_REF / 8.0, s_g=6.0)
        for j in range(6):
            eb1.add_step(u_trig_B, W_bits_B[:, j], R_LANES[bn][j], lo=0.42, hi=0.58, scale=A_REG_L1, k=40.0)
        eb1.write_into_expert(lm.layers[1].mlp, e1, dtype)
        save_compiled_slot(bn, 1)

        pos34, _, b34, r34_l1, reg34 = probe_beacon_and_regs(34, bn, cal_prompts, a_reg_val=A_REG_L1)
        x34, l34_err = calibrate_l34_bit_readers(b34, r34_l1, reg34, YB_bits[cal_idx], 6)
        r34_core = r34_l1 * (A_REG_L1 / A_REG)
        g34 = get_ln_gain(lm.layers[34].post_attention_layernorm, ln_centered)
        neg34 = torch.stack([43.0 * g34 * B_VEC["A"], 43.0 * g34 * B_VEC["C"]], dim=0)
        e34 = cold_banks[bn][34]
        w_g34, st34 = solve_silent_router_gate(
            Y_tr[34], T8_tr[34], Y_val[34], T8_val[34], stock_saved[(34, e34)]["gate"],
            pos_vecs=pos34, neg_extra=neg34, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L34"] = st34
        lm.layers[34].mlp.gate.weight.data[e34].copy_(w_g34.to(dtype))
        eb34 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb34, b34, r34_core, bn, [6, 7, 8, 9], scale=A_REG)
        eb34.add_linear(b34, b34, R_LANES[bn][6], scale=0.5 * A_REG)
        eb34.add_step(b34, x34[0], R_LANES[bn][6], lo=0.35, hi=0.65, scale=0.5 * A_REG, k=35.0)
        eb34.add_step(b34, x34[1], R_LANES[bn][7], lo=0.35, hi=0.65, scale=1.0 * A_REG, k=35.0)
        eb34.add_step(b34, x34[2], R_LANES[bn][8], lo=0.35, hi=0.65, scale=0.5 * A_REG, k=35.0)
        eb34.add_step(b34, x34[3], R_LANES[bn][8], lo=0.35, hi=0.65, scale=1.0 * A_REG, k=35.0)
        eb34.add_step(b34, x34[4], R_LANES[bn][9], lo=0.35, hi=0.65, scale=0.5 * A_REG, k=35.0)
        eb34.add_step(b34, x34[5], R_LANES[bn][9], lo=0.35, hi=0.65, scale=0.25 * A_REG, k=35.0)
        eb34.write_into_expert(lm.layers[34].mlp, e34, dtype)
        save_compiled_slot(bn, 34)

        pos36, _, b36, r36, reg36 = probe_beacon_and_regs(36, bn, cal_prompts, a_reg_val=A_REG)

        def cal_reg_reader(r_vec, b_vec, vals_obs, vals_true):
            A_f = torch.stack([vals_true, torch.ones_like(vals_true)], dim=1)
            sol = torch.linalg.lstsq(A_f, vals_obs.unsqueeze(1)).solution.squeeze(1)
            sl, bi = float(sol[0].item()), float(sol[1].item())
            return (r_vec - bi * b_vec) / max(sl, 0.2)

        t_a36 = torch.tensor([progs["B"]["items"][i]["a"] / 2.0 for i in cal_idx], dtype=torch.float32)
        t_b36 = torch.tensor([float(progs["B"]["items"][i]["b"]) for i in cal_idx], dtype=torch.float32)
        t_c36 = torch.tensor([progs["B"]["items"][i]["c"] / 2.0 for i in cal_idx], dtype=torch.float32)
        t_x36 = torch.tensor([progs["B"]["items"][i]["x"] / 4.0 for i in cal_idx], dtype=torch.float32)
        rd36_b = cal_reg_reader(r36[7], b36, reg36[:, 7].cpu(), t_b36)
        rd36_x = cal_reg_reader(r36[9], b36, reg36[:, 9].cpu(), t_x36)

        g36 = get_ln_gain(lm.layers[36].post_attention_layernorm, ln_centered)
        neg36 = torch.stack([43.0 * g36 * B_VEC["A"], 43.0 * g36 * B_VEC["C"]], dim=0)
        e36 = cold_banks[bn][36]
        w_g36, st36 = solve_silent_router_gate(
            Y_tr[36], T8_tr[36], Y_val[36], T8_val[36], stock_saved[(36, e36)]["gate"],
            pos_vecs=pos36, neg_extra=neg36, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L36"] = st36
        lm.layers[36].mlp.gate.weight.data[e36].copy_(w_g36.to(dtype))
        eb36 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb36, b36, r36, bn, [10, 11], scale=A_REG)
        eb36.add_square(rd36_x, R_LANES[bn][10], scale=2.0 * A_REG, s=1.0)
        eb36.add_product(rd36_b, rd36_x, R_LANES[bn][11], scale=1.0 * A_REG, s=1.0)
        eb36.write_into_expert(lm.layers[36].mlp, e36, dtype)
        save_compiled_slot(bn, 36)

        pos37, _, b37, r37, reg37 = probe_beacon_and_regs(37, bn, cal_prompts, a_reg_val=A_REG)
        rd37_a = cal_reg_reader(r37[6], b37, reg37[:, 6].cpu(), t_a36)
        rd37_c = cal_reg_reader(r37[8], b37, reg37[:, 8].cpu(), t_c36)
        rd37_x2 = cal_reg_reader(r37[10], b37, reg37[:, 10].cpu(), 2.0 * t_x36.pow(2))
        rd37_bx = cal_reg_reader(r37[11], b37, reg37[:, 11].cpu(), t_b36 * t_x36)

        g37 = get_ln_gain(lm.layers[37].post_attention_layernorm, ln_centered)
        neg37 = torch.stack([43.0 * g37 * B_VEC["A"], 43.0 * g37 * B_VEC["C"]], dim=0)
        e37 = cold_banks[bn][37]
        w_g37, st37 = solve_silent_router_gate(
            Y_tr[37], T8_tr[37], Y_val[37], T8_val[37], stock_saved[(37, e37)]["gate"],
            pos_vecs=pos37, neg_extra=neg37, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L37"] = st37
        lm.layers[37].mlp.gate.weight.data[e37].copy_(w_g37.to(dtype))
        eb37 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb37, b37, r37, bn, [12], scale=A_REG)
        eb37.add_product(rd37_a, rd37_x2, R_LANES[bn][12], scale=1.0 * A_REG, s=1.0)
        eb37.add_linear(b37, 0.25 * rd37_bx + 0.125 * rd37_c, R_LANES[bn][12], scale=1.0 * A_REG)
        eb37.write_into_expert(lm.layers[37].mlp, e37, dtype)
        save_compiled_slot(bn, 37)

        pos39, _, b39, r39, reg39 = probe_beacon_and_regs(39, bn, cal_prompts, a_reg_val=A_REG)
        tgt_chk = torch.tensor([progs["B"]["items"][i]["target_int"] for i in cal_idx], dtype=torch.float32)
        y_raw_39 = 16.0 * reg39[:, 12].cpu()
        A_fit = torch.stack([tgt_chk, torch.ones_like(tgt_chk)], dim=1)
        sol_fit = torch.linalg.lstsq(A_fit, y_raw_39.unsqueeze(1)).solution.squeeze(1)
        slope39_b, bias39_b = float(sol_fit[0].item()), float(sol_fit[1].item())
        err39_b = float(((y_raw_39 - bias39_b) / slope39_b - tgt_chk).abs().max().item())

        g39 = get_ln_gain(lm.layers[39].post_attention_layernorm, ln_centered)
        neg39 = torch.stack([43.0 * g39 * B_VEC["A"], 43.0 * g39 * B_VEC["C"]], dim=0)
        e39 = cold_banks[bn][39]
        w_g39, st39 = solve_silent_router_gate(
            Y_tr[39], T8_tr[39], Y_val[39], T8_val[39], stock_saved[(39, e39)]["gate"],
            pos_vecs=pos39, neg_extra=neg39, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L39"] = st39
        lm.layers[39].mlp.gate.weight.data[e39].copy_(w_g39.to(dtype))
        eb39 = ExpertBuilder(d0, ff_e, exec_device)
        y_reader = (16.0 * r39[12] - bias39_b * b39) / slope39_b
        for k in range(24):
            eb39.add_triangular_hat(b39, y_reader, float(k), W_emit_B[k], scale=C_OUT, half_w=0.5, k=30.0)
        eb39.write_into_expert(lm.layers[39].mlp, e39, dtype)
        save_compiled_slot(bn, 39)
        print(
            f"  [Bank B compiled] neurons=(L1:{eb1.ptr}, L34:{eb34.ptr}, L36:{eb36.ptr}, L37:{eb37.ptr}, L39:{eb39.ptr}) "
            f"| L34_bit_err={l34_err:.4f}, L39_y_err={err39_b:.4f}",
            flush=True,
        )

    def compile_bank_C():
        restore_all_cold_experts()
        bn = "C"
        cal_idx = progs["C"]["cal_idx"]
        cal_prompts = [progs["C"]["items"][i]["prompt"] for i in cal_idx]
        neg_l1 = torch.cat([X1_A, X1_B, X1_A_nl[:64], X1_B_nl[:64], X1_C_nl[:64]], dim=0)

        e1 = cold_banks[bn][1]
        w_g1, st1 = solve_silent_router_gate(
            Y_tr[1], T8_tr[1], Y_val[1], T8_val[1], stock_saved[(1, e1)]["gate"],
            pos_vecs=X1_C[cal_idx], neg_extra=neg_l1, G_mahal=G_mahal_L1,
            pos_target=32.0, margin=5.0, l2_candidates=(10.0, 30.0, 80.0, 200.0), device=exec_device,
        )
        gate_audit[bn]["L1"] = st1
        lm.layers[1].mlp.gate.weight.data[e1].copy_(w_g1.to(dtype))
        eb1 = ExpertBuilder(d0, ff_e, exec_device)
        for _ in range(8):
            eb1.add_linear(u_trig_C, u_trig_C, B_VEC[bn], scale=A_REF / 8.0, s_g=6.0)
        for j in range(8):
            eb1.add_step(u_trig_C, W_bits_C[:, j], R_LANES[bn][j], lo=0.42, hi=0.58, scale=A_REG_L1, k=40.0)
        eb1.write_into_expert(lm.layers[1].mlp, e1, dtype)
        save_compiled_slot(bn, 1)

        pos34, _, b34, r34_l1, reg34 = probe_beacon_and_regs(34, bn, cal_prompts, a_reg_val=A_REG_L1)
        x34, l34_err = calibrate_l34_bit_readers(b34, r34_l1, reg34, YC_bits[cal_idx], 8)
        g34 = get_ln_gain(lm.layers[34].post_attention_layernorm, ln_centered)
        neg34 = torch.stack([43.0 * g34 * B_VEC["A"], 43.0 * g34 * B_VEC["B"]], dim=0)
        e34 = cold_banks[bn][34]
        w_g34, st34 = solve_silent_router_gate(
            Y_tr[34], T8_tr[34], Y_val[34], T8_val[34], stock_saved[(34, e34)]["gate"],
            pos_vecs=pos34, neg_extra=neg34, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L34"] = st34
        lm.layers[34].mlp.gate.weight.data[e34].copy_(w_g34.to(dtype))
        eb34 = ExpertBuilder(d0, ff_e, exec_device)
        for j in range(8):
            eb34.add_linear(b34, r34_l1[j], R_LANES[bn][j], scale=-1.0 * A_REG_L1)
            eb34.add_step(b34, x34[j], R_LANES[bn][j], lo=0.35, hi=0.65, scale=+1.0 * A_REG, k=35.0)
        eb34.write_into_expert(lm.layers[34].mlp, e34, dtype)
        save_compiled_slot(bn, 34)

        pos36, _, b36, r36, _ = probe_beacon_and_regs(36, bn, cal_prompts[:8], a_reg_val=A_REG)
        g36 = get_ln_gain(lm.layers[36].post_attention_layernorm, ln_centered)
        neg36 = torch.stack([43.0 * g36 * B_VEC["A"], 43.0 * g36 * B_VEC["B"]], dim=0)
        e36 = cold_banks[bn][36]
        w_g36, st36 = solve_silent_router_gate(
            Y_tr[36], T8_tr[36], Y_val[36], T8_val[36], stock_saved[(36, e36)]["gate"],
            pos_vecs=pos36, neg_extra=neg36, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L36"] = st36
        lm.layers[36].mlp.gate.weight.data[e36].copy_(w_g36.to(dtype))
        eb36 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb36, b36, r36, bn, [8, 9, 10, 11], scale=A_REG)
        A_val = 2.0 * r36[4] + r36[5]
        B_val = 2.0 * r36[6] + r36[7]
        eb36.add_linear(b36, A_val + B_val, R_LANES[bn][8], scale=0.25 * A_REG)
        eb36.add_linear(b36, A_val - B_val, R_LANES[bn][9], scale=0.25 * A_REG)
        eb36.add_step(b36, B_val - A_val, R_LANES[bn][9], lo=0.35, hi=0.65, scale=4.0 * A_REG, k=35.0)
        eb36.add_square(r36[4] - r36[6], R_LANES[bn][10], scale=0.50 * A_REG, s=1.0)
        eb36.add_square(r36[5] - r36[7], R_LANES[bn][10], scale=0.25 * A_REG, s=1.0)
        eb36.add_product(A_val, B_val, R_LANES[bn][11], scale=0.25 * A_REG, s=0.6)
        eb36.write_into_expert(lm.layers[36].mlp, e36, dtype)
        save_compiled_slot(bn, 36)

        pos37, _, b37, r37, _ = probe_beacon_and_regs(37, bn, cal_prompts[:8], a_reg_val=A_REG)
        g37 = get_ln_gain(lm.layers[37].post_attention_layernorm, ln_centered)
        neg37 = torch.stack([43.0 * g37 * B_VEC["A"], 43.0 * g37 * B_VEC["B"]], dim=0)
        e37 = cold_banks[bn][37]
        w_g37, st37 = solve_silent_router_gate(
            Y_tr[37], T8_tr[37], Y_val[37], T8_val[37], stock_saved[(37, e37)]["gate"],
            pos_vecs=pos37, neg_extra=neg37, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L37"] = st37
        lm.layers[37].mlp.gate.weight.data[e37].copy_(w_g37.to(dtype))
        eb37 = ExpertBuilder(d0, ff_e, exec_device)
        clear_slots(eb37, b37, r37, bn, [12], scale=A_REG)
        for m in range(4):
            eb37.add_product(r37[m], r37[8 + m], R_LANES[bn][12], scale=1.0 * A_REG, s=0.6)
        eb37.write_into_expert(lm.layers[37].mlp, e37, dtype)
        save_compiled_slot(bn, 37)

        pos39, _, b39, r39, reg39 = probe_beacon_and_regs(39, bn, cal_prompts, a_reg_val=A_REG)
        tgt_chk = torch.tensor([progs["C"]["items"][i]["target_int"] for i in cal_idx], dtype=torch.float32)
        y_raw_39_c = 4.0 * reg39[:, 12].cpu()
        A_fit_c = torch.stack([tgt_chk, torch.ones_like(tgt_chk)], dim=1)
        sol_fit_c = torch.linalg.lstsq(A_fit_c, y_raw_39_c.unsqueeze(1)).solution.squeeze(1)
        slope39_c, bias39_c = float(sol_fit_c[0].item()), float(sol_fit_c[1].item())
        err39_c = float(((y_raw_39_c - bias39_c) / slope39_c - tgt_chk).abs().max().item())
        g39 = get_ln_gain(lm.layers[39].post_attention_layernorm, ln_centered)
        neg39 = torch.stack([43.0 * g39 * B_VEC["A"], 43.0 * g39 * B_VEC["B"]], dim=0)
        e39 = cold_banks[bn][39]
        w_g39, st39 = solve_silent_router_gate(
            Y_tr[39], T8_tr[39], Y_val[39], T8_val[39], stock_saved[(39, e39)]["gate"],
            pos_vecs=pos39, neg_extra=neg39, pos_target=35.0, margin=4.0, l2_candidates=(2.0, 8.0, 25.0), device=exec_device,
        )
        gate_audit[bn]["L39"] = st39
        lm.layers[39].mlp.gate.weight.data[e39].copy_(w_g39.to(dtype))
        eb39 = ExpertBuilder(d0, ff_e, exec_device)
        r_out_reader = (4.0 * r39[12] - bias39_c * b39) / slope39_c
        for k in range(16):
            eb39.add_triangular_hat(b39, r_out_reader, float(k), W_emit_C[k], scale=C_OUT, half_w=0.5, k=30.0)
        eb39.write_into_expert(lm.layers[39].mlp, e39, dtype)
        save_compiled_slot(bn, 39)
        print(
            f"  [Bank C compiled] neurons=(L1:{eb1.ptr}, L34:{eb34.ptr}, L36:{eb36.ptr}, L37:{eb37.ptr}, L39:{eb39.ptr}) "
            f"| L34_bit_err={l34_err:.4f}, L39_out_err={err39_c:.4f}",
            flush=True,
        )

    compile_bank_A()
    compile_bank_B()
    compile_bank_C()

    # 5. Standalone vs. Co-Compiled Evaluation (Zero Forward Hooks!)
    @torch.inference_mode()
    def eval_program_generate(prog_key: str) -> dict[str, Any]:
        items = progs[prog_key]["items"]
        cal_set = set(progs[prog_key]["cal_idx"])
        tot_ok = cal_ok = unseen_ok = cal_n = unseen_n = 0
        failures = []
        for idx, it in enumerate(items):
            enc = tok(it["prompt"], return_tensors="pt").to(exec_device)
            out = model.generate(
                **enc,
                max_new_tokens=1,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            )
            pred_tok = tok.decode([int(out[0, -1].item())])
            ok = pred_tok == it["target_tok"]
            tot_ok += int(ok)
            if idx in cal_set:
                cal_n += 1
                cal_ok += int(ok)
            else:
                unseen_n += 1
                unseen_ok += int(ok)
            if not ok and len(failures) < 6:
                failures.append(
                    {"prompt": it["prompt"], "expected": it["target_tok"], "got": pred_tok, "unseen": idx not in cal_set}
                )
        return {
            "total_correct": tot_ok,
            "total": len(items),
            "total_acc_pct": round(100.0 * tot_ok / len(items), 2),
            "cal_correct": cal_ok,
            "cal_total": cal_n,
            "cal_acc_pct": round(100.0 * cal_ok / max(cal_n, 1), 2),
            "unseen_correct": unseen_ok,
            "unseen_total": unseen_n,
            "unseen_acc_pct": round(100.0 * unseen_ok / max(unseen_n, 1), 2),
            "failures": failures,
        }

    print("\n--- Step 5: Standalone Evaluation (Hardware Isolation Baseline) ---", flush=True)
    standalone_res: dict[str, Any] = {}
    for bn in ("A", "B", "C"):
        restore_all_cold_experts()
        install_bank(bn, ALL_COMPILED_LAYERS)
        r = eval_program_generate(bn)
        standalone_res[bn] = r
        print(
            f"  [Standalone Bank {bn}] total={r['total_correct']}/{r['total']} ({r['total_acc_pct']:.2f}%) | "
            f"unseen={r['unseen_correct']}/{r['unseen_total']} ({r['unseen_acc_pct']:.2f}%)",
            flush=True,
        )

    # Install ALL 3 Banks Simultaneously
    print("\n--- Step 6: Co-Compiled Checkpoint (Banks A+B+C) & Fixed-Architecture Assertions ---", flush=True)
    restore_all_cold_experts()
    for bn in ("A", "B", "C"):
        install_bank(bn, ALL_COMPILED_LAYERS)

    # Explicit Fixed-Architecture Preservation Assertions
    n_comp_params = sum(p.numel() for p in model.parameters())
    comp_param_shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    shapes_identical = comp_param_shapes == stock_param_shapes
    emb_diff = float((lm.embed_tokens.weight.detach().float().cpu() - emb_orig.float()).abs().max().item())
    lmh_diff = float((model.lm_head.weight.detach().float().cpu() - lmh_orig.float()).abs().max().item())

    attn_untouched = 0
    se_untouched = 0
    ln_untouched = 0
    for li in range(L):
        blk = lm.layers[li]
        mod_a = blk.self_attn if tcfg.layer_types[li] == "full_attention" else blk.linear_attn
        if _hash_module_params(mod_a) == attn_hashes_stock[li]:
            attn_untouched += 1
        se_now = _hash_module_params(blk.mlp.shared_expert) + ":" + _hash_module_params(blk.mlp.shared_expert_gate)
        if se_now == se_hashes_stock[li]:
            se_untouched += 1
        ln_now = _hash_module_params(blk.input_layernorm) + ":" + _hash_module_params(blk.post_attention_layernorm)
        if ln_now == ln_hashes_stock[li]:
            ln_untouched += 1
    final_norm_identical = _hash_module_params(lm.norm) == final_norm_hash_stock

    routed_hashes_now = _snapshot_routed_expert_hashes(lm, L, E)
    expected_modified_slots = {(li, cold_banks[bn][li]) for bn in ("A", "B", "C") for li in ALL_COMPILED_LAYERS}
    modified_routed_slots = {
        slot for slot, h_now in routed_hashes_now.items() if h_now != routed_hashes_stock[slot]
    }
    untouched_routed_experts = L * E - len(modified_routed_slots)

    preservation_assertions = {
        "stock_params": n_stock_params,
        "compiled_params": n_comp_params,
        "delta_params": n_comp_params - n_stock_params,
        "param_shapes_identical": shapes_identical,
        "embed_tokens_max_abs_diff": emb_diff,
        "lm_head_max_abs_diff": lmh_diff,
        "attention_layers_bit_identical": f"{attn_untouched}/{L}",
        "shared_expert_layers_bit_identical": f"{se_untouched}/{L}",
        "layernorm_layers_bit_identical": f"{ln_untouched}/{L}",
        "final_norm_bit_identical": final_norm_identical,
        "modified_routed_experts": len(modified_routed_slots),
        "expected_modified_routed_experts": len(expected_modified_slots),
        "modified_slots_match_selected_cold_experts": modified_routed_slots == expected_modified_slots,
        "untouched_routed_experts": untouched_routed_experts,
        "total_routed_experts": L * E,
        "untouched_routed_experts_pct": round(100.0 * untouched_routed_experts / (L * E), 4),
        "forward_hooks_during_eval": 0,
    }

    assert preservation_assertions["delta_params"] == 0, "Parameter count changed!"
    assert shapes_identical, "Tensor shapes changed!"
    assert emb_diff == 0.0, f"embed_tokens changed ({emb_diff})!"
    assert lmh_diff == 0.0, f"lm_head changed ({lmh_diff})!"
    assert attn_untouched == L, f"Attention layers modified ({attn_untouched}/{L})!"
    assert se_untouched == L, f"Shared experts modified ({se_untouched}/{L})!"
    assert ln_untouched == L and final_norm_identical, "LayerNorm weights modified!"
    assert len(modified_routed_slots) == 15 and modified_routed_slots == expected_modified_slots, (
        f"Expected exact 15 compiled experts, found {len(modified_routed_slots)}!"
    )
    print(f"  [FIXED-ARCHITECTURE ASSERTIONS PASSED] {json.dumps(preservation_assertions, indent=2)}", flush=True)

    # Evaluate Co-Compiled A+B+C Accuracy (Zero Hooks!)
    cocompiled_res: dict[str, Any] = {}
    for bn in ("A", "B", "C"):
        r = eval_program_generate(bn)
        cocompiled_res[bn] = r
        delta_acc = round(r["total_acc_pct"] - standalone_res[bn]["total_acc_pct"], 2)
        print(
            f"  [Co-Compiled Bank {bn}] total={r['total_correct']}/{r['total']} ({r['total_acc_pct']:.2f}%, crosstalk={delta_acc:+.2f}%) | "
            f"unseen={r['unseen_correct']}/{r['unseen_total']} ({r['unseen_acc_pct']:.2f}%)",
            flush=True,
        )

    agg_total_ok = sum(cocompiled_res[bn]["total_correct"] for bn in ("A", "B", "C"))
    agg_total_n = sum(cocompiled_res[bn]["total"] for bn in ("A", "B", "C"))
    agg_unseen_ok = sum(cocompiled_res[bn]["unseen_correct"] for bn in ("A", "B", "C"))
    agg_unseen_n = sum(cocompiled_res[bn]["unseen_total"] for bn in ("A", "B", "C"))
    print(
        f"  [AGGREGATE A+B+C] total={agg_total_ok}/{agg_total_n} ({100.0 * agg_total_ok / agg_total_n:.2f}%) | "
        f"unseen={agg_unseen_ok}/{agg_unseen_n} ({100.0 * agg_unseen_ok / agg_unseen_n:.2f}%)",
        flush=True,
    )

    # Evaluate Co-Compiled Host Preservation on Disjoint WIKI2_TEST (Zero Hooks!)
    full_wiki, _ = eval_wiki2_full_with_logits(
        model, test_chunks, stock_logits=stock_logits, device=exec_device, batch_size=args.batch_size
    )
    full_boot = paired_bootstrap_ci(stock_wiki, full_wiki, n_boot=args.n_boot)
    full_chat = None
    if not args.skip_chat_audit:
        full_chat = run_chat_audit(model, tok, stock_replies=stock_replies, device=exec_device, max_new=96)
    print(
        f"  [Host Preservation WIKI2_TEST] PPL={full_wiki['ppl']:.6f} "
        f"(dPPL={full_boot['delta_ppl']:+.6f}, 95% CI={full_boot['delta_ppl_ci95']}, covers_zero={full_boot['ci95_covers_zero']}) | "
        f"top1={full_wiki['top1_argmax_match_pct']:.4f}% | "
        f"bit_exact={full_wiki['bit_exact_token_pct']:.4f}% ({full_wiki['bit_exact_tokens']}/{full_wiki['total_tokens']})"
        + (f" | chat_match={full_chat['exact_match_vs_stock_count']}/4, loops={full_chat['total_ngram6_loops']}" if full_chat else ""),
        flush=True,
    )

    # 7. Routing Selectivity Matrix (4 Input Sources x 3 Expert Banks)
    print("\n--- Step 7: Routing Selectivity Matrix (Prog A / B / C / WIKI2_TEST x Banks A / B / C) ---", flush=True)

    @torch.inference_mode()
    def measure_routing_selectivity(mode: str, inputs: list[Any], layers_measure: list[int]) -> dict[str, Any]:
        hits = {bn: {li: 0 for li in layers_measure} for bn in ("A", "B", "C")}
        top1_hits = {bn: {li: 0 for li in layers_measure} for bn in ("A", "B", "C")}
        tot_toks = 0
        hooks = []
        for li in layers_measure:
            def mk(idx):
                def hk(_m, _i, out):
                    nonlocal tot_toks
                    _, _, indices = out
                    idx_check = indices[-1:] if mode == "last_tok" else indices
                    if idx == layers_measure[0]:
                        tot_toks += int(idx_check.shape[0])
                    for bn in ("A", "B", "C"):
                        e = cold_banks[bn][idx]
                        hits[bn][idx] += int((idx_check == e).any(dim=-1).sum().item())
                        top1_hits[bn][idx] += int((idx_check[:, 0] == e).sum().item())
                return hk
            hooks.append(lm.layers[li].mlp.gate.register_forward_hook(mk(li)))

        if mode == "last_tok":
            for it in inputs:
                model(tok.encode(it["prompt"], return_tensors="pt").to(exec_device))
        else:
            for i in range(0, len(inputs), args.batch_size):
                model(torch.cat(inputs[i : i + args.batch_size], dim=0).to(exec_device))
        for h in hooks:
            h.remove()

        summary: dict[str, Any] = {}
        for bn in ("A", "B", "C"):
            tot_h = sum(hits[bn].values())
            tot_t1 = sum(top1_hits[bn].values())
            denom = max(tot_toks * len(layers_measure), 1)
            summary[f"bank_{bn}"] = {
                "total_hits": tot_h,
                "opportunities": denom,
                "topk_rate_pct": round(100.0 * tot_h / denom, 5),
                "top1_rate_pct": round(100.0 * tot_t1 / denom, 5),
                "hits_by_layer": {f"L{li}": hits[bn][li] for li in layers_measure},
                "tokens_measured": tot_toks,
            }
        return summary

    selectivity = {
        "program_A_prompts": measure_routing_selectivity("last_tok", progs["A"]["items"], ALL_COMPILED_LAYERS),
        "program_B_prompts": measure_routing_selectivity("last_tok", progs["B"]["items"], ALL_COMPILED_LAYERS),
        "program_C_prompts": measure_routing_selectivity("last_tok", progs["C"]["items"], ALL_COMPILED_LAYERS),
        "wiki2_test_all_layers": measure_routing_selectivity("all_toks", test_chunks, ALL_COMPILED_LAYERS),
    }
    wiki2_cold_hits_total = sum(
        selectivity["wiki2_test_all_layers"][f"bank_{bn}"]["total_hits"] for bn in ("A", "B", "C")
    )
    wiki2_cold_opps_total = sum(
        selectivity["wiki2_test_all_layers"][f"bank_{bn}"]["opportunities"] for bn in ("A", "B", "C")
    )
    for src, row in selectivity.items():
        print(
            f"  [Selectivity | {src:22s}] "
            f"BankA={row['bank_A']['topk_rate_pct']:8.4f}% | "
            f"BankB={row['bank_B']['topk_rate_pct']:8.4f}% | "
            f"BankC={row['bank_C']['topk_rate_pct']:8.4f}%",
            flush=True,
        )
    print(f"  [WIKI2_TEST Cold-Expert Prose Hits] {wiki2_cold_hits_total} / {wiki2_cold_opps_total}", flush=True)

    def strip_chunks(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("chunk_nlls", "chunk_toks")}

    report = {
        "experiment": "Pretrained-Host 3-Tenant Analytical Coprocessor Reproduction (DBOP + Silent Router Gating)",
        "model": args.model,
        "revision": args.revision or "main",
        "dtype": args.dtype,
        "seed": args.seed,
        "device": exec_device,
        "gpu": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "compiled_layers": {"entry_layer": ENTRY_LAYER, "core_layers": CORE_LAYERS, "all_layers": ALL_COMPILED_LAYERS},
        "fixed_architecture_preservation_assertions": preservation_assertions,
        "wiki2_three_way_disjoint_audit": split_audit,
        "cold_expert_profile": cold_profile_summary,
        "silent_gate_calibration_audit": gate_audit,
        "l1_input_parser_generalization": {"A": parse_stats_A, "B": parse_stats_B, "C": parse_stats_C},
        "multi_tenant_programs": {
            "aggregate_cocompiled": {
                "total_correct": agg_total_ok,
                "total": agg_total_n,
                "total_acc_pct": round(100.0 * agg_total_ok / agg_total_n, 2),
                "unseen_correct": agg_unseen_ok,
                "unseen_total": agg_unseen_n,
                "unseen_acc_pct": round(100.0 * agg_unseen_ok / agg_unseen_n, 2),
            },
            "standalone": standalone_res,
            "cocompiled_all_3": cocompiled_res,
            "crosstalk_delta_pct": {
                bn: round(cocompiled_res[bn]["total_acc_pct"] - standalone_res[bn]["total_acc_pct"], 2)
                for bn in ("A", "B", "C")
            },
        },
        "host_preservation_wiki2_test": {
            "stock": strip_chunks(stock_wiki),
            "compiled": strip_chunks(full_wiki),
            "bootstrap_vs_stock": full_boot,
            "cold_expert_prose_hits": wiki2_cold_hits_total,
            "cold_expert_prose_opportunities": wiki2_cold_opps_total,
        },
        "chat_audit": {"stock": stock_chat, "compiled": full_chat} if not args.skip_chat_audit else None,
        "routing_selectivity_matrix": selectivity,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== ALL DONE in {report['elapsed_sec']}s | Saved -> {args.out} ===", flush=True)

    # Cleanly release GPU memory
    del model, stock_logits, V_bus, cov_core, W_lmh
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
