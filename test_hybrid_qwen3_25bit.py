# -*- coding: utf-8 -*-
"""
Punkt A: Hybrid-Kompression auf dem KOMPLETTEN Qwen3-4B (alle 36 Layer, 3,63 Mrd. Gewichte)
===========================================================================================
- Empfindliche Layer (alle Attention q/k/v/o + Rand-MLPs Layer 0 & 35): Welle Log-Polar 3,56 Bit (ohne Hadamard)
- Alle 34 inneren MLP-Blöcke (102 große Matrizen = 72 % von Qwen3-4B, ~95 % in einem 1T-MoE wie Kimi K3!):
    Variante 1: Welle Log-Polar 3,06 Bit (ohne Hadamard) -> Vergleichsbasis
    Variante 2: Konrads 3x3-Gitter 2-Stufen A+B + 3-Bit-Richtung (2,45 Bit/P, 9 KB L1-Codebook!)
    Variante 3: Konrads 3x3-Gitter Kombi Amp4 + A+B + Richtung (2,89 Bit/P, 9 KB L1-Codebook!)
Misst echte deutsche Wikipedia-Perplexität + echte Chat-Antworten (inkl. 35 Min / 45 km)!
"""
import logging
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablation_grid3x3 import quantize_scale_4bit
from bench_grid3x3 import (
    encode_directional,
    extract_3x3_blocks,
    reconstruct_from_blocks,
    train_kmeans_gpu,
)
from test_full_qwen3_wave import MODEL_ID, TEST_PROMPTS, eval_model, load_eval_tokens
from test_full_qwen3_wave_fix import quant_log_polar_fixed


@torch.no_grad()
def quant_grid3x3_ab_dir(W: torch.Tensor, use_amp4: bool = False):
    """Konrads 3x3-Gitter 2-Stufen A+B + 3-Bit-Richtungs-Index (2,45 Bit/P bzw. 2,89 Bit/P mit Amp4)."""
    blocks, meta = extract_3x3_blocks(W.float())
    if use_amp4:
        norms = blocks.norm(dim=1, keepdim=True).clamp(min=1e-6)
        b_in = blocks / norms
        norms_q4 = quantize_scale_4bit(norms.squeeze(1)).unsqueeze(1)
    else:
        b_in = blocks
        norms_q4 = None

    cbA = train_kmeans_gpu(b_in, K=256, n_iters=10, sample_n=60_000)
    _, _, recA = encode_directional(b_in, cbA)
    rem = b_in - recA
    cbB = train_kmeans_gpu(rem, K=256, n_iters=10, sample_n=60_000)
    _, _, recB = encode_directional(rem, cbB)
    rec = (recA + recB) * norms_q4 if use_amp4 else (recA + recB)
    return reconstruct_from_blocks(rec, meta).to(W.dtype)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    print("=== PUNKT A: Hybrid-Kompression über ALLE 36 Layer von Qwen3-4B ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_chunks = load_eval_tokens(tok, n_chunks=10, seq_len=512)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    attn_mods, edge_mlp_mods, inner_mlp_mods = [], [], []
    orig_cpu = {}
    for li, layer in enumerate(model.model.layers):
        for sn, m in [
            ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
        ]:
            k = f"L{li}.{sn}"
            attn_mods.append((k, m))
            orig_cpu[k] = m.weight.detach().cpu().clone()
        for sn, m in [
            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj),
        ]:
            k = f"L{li}.{sn}"
            if li in (0, 35):
                edge_mlp_mods.append((k, m))
            else:
                inner_mlp_mods.append((k, m))
            orig_cpu[k] = m.weight.detach().cpu().clone()

    p_sens = sum(orig_cpu[k].numel() for k, _ in attn_mods + edge_mlp_mods)
    p_inner = sum(orig_cpu[k].numel() for k, _ in inner_mlp_mods)
    print(f"Empfindliche Layer (Attn + L0/L35): {p_sens/1e9:.2f}B | Innere MLPs (34 Layer): {p_inner/1e9:.2f}B ({100*p_inner/(p_sens+p_inner):.1f}%)\n")

    # 1) Empfindliche Layer einmalig auf Welle Log-Polar 3,56 Bit (ohne Hadamard) packen
    t0 = time.time()
    for k, m in attn_mods + edge_mlp_mods:
        w = orig_cpu[k].to("cuda")
        m.weight.data.copy_(quant_log_polar_fixed(w, 3, 4, 128, use_hadamard=False))
        del w
    torch.cuda.synchronize()
    print(f"Empfindliche Layer in Welle 3,56 Bit gepackt ({time.time()-t0:.1f}s).")

    # Test 0: Alle Layer Welle 3,56 Bit (ohne Hadamard) als sauberer Vergleichswert
    for k, m in inner_mlp_mods:
        w = orig_cpu[k].to("cuda")
        m.weight.data.copy_(quant_log_polar_fixed(w, 3, 4, 128, use_hadamard=False))
        del w
    ppl_w35, ans_w35 = eval_model(model, tok, eval_chunks)
    print(f"\n[0] Alle Layer Welle 3,56 Bit (ohne Hadamard) -> PPL = {ppl_w35:.2f}")
    for q, a in zip(TEST_PROMPTS, ans_w35):
        print(f"  Q: {q[:52]}... -> {a}")

    variants = [
        ("Hybrid-1: Welle 3,56b + MLP 3x3 A+B (+Richt., 2,45b)", 2.45, lambda w: quant_grid3x3_ab_dir(w, use_amp4=False)),
        ("Hybrid-2: Welle 3,56b + MLP 3x3 Amp4+A+B (+Richt., 2,89b)", 2.89, lambda w: quant_grid3x3_ab_dir(w, use_amp4=True)),
    ]

    summary = [
        ("Original BF16 (Referenz)", 16.00, 16.00, 8.28),
        ("Standard 4-Bit RTN-128 (Referenz)", 4.12, 4.12, 9.18),
        ("Alle Layer Welle 3,56 Bit (ohne Hadamard)", 3.56, 3.56, ppl_w35),
    ]

    for label, mlp_bpp, fn in variants:
        t0 = time.time()
        for idx, (k, m) in enumerate(inner_mlp_mods, 1):
            w = orig_cpu[k].to("cuda")
            m.weight.data.copy_(fn(w))
            del w
            if idx % 34 == 0:
                print(f"  ... {idx}/{len(inner_mlp_mods)} MLP-Matrizen gepackt ({time.time()-t0:.1f}s)")
        torch.cuda.synchronize()
        dt = time.time() - t0
        ppl, answers = eval_model(model, tok, eval_chunks)
        eff_4b = (p_sens * 3.5625 + p_inner * mlp_bpp) / (p_sens + p_inner)
        eff_1t = 0.05 * 3.5625 + 0.95 * mlp_bpp  # 1T MoE = 95 % MLP-Experten!
        summary.append((label, eff_4b, eff_1t, ppl))
        print(f"\n=== {label} (Packzeit {dt:.1f}s | 4B={eff_4b:.2f}b | 1T-MoE={eff_1t:.2f}b = {eff_1t*125:.0f} GB) -> PPL = {ppl:.2f} ===")
        for q, a in zip(TEST_PROMPTS, answers):
            print(f"  Q: {q[:52]}... -> {a}")

    print("\n" + "=" * 102)
    print(f"{'Variante (komplettes Qwen3-4B, 36 Layer)':56s} | {'4B-Bit':>6s} | {'1T-Bit':>6s} | {'1T-GB':>6s} | {'PPL ↓':>7s}")
    print("-" * 102)
    for lbl, b4, b1t, ppl in summary:
        print(f"{lbl:56s} | {b4:6.2f} | {b1t:6.2f} | {b1t*125:5.0f}G | {ppl:7.2f}")


if __name__ == "__main__":
    main()
