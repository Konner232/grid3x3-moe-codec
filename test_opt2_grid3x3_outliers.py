# -*- coding: utf-8 -*-
"""
OPTION 2 (Separat): Rettung des 3x3-Gitters (2-Stufen A+B + 3-Bit-Richtung) durch Ausreißer-Schutz
==================================================================================================
Testet komplett getrennt auf demselben kompletten Qwen3-4B (alle 36 Layer):
  - Empfindliche Layer (Attention + L0/L35): Welle 3,56 Bit
  - Alle 34 inneren MLP-Blöcke (102 Matrizen = 95 % in einem 1T-MoE):
      Variante 2a: 3x3 A+B (+Richtung, 2,45b) + 0,5 % Ausreißer-Schutz -> ~2,61 Bit/P (1T = 326 GB)
      Variante 2b: 3x3 A+B (+Richtung, 2,45b) + 1,0 % Ausreißer-Schutz -> ~2,77 Bit/P (1T = 346 GB)
Prüft exakt, ob das Abspalten der 0,5–1 % extremen Ausreißer vor K-Means die Perplexität von 439,7
zurück in den nutzbaren Bereich (~10–15) rettet!
"""
import logging
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_grid3x3 import (
    encode_directional,
    extract_3x3_blocks,
    reconstruct_from_blocks,
    train_kmeans_gpu,
)
from test_full_qwen3_wave import MODEL_ID, TEST_PROMPTS, eval_model, load_eval_tokens
from test_full_qwen3_wave_fix import quant_log_polar_fixed


@torch.no_grad()
def quant_grid3x3_ab_dir_outliers(W: torch.Tensor, outlier_frac: float = 0.005):
    """Spaltet Top-Ausreißer ab, packt den sauberen Rest ins 3x3-Gitter (A+B + Richtung), addiert Ausreißer exakt zurück."""
    Wf = W.float()
    flat = Wf.reshape(-1)
    samp = flat[::max(1, flat.numel() // 200_000)].abs()
    thresh = torch.quantile(samp, 1.0 - outlier_frac)
    mask = Wf.abs() >= thresh
    W_out = torch.where(mask, Wf, torch.zeros_like(Wf))
    W_clean = torch.where(mask, torch.zeros_like(Wf), Wf)

    blocks, meta = extract_3x3_blocks(W_clean)
    cbA = train_kmeans_gpu(blocks, K=256, n_iters=10, sample_n=60_000)
    _, _, recA = encode_directional(blocks, cbA)
    rem = blocks - recA
    cbB = train_kmeans_gpu(rem, K=256, n_iters=10, sample_n=60_000)
    _, _, recB = encode_directional(rem, cbB)
    W_rec = reconstruct_from_blocks(recA + recB, meta) + W_out
    return W_rec.to(W.dtype)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    print("\n=== OPTION 2 (Separat): 3x3-Gitter A+B (+Richtung) MIT Ausreißer-Schutz (alle 36 Layer Qwen3-4B) ===\n")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_chunks = load_eval_tokens(tok, n_chunks=10, seq_len=512)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    sens_mods, inner_mlp_mods = [], []
    orig_cpu = {}
    for li, layer in enumerate(model.model.layers):
        for sn, m in [
            ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
        ]:
            k = f"L{li}.{sn}"
            sens_mods.append((k, m))
            orig_cpu[k] = m.weight.detach().cpu().clone()
        for sn, m in [
            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj),
        ]:
            k = f"L{li}.{sn}"
            (sens_mods if li in (0, 35) else inner_mlp_mods).append((k, m))
            orig_cpu[k] = m.weight.detach().cpu().clone()

    # Empfindliche Layer auf Welle 3,56 Bit
    for k, m in sens_mods:
        w = orig_cpu[k].to("cuda")
        m.weight.data.copy_(quant_log_polar_fixed(w, 3, 4, 128, use_hadamard=False))
        del w

    summary = [
        ("Original BF16 (Referenz)", 16.00, 8.28),
        ("Standard 4-Bit RTN-128 (Referenz)", 4.12, 9.18),
        ("3x3 A+B (+Richt.) OHNE Ausreißer-Schutz", 2.51, 439.68),
    ]

    for label, frac in [
        ("3x3 A+B (+Richt.) + 0,5% Ausreißer", 0.005),
        ("3x3 A+B (+Richt.) + 1,0% Ausreißer", 0.010),
    ]:
        t0 = time.time()
        for idx, (k, m) in enumerate(inner_mlp_mods, 1):
            w = orig_cpu[k].to("cuda")
            m.weight.data.copy_(quant_grid3x3_ab_dir_outliers(w, outlier_frac=frac))
            del w
            if idx % 34 == 0:
                print(f"  [{label}] {idx}/{len(inner_mlp_mods)} MLP-Matrizen gepackt ({time.time()-t0:.1f}s)")
        torch.cuda.synchronize()
        ppl, ans = eval_model(model, tok, eval_chunks)
        mlp_bpp = 2.45 + frac * 32.0  # 16b Wert + 16b Index pro Ausreißer
        eff_1t = 0.05 * 3.5625 + 0.95 * mlp_bpp
        summary.append((label, eff_1t, ppl))
        print(f"\n--- {label} (1T-MoE={eff_1t:.2f}b = {eff_1t*125:.0f} GB | {time.time()-t0:.1f}s) -> PPL = {ppl:.2f} ---")
        for q, a in zip(TEST_PROMPTS, ans):
            print(f"  Q: {q[:52]}... -> {a}")

    print("\n" + "=" * 86)
    print(f"{'Option 2 — 3x3-Gitter Rettung (alle 36 Layer Qwen3-4B)':48s} | {'1T-Bit':>6s} | {'1T-GB':>6s} | {'PPL ↓':>7s}")
    print("-" * 86)
    for lbl, b1t, ppl in summary:
        print(f"{lbl:48s} | {b1t:6.2f} | {b1t*125:5.0f}G | {ppl:7.2f}")


if __name__ == "__main__":
    main()
