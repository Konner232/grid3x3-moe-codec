# -*- coding: utf-8 -*-
"""
Weg A: Aktivierungs-gewichtetes (AWQ-Prinzip) 3x3-Gitter A+B (+3-Bit-Richtung) + Ausreißer-Schutz
=================================================================================================
0 Extra-Bits bei der Inferenz (Spalten-Skala s_j^alpha wird in den vorherigen RMSNorm gefaltet!):
  1. Misst auf 32 echten deutschen/Code-Kalibrierungs-Sequenzen die mittlere Aktivierungsstärke s_j
     jeder Eingangs-Spalte (dauert ~3 Sekunden).
  2. Skaliert W_scaled = W * s_j^0.5 -> wichtige Spalten bekommen automatisch Vorrang beim
     Ausreißer-Schutz UND im 3x3-K-Means-Codebook!
  3. Packt alle 34 inneren MLP-Blöcke von Qwen3-4B (102 Matrizen) mit 0,5 % und 1,0 % Ausreißer-Schutz
     und misst echte deutsche Wikipedia-Perplexität + echte Antworten!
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
def collect_activation_scales(model, calib_chunks, target_dict):
    """Sammelt pro Linear-Layer die mittlere Absolut-Aktivierung pro Eingangs-Spalte s_j = mean(|x_j|)."""
    sums = {}
    cnts = {}
    handles = []

    for key, mod in target_dict.items():
        def make_hook(k):
            def fn(m, inp, out):
                x = inp[0].detach().float().abs().reshape(-1, inp[0].shape[-1])
                s = x.mean(dim=0)
                if k not in sums:
                    sums[k] = s
                    cnts[k] = 1
                else:
                    sums[k] = sums[k] + s
                    cnts[k] += 1
            return fn
        handles.append(mod.register_forward_hook(make_hook(key)))

    for ids in calib_chunks:
        model(input_ids=ids.cuda(), use_cache=False)

    for h in handles:
        h.remove()

    return {k: (sums[k] / cnts[k]).clamp(min=1e-4) for k in sums}


@torch.no_grad()
def quant_grid3x3_awq(W: torch.Tensor, act_scale: torch.Tensor, outlier_frac: float = 0.005, alpha: float = 0.5):
    """
    Aktivierungs-gewichtetes 3x3-Gitter (AWQ-Prinzip):
      W_s = W * (act_scale ** alpha)  -> Ausreißer & 3x3-K-Means optimieren direkt den echten Output-Fehler!
      W_rec = Q(W_s) / (act_scale ** alpha)
    """
    Wf = W.float()
    s = (act_scale.to(W.device).float() ** alpha).unsqueeze(0)  # (1, N)
    Ws = Wf * s

    flat = Ws.reshape(-1)
    samp = flat[::max(1, flat.numel() // 200_000)].abs()
    thresh = torch.quantile(samp, 1.0 - outlier_frac)
    mask = Ws.abs() >= thresh
    W_out = torch.where(mask, Ws, torch.zeros_like(Ws))
    W_clean = torch.where(mask, torch.zeros_like(Ws), Ws)

    blocks, meta = extract_3x3_blocks(W_clean)
    cbA = train_kmeans_gpu(blocks, K=256, n_iters=10, sample_n=60_000)
    _, _, recA = encode_directional(blocks, cbA)
    rem = blocks - recA
    cbB = train_kmeans_gpu(rem, K=256, n_iters=10, sample_n=60_000)
    _, _, recB = encode_directional(rem, cbB)

    Ws_rec = reconstruct_from_blocks(recA + recB, meta) + W_out
    W_rec = Ws_rec / s
    return W_rec.to(W.dtype)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    print("=== WEG A: AWQ-gewichtetes 3x3-Gitter A+B (+Richtung) auf komplettem Qwen3-4B (36 Layer) ===\n")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    # 16 Kalibrierungs-Chunks (getrennt von den 10 Eval-Chunks!)
    all_chunks = load_eval_tokens(tok, n_chunks=26, seq_len=512)
    eval_chunks = all_chunks[:10]
    calib_chunks = all_chunks[10:]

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

    t_cal = time.time()
    act_scales = collect_activation_scales(model, calib_chunks, dict(inner_mlp_mods))
    print(f"Aktivierungs-Skalen für {len(act_scales)} MLP-Matrizen auf {len(calib_chunks)} Chunks gemessen ({time.time()-t_cal:.1f}s).")

    # Empfindliche Layer auf Welle 3,56 Bit
    for k, m in sens_mods:
        w = orig_cpu[k].to("cuda")
        m.weight.data.copy_(quant_log_polar_fixed(w, 3, 4, 128, use_hadamard=False))
        del w

    summary = [
        ("Original BF16 (Referenz)", 16.00, 8.28),
        ("Standard 4-Bit RTN-128 (Referenz)", 4.12, 9.18),
        ("3x3 A+B (+Richt.) + 0,5% Ausreißer (ohne AWQ)", 2.66, 17.52),
        ("3x3 A+B (+Richt.) + 1,0% Ausreißer (ohne AWQ)", 2.81, 13.69),
    ]

    for label, frac in [
        ("AWQ 3x3 A+B (+Richt.) + 0,5% Ausreißer", 0.005),
        ("AWQ 3x3 A+B (+Richt.) + 1,0% Ausreißer", 0.010),
    ]:
        t0 = time.time()
        for idx, (k, m) in enumerate(inner_mlp_mods, 1):
            w = orig_cpu[k].to("cuda")
            m.weight.data.copy_(quant_grid3x3_awq(w, act_scales[k], outlier_frac=frac, alpha=0.5))
            del w
            if idx % 34 == 0:
                print(f"  [{label}] {idx}/{len(inner_mlp_mods)} MLP-Matrizen gepackt ({time.time()-t0:.1f}s)")
        torch.cuda.synchronize()
        ppl, ans = eval_model(model, tok, eval_chunks)
        mlp_bpp = 2.45 + frac * 32.0
        eff_1t = 0.05 * 3.5625 + 0.95 * mlp_bpp
        summary.append((label, eff_1t, ppl))
        print(f"\n--- {label} (1T-MoE={eff_1t:.2f}b = {eff_1t*125:.0f} GB | {time.time()-t0:.1f}s) -> PPL = {ppl:.2f} ---")
        for q, a in zip(TEST_PROMPTS, ans):
            print(f"  Q: {q[:52]}... -> {a}")

    print("\n" + "=" * 90)
    print(f"{'Weg A — AWQ 3x3-Gitter (alle 36 Layer Qwen3-4B)':52s} | {'1T-Bit':>6s} | {'1T-GB':>6s} | {'PPL ↓':>7s}")
    print("-" * 90)
    for lbl, b1t, ppl in summary:
        print(f"{lbl:52s} | {b1t:6.2f} | {b1t*125:5.0f}G | {ppl:7.2f}")


if __name__ == "__main__":
    main()
