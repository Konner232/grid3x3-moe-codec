# -*- coding: utf-8 -*-
"""
Fix-Test auf dem KOMPLETTEN Qwen3-4B (alle 36 Layer):
Prüft unsere Diagnose: Warum fiel Welle Log-Polar 3,06 Bit von 9,18 auf 271 PPL?
Ursache: (1) Kein 0-Level (Rauschen wurde auf 0,34*RMS aufgeblasen) + (2) Ausreißer wurden bei 1,92*RMS abgeschnitten!
Fix: (A) Optimale Stufen inkl. 0 + dynamischer Bereich bis Gruppe-Max (oder 3-Bit-Amp + 3-Bit-Phase = 3,06 Bit/P!)
     (B) Schnelle Walsh-Hadamard-Rotation (nur +/-, 0 Multiplikationen!) glättet Ausreißer vor dem Wellen-Packen!
"""
import logging
import math
import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from test_full_qwen3_wave import MODEL_ID, TEST_PROMPTS, eval_model, load_eval_tokens


def make_hadamard(n: int, device) -> torch.Tensor:
    """Orthonormale Walsh-Hadamard-Matrix H (nur +1/-1 / sqrt(n), 0 Multiplikationen!)."""
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


@torch.no_grad()
def quant_log_polar_fixed(W: torch.Tensor, amp_bits: int, phase_bits: int, group_pairs: int = 128, use_hadamard: bool = False):
    """
    Verbessertes Welle Log-Polar:
      - Optional: Block-Hadamard-Rotation (128x128) glättet Ausreißer-Spitzen vor dem Packen (exakt umkehrbar!)
      - Gruppe von `group_pairs` Paaren teilt 1 FP16-Max-Radius `r_max` (+0,0625 Bit/P)
      - Amplituden-Stufen gehen von 0 bis 1,0 * r_max (quadratisch/kubisch verdichtet für mehr Auflösung nahe 0!)
    """
    M, N = W.shape
    Wf = W.float()
    if use_hadamard:
        H = make_hadamard(128, W.device)
        Wf = (Wf.view(-1, 128) @ H).view(M, N)

    pairs = Wf.view(-1, group_pairs, 2)  # (G, 128, 2)
    re, im = pairs[..., 0], pairs[..., 1]
    r = torch.sqrt(re * re + im * im + 1e-12)
    phi = torch.atan2(im, re)

    # Gruppen-Maximum (schneidet KEINEN einzigen Ausreißer mehr ab!)
    r_max = r.amax(dim=1, keepdim=True).clamp(min=1e-8)
    r_norm = r / r_max  # [0, 1]

    # Nichtlineare Amplituden-Stufen inkl. 0 (fein bei kleinen Gewichten, reicht bis 1.0 für Ausreißer!)
    n_amp = 1 << amp_bits
    t = torch.linspace(0.0, 1.0, n_amp, device=W.device)
    centers = t ** 1.6  # z.B. bei 3-Bit (8 Stufen): 0.00, 0.04, 0.13, 0.26, 0.41, 0.59, 0.78, 1.00

    ix = (r_norm.unsqueeze(-1) - centers).abs().argmin(dim=-1)
    r_rec = centers[ix] * r_max

    n_ph = 1 << phase_bits
    step = 2.0 * math.pi / n_ph
    ph_q = torch.round(phi / step) * step

    rec = torch.stack([r_rec * torch.cos(ph_q), r_rec * torch.sin(ph_q)], dim=-1).view(M, N)
    if use_hadamard:
        rec = (rec.view(-1, 128) @ H.T).view(M, N)
    return rec.to(W.dtype)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_chunks = load_eval_tokens(tok, n_chunks=10, seq_len=512)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    target_linears = []
    orig_cpu = {}
    for li, layer in enumerate(model.model.layers):
        for sub_name, mod in [
            ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj),
        ]:
            key = f"L{li}.{sub_name}"
            target_linears.append((key, mod))
            orig_cpu[key] = mod.weight.detach().cpu().clone()

    configs = [
        ("Welle Log-Polar 3,06b (3bA+3bP, Fix)", 3.0625, lambda w: quant_log_polar_fixed(w, 3, 3, 128, False)),
        ("Welle Log-Polar 3,06b (3bA+3bP + Hadamard)", 3.0625, lambda w: quant_log_polar_fixed(w, 3, 3, 128, True)),
        ("Welle Log-Polar 2,56b (2bA+3bP + Hadamard)", 2.5625, lambda w: quant_log_polar_fixed(w, 2, 3, 128, True)),
        ("Welle Log-Polar 3,56b (3bA+4bP + Hadamard)", 3.5625, lambda w: quant_log_polar_fixed(w, 3, 4, 128, True)),
    ]

    summary = []
    for label, bpp, fn in configs:
        t0 = time.time()
        for key, mod in target_linears:
            w_gpu = orig_cpu[key].to("cuda")
            mod.weight.data.copy_(fn(w_gpu))
            del w_gpu
        torch.cuda.synchronize()
        q_s = time.time() - t0
        ppl, answers = eval_model(model, tok, eval_chunks)
        s1t = (1e12 * bpp / 8.0) / 1e9
        summary.append((label, bpp, 16.0 / bpp, s1t, ppl, q_s))
        print(f"\n=== {label} ({bpp:.2f} Bit/P | 1T={s1t:.0f} GB | {q_s:.1f}s) -> PPL = {ppl:.2f} ===")
        for q, a in zip(TEST_PROMPTS, answers):
            print(f"  Q: {q[:55]}...\n  A: {a}")

    print("\n" + "=" * 96)
    print(f"{'Methode (alle 36 Layer Qwen3-4B)':44s} | {'Bit/P':>5s} | {'Fakt.':>5s} | {'1T-GB':>6s} | {'PPL ↓':>8s}")
    print("-" * 96)
    print(f"{'Original BF16 (Referenz)':44s} | 16.00 |  1.0x |  2000G |     8.28")
    print(f"{'Standard 4-Bit RTN-128 (Referenz)':44s} |  4.12 |  3.9x |   516G |     9.18")
    for label, bpp, fac, s1t, ppl, _ in summary:
        print(f"{label:44s} | {bpp:5.2f} | {fac:4.1f}x | {s1t:5.0f}G | {ppl:8.2f}")


if __name__ == "__main__":
    main()
