# -*- coding: utf-8 -*-
"""
Echt-Test auf dem KOMPLETTEN Qwen3-4B (alle 36 Layer, ~3,6 Mrd. Linear-Gewichte):
Vergleicht ohne jegliches Training (reines Verpacken!):
  1. Original BF16 (16,0 Bit/P)
  2. Standard 2-Bit Skalar RTN-128 (2,12 Bit/P)
  3. Welle Log-Polar 2,06 Bit/P (1b Amp + 3b Phase + Gruppen-Skala)
  4. Welle Log-Polar 2,56 Bit/P (2b Amp + 3b Phase + Gruppen-Skala)
  5. Welle Log-Polar 3,06 Bit/P (2b Amp + 4b Phase + Gruppen-Skala)
  6. Standard 4-Bit Skalar RTN-128 (4,12 Bit/P)
Misst echte Perplexität auf ungesehenen deutschen Wikipedia-Texten UND echte Chat-Antworten!
"""
import gc
import glob
import logging
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B"
RAW_DIR = r"c:\Users\Konrad\Downloads\Ki entwicklung\wellen_pyramide\data\raw_long"

TEST_PROMPTS = [
    "Wie schnell fährt ein Auto, das in 35 Minuten 45 Kilometer zurücklegt im Schnitt? Antworte knapp.",
    "Erkläre in 2 kurzen Sätzen auf Deutsch, warum der Himmel blau ist.",
    "Schreibe eine kurze Python-Funktion is_prime(n), die prüft, ob n eine Primzahl ist.",
]


@torch.no_grad()
def quant_rtn(W: torch.Tensor, bits: int, group_size: int = 128):
    M, N = W.shape
    Wg = W.float().view(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    scale = Wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / max(qmax, 1)
    q = torch.clamp(torch.round(Wg / scale), qmin, qmax)
    return (q * scale).view(M, N).to(W.dtype)


@torch.no_grad()
def quant_log_polar_grouped(W: torch.Tensor, amp_bits: int, phase_bits: int, group_pairs: int = 128):
    """
    Achse 3: Welle Log-Polar mit Gruppen-Normalisierung (128 Paare = 256 Gewichte teilen 1 FP16-Skala -> +0,0625 Bit/P!).
    Jedes Gewichtspaar (w_a, w_b) wird als komplexe Welle r * e^{i*phi} verpackt:
      - Phase phi gleichmäßig auf dem Einheitskreis (2^phase_bits Winkel)
      - Normierte Amplitude r/group_rms auf 2^amp_bits optimale Lloyd-Max-Stufen (Rayleigh-optimal!)
    """
    M, N = W.shape
    pairs = W.float().view(-1, group_pairs, 2)  # (G, 128, 2)
    re, im = pairs[..., 0], pairs[..., 1]
    r = torch.sqrt(re * re + im * im + 1e-12)   # (G, 128)
    phi = torch.atan2(im, re)

    # Gruppen-Skala (RMS der Radien pro 128 Paare)
    g_scale = torch.sqrt((r * r).mean(dim=1, keepdim=True) + 1e-12)  # (G, 1)
    r_norm = r / g_scale

    # Optimale universelle Rayleigh-Stufen (einmalig für Standard-Normal-Paare gültig -> 0 KB Extra-Codebook!)
    if amp_bits == 1:
        # 2 Stufen: klein vs. groß (Rayleigh-Lloyd-Max)
        centers = torch.tensor([0.52, 1.32], device=W.device)
    elif amp_bits == 2:
        # 4 Stufen (Rayleigh-Lloyd-Max)
        centers = torch.tensor([0.34, 0.76, 1.24, 1.92], device=W.device)
    else:
        centers = torch.linspace(0.2, 2.4, 1 << amp_bits, device=W.device)

    # Nächste Amplituden-Stufe + nächste Phasen-Stufe
    ix = (r_norm.unsqueeze(-1) - centers).abs().argmin(dim=-1)
    r_rec = centers[ix] * g_scale

    n_ph = 1 << phase_bits
    step = 2.0 * math.pi / n_ph
    ph_q = torch.round(phi / step) * step

    rec = torch.stack([r_rec * torch.cos(ph_q), r_rec * torch.sin(ph_q)], dim=-1)
    return rec.view(M, N).to(W.dtype)


def load_eval_tokens(tok, n_chunks=12, seq_len=512):
    files = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    with open(files[-1], "r", encoding="utf-8", errors="ignore") as f:
        buf = f.read(1_500_000)
    parts = [p.strip() for p in buf.split("\n\n") if len(p.strip()) > 1500]
    chunks = []
    for p in parts:
        ids = tok.encode(p, add_special_tokens=False)
        if len(ids) >= seq_len:
            chunks.append(torch.tensor([ids[:seq_len]], dtype=torch.long))
        if len(chunks) >= n_chunks:
            break
    return chunks


@torch.no_grad()
def eval_model(model, tok, eval_chunks):
    model.eval()
    losses = []
    for ids in eval_chunks:
        ids = ids.cuda()
        out = model(input_ids=ids, labels=ids, use_cache=False)
        losses.append(out.loss.item())
    ppl = math.exp(min(sum(losses) / len(losses), 20.0))

    answers = []
    for p in TEST_PROMPTS:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(txt, return_tensors="pt").to("cuda")
        out = model.generate(
            **inp, max_new_tokens=90, do_sample=False,
            use_cache=True, pad_token_id=tok.eos_token_id,
        )
        ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        answers.append(ans.replace("\n", " ")[:180])
    return ppl, answers


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    print("Lade Qwen3-4B (BF16) auf GPU + sichere Original-Gewichte im RAM...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_chunks = load_eval_tokens(tok, n_chunks=10, seq_len=512)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    # Alle 36*7 = 252 Linear-Layer in den Decoder-Blöcken identifizieren & Original auf CPU sichern
    target_linears = []
    orig_cpu = {}
    for li, layer in enumerate(model.model.layers):
        for sub_name, mod in [
            ("q", layer.self_attn.q_proj),
            ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj),
            ("o", layer.self_attn.o_proj),
            ("gate", layer.mlp.gate_proj),
            ("up", layer.mlp.up_proj),
            ("down", layer.mlp.down_proj),
        ]:
            key = f"L{li}.{sub_name}"
            target_linears.append((key, mod))
            orig_cpu[key] = mod.weight.detach().cpu().clone()

    total_lin = sum(w.numel() for w in orig_cpu.values())
    print(f"Gesichert: {len(target_linears)} Linear-Layer ({total_lin/1e9:.2f} Mrd. Parameter) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB\n")

    configs = [
        ("Original BF16 (Referenz)", 16.00, None),
        ("Standard 4-Bit RTN-128", 4.125, lambda w: quant_rtn(w, 4, 128)),
        ("Welle Log-Polar 3,06 Bit (2bA+4bP)", 3.0625, lambda w: quant_log_polar_grouped(w, 2, 4, 128)),
        ("Welle Log-Polar 2,56 Bit (2bA+3bP)", 2.5625, lambda w: quant_log_polar_grouped(w, 2, 3, 128)),
        ("Welle Log-Polar 2,06 Bit (1bA+3bP)", 2.0625, lambda w: quant_log_polar_grouped(w, 1, 3, 128)),
        ("Standard 2-Bit RTN-128", 2.125, lambda w: quant_rtn(w, 2, 128)),
    ]

    summary = []
    for label, bpp, fn in configs:
        t0 = time.time()
        if fn is not None:
            for key, mod in target_linears:
                w_gpu = orig_cpu[key].to("cuda")
                mod.weight.data.copy_(fn(w_gpu))
                del w_gpu
        torch.cuda.synchronize()
        q_s = time.time() - t0
        ppl, answers = eval_model(model, tok, eval_chunks)
        s1t = (1e12 * bpp / 8.0) / 1e9
        summary.append((label, bpp, 16.0 / bpp, s1t, ppl, q_s))
        print(f"\n=== {label} ({bpp:.2f} Bit/P | 1T={s1t:.0f} GB | Packzeit {q_s:.1f}s) -> PPL = {ppl:.2f} ===")
        for q, a in zip(TEST_PROMPTS, answers):
            print(f"  Q: {q[:58]}...\n  A: {a}")

    print("\n" + "=" * 92)
    print(f"{'Methode (alle 36 Layer Qwen3-4B)':38s} | {'Bit/P':>5s} | {'Fakt.':>5s} | {'1T-GB':>6s} | {'PPL ↓':>8s}")
    print("-" * 92)
    for label, bpp, fac, s1t, ppl, _ in summary:
        print(f"{label:38s} | {bpp:5.2f} | {fac:4.1f}x | {s1t:5.0f}G | {ppl:8.2f}")


if __name__ == "__main__":
    main()
