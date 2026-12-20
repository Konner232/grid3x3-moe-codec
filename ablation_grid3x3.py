# -*- coding: utf-8 -*-
"""
Systematische Ablationsstudie: 3x3-Gitter, Form+Amplitude, 2-Stufen-Addition,
Richtungs-Index & Wellen-Ansatz (einzeln & kombiniert) auf echten Qwen3-4B-Gewichten.
"""
import math
import time
import torch
import torch.nn.functional as F

from bench_grid3x3 import (
    DIRECTIONS_3X3,
    encode_directional,
    encode_fixed,
    eval_quality,
    extract_3x3_blocks,
    find_qwen3_weight,
    reconstruct_from_blocks,
    train_kmeans_gpu,
)


@torch.no_grad()
def quant_rtn(W: torch.Tensor, bits: int, group_size: int = 128):
    """Standard-Skalar-Quantisierung (RTN) als fairer Maßstab bei 2 Bit & 4 Bit."""
    M, N = W.shape
    Wg = W.view(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    scale = Wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / max(qmax, 1)
    q = torch.clamp(torch.round(Wg / scale), qmin, qmax)
    return (q * scale).view(M, N)


@torch.no_grad()
def quantize_scale_4bit(scales: torch.Tensor):
    """Quantisiert positive Block-Amplituden (L2-Normen) auf 4 Bit (16 Stufen im Log-Raum)."""
    s = scales.clamp(min=1e-6)
    ls = torch.log(s)
    lo = torch.quantile(ls, 0.001)
    hi = torch.quantile(ls, 0.999)
    q = torch.clamp(torch.round((ls - lo) / (hi - lo).clamp(min=1e-6) * 15.0), 0, 15)
    ls_rec = lo + q / 15.0 * (hi - lo)
    return torch.exp(ls_rec)


@torch.no_grad()
def encode_stage(blocks: torch.Tensor, K: int, directional: bool, n_iters: int = 20):
    """Eine Codebook-Stufe (wahlweise fest oder mit 3-Bit-Richtungs-Index)."""
    cb = train_kmeans_gpu(blocks, K=K, n_iters=n_iters)
    if directional:
        _, _, rec = encode_directional(blocks, cb)
        bits = int(math.log2(K)) + 3
    else:
        idx = encode_fixed(blocks, cb)
        rec = cb[idx]
        bits = int(math.log2(K))
    return rec, bits, cb.numel() * 2 / 1024.0


@torch.no_grad()
def make_dct3x3_matrix(device):
    """Orthonormale 2D-DCT-Wellenbasis (9x9) für 3x3-Gitter (DC + Frequenzen/Wellen)."""
    n = torch.arange(3, dtype=torch.float32, device=device)
    k = torch.arange(3, dtype=torch.float32, device=device)[:, None]
    D1 = torch.cos(math.pi * (2 * n + 1) * k / 6.0)
    D1[0] *= 1.0 / math.sqrt(3.0)
    D1[1:] *= math.sqrt(2.0 / 3.0)
    # Kronecker-Produkt D1 (x) D1 -> (9, 9) orthogonal
    D2 = torch.kron(D1, D1)
    return D2


@torch.no_grad()
def encode_log_polar_pairs(W: torch.Tensor, amp_bits: int = 2, phase_bits: int = 2):
    """
    Achse 3 (Wellen-Ansatz A): Paare von Gewichten als komplexe Welle (r * e^{i*phi}):
    - Phase phi in 2^phase_bits gleichmäßige Winkel (Modulo 2*pi)
    - Log-Amplitude log(r) in 2^amp_bits Stufen
    -> (amp_bits + phase_bits) / 2 Bit pro Parameter!
    """
    M, N = W.shape
    pairs = W.view(-1, 2)
    re, im = pairs[:, 0], pairs[:, 1]
    r = torch.sqrt(re * re + im * im + 1e-12)
    phi = torch.atan2(im, re)  # [-pi, pi]

    # Phase quantisieren (gleichmäßig über den Kreis)
    n_ph = 1 << phase_bits
    step = 2.0 * math.pi / n_ph
    ph_q = torch.round(phi / step) * step

    # Amplitude quantisieren (K-Means/Quantile auf r in 2^amp_bits Stufen -> optimal für Rayleigh-Verteilung!)
    n_amp = 1 << amp_bits
    # 1D-Lloyd-Max (15 Iterationen) auf Stichprobe
    samp = r[::max(1, r.numel() // 200000)]
    qs = torch.linspace(0.05, 0.98, n_amp, device=W.device)
    centers = torch.quantile(samp, qs)
    for _ in range(15):
        d = (samp[:, None] - centers[None, :]).abs()
        ix = d.argmin(dim=1)
        for c in range(n_amp):
            m = ix == c
            if m.any():
                centers[c] = samp[m].mean()
    # Auf alle r anwenden (chunked)
    r_rec = torch.empty_like(r)
    for s in range(0, r.numel(), 262144):
        rc = r[s:s + 262144]
        ix = (rc[:, None] - centers[None, :]).abs().argmin(dim=1)
        r_rec[s:s + 262144] = centers[ix]

    rec = torch.stack([r_rec * torch.cos(ph_q), r_rec * torch.sin(ph_q)], dim=-1).view(M, N)
    bpp = (amp_bits + phase_bits) / 2.0
    return rec, bpp


def main():
    torch.manual_seed(42)
    name, W_cpu = find_qwen3_weight()
    W = W_cpu.cuda()
    M, N = W.shape
    n_params = W.numel()
    blocks, meta = extract_3x3_blocks(W)
    x_test = torch.randn(N, device="cuda")

    # Für Form+Amplitude: normierte Blöcke & 4-Bit-Amplituden
    norms = blocks.norm(dim=1, keepdim=True).clamp(min=1e-6)
    blocks_unit = blocks / norms
    norms_q4 = quantize_scale_4bit(norms.squeeze(1)).unsqueeze(1)

    # Für 2D-Wellen-Raum (DCT-3x3)
    D2 = make_dct3x3_matrix(W.device)  # (9, 9) orthogonal
    blocks_dct = blocks @ D2.T

    rows = []

    def record(group, label, W_rec, bpp, cb_kb):
        cw, cy, ey = eval_quality(W, W_rec, x_test)
        size_1t = (1e12 * bpp / 8.0) / 1e9
        rows.append((group, label, bpp, 16.0 / bpp, size_1t, cb_kb, cw, cy, ey))

    # --- REFERENZEN (Standard Skalar-Quantisierung) ---
    record("Ref", "Standard 2-Bit Skalar (RTN-128)", quant_rtn(W, 2, 128), 2.125, 0.0)
    record("Ref", "Standard 4-Bit Skalar (RTN-128)", quant_rtn(W, 4, 128), 4.125, 0.0)

    # --- 1) BASIS: 3x3-Gitter (8-Bit) ohne & mit Richtung ---
    for d in (False, True):
        tag = "+Richt." if d else "fest   "
        rec, bits, cb_kb = encode_stage(blocks, K=256, directional=d)
        bpp = bits / 9.0 + (cb_kb * 1024 * 8 / n_params)
        record("1-Basis", f"3x3 Basis 8-Bit ({tag})", reconstruct_from_blocks(rec, meta), bpp, cb_kb)

    # --- 2) SEPARAT: Nur Form + Amplitude (4-Bit Skala + 8-Bit Form) ohne & mit Richtung ---
    for d in (False, True):
        tag = "+Richt." if d else "fest   "
        rec_u, bits, cb_kb = encode_stage(blocks_unit, K=256, directional=d)
        rec = rec_u * norms_q4
        bpp = (bits + 4) / 9.0 + (cb_kb * 1024 * 8 / n_params)
        record("2-Amp", f"3x3 Form+Amp4 ({tag})", reconstruct_from_blocks(rec, meta), bpp, cb_kb)

    # --- 3) SEPARAT: Nur 2-Stufen-Addition (Muster A + Rest B) ohne & mit Richtung ---
    for d in (False, True):
        tag = "+Richt." if d else "fest   "
        recA, bA, kbA = encode_stage(blocks, K=256, directional=d)
        recB, bB, kbB = encode_stage(blocks - recA, K=256, directional=d)
        bpp = (bA + bB) / 9.0 + ((kbA + kbB) * 1024 * 8 / n_params)
        record("3-Add2", f"3x3 2-Stufen A+B ({tag})", reconstruct_from_blocks(recA + recB, meta), bpp, kbA + kbB)

    # --- 4) SEPARAT: Nur Achse 3 (Wellen-Ansatz: Log-Polar & 2D-DCT) ---
    W_lp4, bpp_lp4 = encode_log_polar_pairs(W, amp_bits=1, phase_bits=3)  # 2,0 Bit/P
    record("4-Welle", "Welle Log-Polar (1b Amp + 3b Phase)", W_lp4, bpp_lp4, 0.1)
    W_lp5, bpp_lp5 = encode_log_polar_pairs(W, amp_bits=2, phase_bits=3)  # 2,5 Bit/P
    record("4-Welle", "Welle Log-Polar (2b Amp + 3b Phase)", W_lp5, bpp_lp5, 0.1)
    # 2D-DCT-Spektrum (8-Bit Codebook im Frequenzraum) ohne & mit Richtung
    # (Hinweis: DCT ist orthogonal -> K-Means im Frequenzraum vs. Frequenz-Truncation)
    # Hier testen wir echte Wellen-Kompression: 2D-DCT mit nur 5 wichtigsten Frequenzen + 2-Stufen
    rec_dA, b_dA, kb_dA = encode_stage(blocks_dct[:, :6], K=256, directional=False)
    rec_dct_full = torch.zeros_like(blocks_dct)
    rec_dct_full[:, :6] = rec_dA
    W_dct = reconstruct_from_blocks(rec_dct_full @ D2, meta)
    record("4-Welle", "Welle 2D-DCT Tiefpass 6/9 (8-Bit)", W_dct, b_dA / 9.0 + kb_dA * 1024 * 8 / n_params, kb_dA)

    # --- 5) KOMBINIERT: Form + Amplitude + 2-Stufen-Addition (ohne & mit Richtung) ---
    for d in (False, True):
        tag = "+Richt." if d else "fest   "
        recA_u, bA, kbA = encode_stage(blocks_unit, K=256, directional=d)
        recB_u, bB, kbB = encode_stage(blocks_unit - recA_u, K=256, directional=d)
        rec = (recA_u + recB_u) * norms_q4
        bpp = (4 + bA + bB) / 9.0 + ((kbA + kbB) * 1024 * 8 / n_params)
        record("5-Kombi", f"Kombi Amp4 + A+B ({tag})", reconstruct_from_blocks(rec, meta), bpp, kbA + kbB)

    # --- 6) KOMBINIERT HIGH: 12-Bit A + 8-Bit B + Amp4 (ohne & mit Richtung) ---
    for d in (False, True):
        tag = "+Richt." if d else "fest   "
        K1 = 512 if d else 4096  # mit Richtung: 512*8=4096 effektive Muster bei nur 9 KB Codebook!
        recA_u, bA, kbA = encode_stage(blocks_unit, K=K1, directional=d, n_iters=18)
        recB_u, bB, kbB = encode_stage(blocks_unit - recA_u, K=256, directional=d, n_iters=18)
        rec = (recA_u + recB_u) * norms_q4
        bpp = (4 + bA + bB) / 9.0 + ((kbA + kbB) * 1024 * 8 / n_params)
        record("6-Kombi+", f"Kombi+ Amp4 + 4k-A + B ({tag})", reconstruct_from_blocks(rec, meta), bpp, kbA + kbB)

    print(f"=== Systematische Ablation auf {name} ({M}x{N}, {n_params/1e6:.2f} M Params) ===\n")
    print(f"{'Gruppe':9s} | {'Variante':36s} | {'Bit/P':>5s} | {'Fakt.':>5s} | {'1T-GB':>6s} | {'CB(KB)':>6s} | {'Cos(y)':>7s} | {'RelErr':>7s}")
    print("-" * 102)
    for g, lbl, bpp, fac, s1t, cb, cw, cy, ey in rows:
        print(f"{g:9s} | {lbl:36s} | {bpp:5.2f} | {fac:4.1f}x | {s1t:5.0f}G | {cb:6.1f} | {cy:7.4f} | {ey*100:6.2f}%")


if __name__ == "__main__":
    main()
