# -*- coding: utf-8 -*-
"""
OPTION 1 (Separat): Welle Log-Polar + Fused Triton Zero-Decompress Kernel + Ausreißer-Schutz
============================================================================================
Teil 1A: Testet auf dem KOMPLETTEN Qwen3-4B (alle 36 Layer, 3,63 Mrd. Gewichte):
  - Welle Log-Polar 3,56 Bit (Referenz-Sieger: PPL 9,31)
  - Welle Log-Polar 3,06 Bit + 1 % Ausreißer-Schutz (~3,22 Bit/P)
  - Welle Log-Polar 2,56 Bit + 1 % Ausreißer-Schutz (~2,72 Bit/P)
Teil 1B: Echter Fused Triton Zero-Decompress MatVec-Kernel für Welle Log-Polar (7-Bit/Paar = 3,56 Bit/P):
  - Packt je 8 Gewichtspaare (16 Gewichte) exakt in 7 Bytes (56 Bit) -> 3,56 Bit/Param im VRAM!
  - Entpackt direkt in GPU-Registern über winzige 128-Einträge-LUT (512 Bytes im SRAM!)
  - Misst Abweichung zu PyTorch, RTX 4070 MatVec-Speedup vs. FP16 UND PCIe+GPU-Speedup!
"""
import logging
import math
import os
import time

import torch
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM, AutoTokenizer

from test_full_qwen3_wave import MODEL_ID, TEST_PROMPTS, eval_model, load_eval_tokens
from test_full_qwen3_wave_fix import quant_log_polar_fixed


@torch.no_grad()
def quant_log_polar_with_outliers(W: torch.Tensor, amp_bits: int, phase_bits: int, outlier_frac: float = 0.01):
    """
    Schützt die `outlier_frac` (z.B. 1 %) betragsgrößten Einzelgewichte in FP16,
    setzt sie vor dem Wellen-Packen auf 0 (damit r_max nicht aufgebläht wird!) und addiert sie exakt zurück.
    Speicher-Overhead bei 1 %: 0,01 * (16 Bit Wert + 16 Bit Delta-Index) = +0,32 Bit/Param (oder +0,16 Bit bei 0,5 %).
    """
    Wf = W.float()
    if outlier_frac > 0.0:
        flat = Wf.reshape(-1)
        k = max(1, int(flat.numel() * outlier_frac))
        # Schneller Schwellwert per Stichprobe (exakt genug & 20x schneller als full topk auf 25M Elementen)
        samp = flat[::max(1, flat.numel() // 200_000)].abs()
        thresh = torch.quantile(samp, 1.0 - outlier_frac)
        mask = Wf.abs() >= thresh
        W_out = torch.where(mask, Wf, torch.zeros_like(Wf))
        W_base = torch.where(mask, torch.zeros_like(Wf), Wf)
    else:
        W_out = None
        W_base = Wf

    W_rec = quant_log_polar_fixed(W_base, amp_bits, phase_bits, group_pairs=128, use_hadamard=False).float()
    if W_out is not None:
        W_rec = W_rec + W_out
    return W_rec.to(W.dtype)


# ==============================================================================
# Teil 1B: Fused Triton Zero-Decompress Kernel für Welle Log-Polar (3,56 Bit/Param!)
# Bit-Packing: 8 Paare à 7 Bit (3b Amp + 4b Phase) = 56 Bit = 7 Bytes!
# Für maximale GPU-Ausrichtung packen wir 4 Paare (28 Bit) in 1 int32 (3,50 Bit real / 4,0 Bit aligned)
# UND zum Vergleich exakt 8 Paare (56 Bit) in 7 uint8-Bytes (exakt 3,56 Bit/Param!).
# ==============================================================================
@torch.no_grad()
def pack_log_polar_7bit(W: torch.Tensor, group_pairs: int = 128):
    """Packt Matrix (M, N) in echtes 7-Bit/Paar (3,56 Bit/Param) + FP16-Gruppenskalen + 128-Einträge-LUT."""
    M, N = W.shape
    assert N % 256 == 0, "N muss durch 256 (128 Paare) teilbar sein"
    pairs = W.float().view(M, N // 256, 128, 2)
    re, im = pairs[..., 0], pairs[..., 1]
    r = torch.sqrt(re * re + im * im + 1e-12)
    phi = torch.atan2(im, re)

    r_max = r.amax(dim=2, keepdim=True).clamp(min=1e-8)  # (M, N//256, 1)
    r_norm = r / r_max

    centers = (torch.linspace(0.0, 1.0, 8, device=W.device) ** 1.6)  # 8 Amplituden (3 Bit)
    amp_idx = (r_norm.unsqueeze(-1) - centers).abs().argmin(dim=-1).to(torch.int32)  # 0..7

    step = 2.0 * math.pi / 16.0
    ph_idx = (torch.round(phi / step).to(torch.int32) % 16)  # 0..15 (4 Bit)

    code7 = (amp_idx << 4) | ph_idx  # (M, N//256, 128) Werte 0..127 (7 Bit!)

    # Exakte 128-Einträge-LUT (re, im) für alle (amp_idx, ph_idx) -> nur 1 KB im SRAM!
    a_grid = centers.unsqueeze(1).expand(8, 16).reshape(128)
    p_grid = (torch.arange(16, device=W.device, dtype=torch.float32) * step).unsqueeze(0).expand(8, 16).reshape(128)
    lut_re = (a_grid * torch.cos(p_grid)).contiguous()
    lut_im = (a_grid * torch.sin(p_grid)).contiguous()

    # Packe je 4 Paare (4 x 7 = 28 Bit) in 1 int32 (oder 8 Paare in 7 Bytes = 3,56 Bit):
    # Hier packen wir 8 Paare (56 Bit) exakt in 7 uint8-Bytes -> 100% echtes 3,56-Bit-Speicherformat!
    c8 = code7.view(M, N // 16, 8).to(torch.int64)
    # 56-Bit-Integer aus 8 x 7-Bit-Codes
    bits56 = (
        c8[..., 0]
        | (c8[..., 1] << 7)
        | (c8[..., 2] << 14)
        | (c8[..., 3] << 21)
        | (c8[..., 4] << 28)
        | (c8[..., 5] << 35)
        | (c8[..., 6] << 42)
        | (c8[..., 7] << 49)
    )
    packed7 = torch.stack([(bits56 >> (8 * b)) & 0xFF for b in range(7)], dim=-1).to(torch.uint8).contiguous()
    scales = r_max.squeeze(-1).to(torch.float16).contiguous()  # (M, N//256)
    return packed7, scales, lut_re, lut_im


@triton.jit
def _wave_lp7_matvec_kernel(
    PACK_ptr,   # (M, N//16, 7) uint8 — exakt 3,50 Bit/Param!
    SCALE_ptr,  # (M, N//256) fp16   — +0,0625 Bit/Param!
    LUT_R_ptr,  # (128,) fp32        — 512 Bytes im L1/SRAM!
    LUT_I_ptr,  # (128,) fp32        — 512 Bytes im L1/SRAM!
    X_ptr,      # (N,) fp32
    Y_ptr,      # (M,) fp32
    M, N_G16,   # N_G16 = N // 16
    BLOCK_G: tl.constexpr,  # z.B. 16 (= 1 Gruppe à 256 Gewichte = 128 Paare!)
):
    row = tl.program_id(0)
    acc = 0.0
    offs = tl.arange(0, BLOCK_G)  # 0..15 (16 x 8 = 128 Paare = 1 Skala!)

    for g_start in range(0, N_G16, BLOCK_G):
        g = g_start + offs
        mask = g < N_G16

        # 1) Lade 1 FP16-Gruppenskala für diese 128 Paare
        sc = tl.load(SCALE_ptr + row * (N_G16 // 16) + (g_start // 16)).to(tl.float32)

        # 2) Lade 7 gepackte Bytes (56 Bit = 8 Paare = 16 Gewichte!)
        p_base = (row * N_G16 + g) * 7
        b0 = tl.load(PACK_ptr + p_base + 0, mask=mask, other=0).to(tl.int64)
        b1 = tl.load(PACK_ptr + p_base + 1, mask=mask, other=0).to(tl.int64)
        b2 = tl.load(PACK_ptr + p_base + 2, mask=mask, other=0).to(tl.int64)
        b3 = tl.load(PACK_ptr + p_base + 3, mask=mask, other=0).to(tl.int64)
        b4 = tl.load(PACK_ptr + p_base + 4, mask=mask, other=0).to(tl.int64)
        b5 = tl.load(PACK_ptr + p_base + 5, mask=mask, other=0).to(tl.int64)
        b6 = tl.load(PACK_ptr + p_base + 6, mask=mask, other=0).to(tl.int64)
        bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32) | (b5 << 40) | (b6 << 48)

        # 3) Entpacke alle 8 Paare (16 Gewichte) direkt in Registern & multipliziere mit X
        x_base = g * 16
        g_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
        for p in tl.static_range(8):
            code = ((bits >> (p * 7)) & 0x7F).to(tl.int32)
            wr = tl.load(LUT_R_ptr + code)
            wi = tl.load(LUT_I_ptr + code)
            xr = tl.load(X_ptr + x_base + 2 * p, mask=mask, other=0.0)
            xi = tl.load(X_ptr + x_base + 2 * p + 1, mask=mask, other=0.0)
            g_acc += wr * xr + wi * xi

        acc += tl.sum(g_acc, axis=0) * sc

    tl.store(Y_ptr + row, acc)


def matvec_wave_lp7_triton(packed7, scales, lut_re, lut_im, x):
    M, N_G16, _ = packed7.shape
    y = torch.empty(M, device=x.device, dtype=torch.float32)
    _wave_lp7_matvec_kernel[(M,)](packed7, scales, lut_re, lut_im, x, y, M, N_G16, BLOCK_G=16)
    return y


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    logging.getLogger("kernels").setLevel(logging.ERROR)

    print("=== OPTION 1 (Separat): Welle Log-Polar — Ausreißer-Schutz + Fused Triton Kernel ===\n")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_chunks = load_eval_tokens(tok, n_chunks=10, seq_len=512)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    model.eval()

    target_linears = []
    orig_cpu = {}
    for li, layer in enumerate(model.model.layers):
        for sn, m in [
            ("q", layer.self_attn.q_proj), ("k", layer.self_attn.k_proj),
            ("v", layer.self_attn.v_proj), ("o", layer.self_attn.o_proj),
            ("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj),
        ]:
            k = f"L{li}.{sn}"
            target_linears.append((k, m))
            orig_cpu[k] = m.weight.detach().cpu().clone()

    # Teil 1A: Qualität über alle 36 Layer
    configs = [
        ("Welle 3,06b + 0,5% Ausreißer (3,22b)", 3.22, lambda w: quant_log_polar_with_outliers(w, 3, 3, 0.005)),
        ("Welle 3,06b + 1,0% Ausreißer (3,38b)", 3.38, lambda w: quant_log_polar_with_outliers(w, 3, 3, 0.010)),
        ("Welle 2,56b + 1,0% Ausreißer (2,88b)", 2.88, lambda w: quant_log_polar_with_outliers(w, 2, 3, 0.010)),
    ]

    summary = [
        ("Original BF16 (Referenz)", 16.00, 8.28),
        ("Standard 4-Bit RTN-128 (Referenz)", 4.12, 9.18),
        ("Welle 3,56b (ohne Ausreißer-Liste)", 3.56, 9.31),
        ("Welle 3,06b (ohne Ausreißer-Liste)", 3.06, 14.63),
    ]

    for label, bpp, fn in configs:
        t0 = time.time()
        for k, m in target_linears:
            w = orig_cpu[k].to("cuda")
            m.weight.data.copy_(fn(w))
            del w
        torch.cuda.synchronize()
        ppl, ans = eval_model(model, tok, eval_chunks)
        summary.append((label, bpp, ppl))
        print(f"--- {label} (1T={bpp*125:.0f} GB | {time.time()-t0:.1f}s) -> PPL = {ppl:.2f} ---")
        for q, a in zip(TEST_PROMPTS, ans):
            print(f"  Q: {q[:52]}... -> {a}")

    print("\n" + "=" * 86)
    print(f"{'Option 1 — Welle Log-Polar (alle 36 Layer Qwen3-4B)':48s} | {'Bit/P':>5s} | {'1T-GB':>6s} | {'PPL ↓':>7s}")
    print("-" * 86)
    for lbl, bpp, ppl in summary:
        print(f"{lbl:48s} | {bpp:5.2f} | {bpp*125:5.0f}G | {ppl:7.2f}")

    # Teil 1B: Echter Fused Triton Zero-Decompress Benchmark auf RTX 4070 (L10.gate: 9728 x 2560)
    print("\n=== Teil 1B: Echter Fused Triton Zero-Decompress Kernel (Welle Log-Polar 3,56 Bit) ===")
    W_test = orig_cpu["L10.gate"].cuda()
    M, N = W_test.shape
    packed7, scales, lut_re, lut_im = pack_log_polar_7bit(W_test, group_pairs=128)
    real_mb = (packed7.numel() + scales.numel() * 2 + 1024) / 1e6
    fp16_mb = W_test.numel() * 2 / 1e6
    print(f"Matrix {M}x{N}: FP16 = {fp16_mb:.2f} MB  ->  Welle 3,56-Bit gepackt = {real_mb:.2f} MB ({fp16_mb/real_mb:.2f}x kleiner!)")

    x = torch.randn(N, device="cuda", dtype=torch.float32)
    W_ref = quant_log_polar_fixed(W_test, 3, 4, 128, use_hadamard=False).float()
    y_ref = W_ref @ x
    y_tri = matvec_wave_lp7_triton(packed7, scales, lut_re, lut_im, x)
    print(f"Triton vs PyTorch max diff: {(y_tri - y_ref).abs().max().item():.2e}")

    W_fp16 = W_test.half()
    x_fp16 = x.half()

    def bench_ms(fn, n=200):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / n * 1000.0

    ms_fp16 = bench_ms(lambda: W_fp16 @ x_fp16)
    ms_w7 = bench_ms(lambda: matvec_wave_lp7_triton(packed7, scales, lut_re, lut_im, x))
    print(f"  FP16 Standard (torch.mv)             : {ms_fp16:.3f} ms ({fp16_mb/(ms_fp16/1000)/1000:.0f} GB/s)")
    print(f"  Triton Welle 3,56-Bit Zero-Decompress: {ms_w7:.3f} ms ({ms_fp16/ms_w7:.2f}x Speedup vs. FP16! | {fp16_mb/(ms_w7/1000)/1000:.0f} GB/s äquiv.)")

    # PCIe-Transfer + Triton Benchmark (RAM -> GPU)
    host_fp16 = W_fp16.cpu().pin_memory()
    host_p7 = packed7.cpu().pin_memory()
    host_sc = scales.cpu().pin_memory()
    g_fp16 = torch.empty_like(W_fp16)
    g_p7 = torch.empty_like(packed7)
    g_sc = torch.empty_like(scales)

    def bench_pipe(fn, n=40):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / n * 1000.0

    ms_p_fp16 = bench_pipe(lambda: (g_fp16.copy_(host_fp16), g_fp16 @ x_fp16))
    ms_p_w7 = bench_pipe(lambda: (g_p7.copy_(host_p7), g_sc.copy_(host_sc), matvec_wave_lp7_triton(g_p7, g_sc, lut_re, lut_im, x)))
    print(f"  RAM->PCIe->GPU FP16                  : {ms_p_fp16:.3f} ms")
    print(f"  RAM->PCIe->GPU Welle 3,56-Bit Triton : {ms_p_w7:.3f} ms ({ms_p_fp16/ms_p_w7:.2f}x SCHNELLER über PCIe+GPU!)")


if __name__ == "__main__":
    main()
