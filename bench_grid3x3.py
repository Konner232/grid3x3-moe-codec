# -*- coding: utf-8 -*-
"""
3x3-Gitter-Codebook-Prototyp (Konrad Schaller, 2026)
====================================================
Testet auf ECHTEN Gewichtsmatrizen von Qwen3-4B (aus dem lokalen HF-Cache):
  - Achse 1a: 3x3-Gitter OHNE Richtungs-Index, 8-Bit  (256 Muster  -> 0,89 Bit/Param, 18x kleiner)
  - Achse 1b: 3x3-Gitter OHNE Richtungs-Index, 12-Bit (4096 Muster -> 1,33 Bit/Param, 12x kleiner)
  - Achse 2 : 3x3-Gitter MIT 3-Bit-Richtungs-Index    (256 Basis × 8 Symmetrien = 2048 Muster -> 1,22 Bit/Param)
  - Referenz: Standard 4-Bit-Quantisierung (RTN)      (4,00 Bit/Param, 4x kleiner)
  + Fused Triton Zero-Decompress GPU-Kernel: rechnet y = W_3x3 @ x direkt aus den gepackten
    Indizes + winzigem SRAM-Codebook auf der RTX 4070 OHNE jemals FP16-Gewichte zu erzeugen!
"""
import glob
import math
import os
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import safe_open

# 8 Dihedral-Symmetrien / Leserichtungen eines 3x3-Gitters (0..8)
# (Zeilenweise, 90°/180°/270° gedreht + jeweils gespiegelt -> exakte 8 Lesepfade!)
_BASE = torch.arange(9).view(3, 3)
DIRECTIONS_3X3 = torch.stack([
    _BASE.reshape(9),
    torch.rot90(_BASE, 1).reshape(9),
    torch.rot90(_BASE, 2).reshape(9),
    torch.rot90(_BASE, 3).reshape(9),
    torch.flip(_BASE, [1]).reshape(9),
    torch.rot90(torch.flip(_BASE, [1]), 1).reshape(9),
    torch.rot90(torch.flip(_BASE, [1]), 2).reshape(9),
    torch.rot90(torch.flip(_BASE, [1]), 3).reshape(9),
])  # (8, 9)


def find_qwen3_weight():
    """Lädt eine echte große MLP-Gewichtsmatrix (z.B. gate_proj) direkt aus dem lokalen Qwen3-4B Cache."""
    cache_root = os.path.expanduser(r"~\.cache\huggingface\hub\models--Qwen--Qwen3-4B\snapshots")
    files = sorted(glob.glob(os.path.join(cache_root, "*", "model-*.safetensors")))
    assert files, f"Keine Qwen3-4B safetensors unter {cache_root} gefunden!"
    for fp in files:
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                if "layers.10.mlp.gate_proj.weight" in k or "layers.5.mlp.gate_proj.weight" in k:
                    return k, f.get_tensor(k).float()
    # Fallback: erste große 2D-Matrix
    with safe_open(files[0], framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if t.ndim == 2 and t.numel() >= 4_000_000:
                return k, t.float()
    raise RuntimeError("Keine passende Gewichtsmatrix gefunden")


def extract_3x3_blocks(W: torch.Tensor):
    """Zerlegt Matrix (M, N) in nicht-überlappende 3x3-Gitter-Blöcke (mit Null-Padding falls nötig)."""
    M, N = W.shape
    M_pad = ((M + 2) // 3) * 3
    N_pad = ((N + 2) // 3) * 3
    Wp = F.pad(W, (0, N_pad - N, 0, M_pad - M))
    bm, bn = M_pad // 3, N_pad // 3
    # (bm, 3, bn, 3) -> (bm, bn, 9)
    blocks = Wp.view(bm, 3, bn, 3).permute(0, 2, 1, 3).reshape(-1, 9)
    return blocks, (M, N, bm, bn)


def reconstruct_from_blocks(blocks: torch.Tensor, meta):
    M, N, bm, bn = meta
    Wp = blocks.view(bm, bn, 3, 3).permute(0, 2, 1, 3).reshape(bm * 3, bn * 3)
    return Wp[:M, :N]


@torch.no_grad()
def train_kmeans_gpu(blocks: torch.Tensor, K: int, n_iters: int = 25, sample_n: int = 200_000):
    """Schnelles GPU-K-Means für 3x3-Blöcke (normalisierte Muster + Block-Skala oder direkt)."""
    dev = blocks.device
    N = blocks.shape[0]
    if N > sample_n:
        perm = torch.randperm(N, device=dev)[:sample_n]
        samp = blocks[perm]
    else:
        samp = blocks

    # Init: zufällige echte Blöcke als Start-Muster
    init_idx = torch.randperm(samp.shape[0], device=dev)[:K]
    cb = samp[init_idx].clone()  # (K, 9)

    chunk = 32768
    for _ in range(n_iters):
        cb_norm2 = (cb * cb).sum(dim=1)  # (K,)
        sums = torch.zeros_like(cb)
        cnts = torch.zeros(K, device=dev, dtype=torch.float32)
        for s in range(0, samp.shape[0], chunk):
            x = samp[s:s + chunk]
            # dist^2 = ||x||^2 + ||c||^2 - 2 x@c^T
            d = cb_norm2[None, :] - 2.0 * (x @ cb.T)
            idx = d.argmin(dim=1)
            sums.index_add_(0, idx, x)
            cnts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        alive = cnts > 0
        cb[alive] = sums[alive] / cnts[alive].unsqueeze(1)
    return cb


@torch.no_grad()
def encode_fixed(blocks: torch.Tensor, cb: torch.Tensor):
    """Achse 1: Ordnet jedem 3x3-Block den besten Codebook-Index bei fester Leserichtung zu."""
    cb_norm2 = (cb * cb).sum(dim=1)
    idx_out = torch.empty(blocks.shape[0], device=blocks.device, dtype=torch.int32)
    chunk = 65536
    for s in range(0, blocks.shape[0], chunk):
        x = blocks[s:s + chunk]
        d = cb_norm2[None, :] - 2.0 * (x @ cb.T)
        idx_out[s:s + chunk] = d.argmin(dim=1).to(torch.int32)
    return idx_out


@torch.no_grad()
def encode_directional(blocks: torch.Tensor, cb_base: torch.Tensor):
    """
    Achse 2: 3x3-Gitter MIT 3-Bit-Richtungs-Index!
    Jedes der K Basis-Muster (z.B. 256) wird in 8 Leserichtungen (Dihedral-Symmetrien) gedreht/gespiegelt
    -> K * 8 effektive Muster, aber Codebook im SRAM bleibt winzig (nur K Einträge)!
    """
    dirs = DIRECTIONS_3X3.to(blocks.device)  # (8, 9)
    # Alle 8 Varianten der K Basis-Muster: (8, K, 9) -> (8*K, 9)
    K = cb_base.shape[0]
    cb_exp = cb_base[:, dirs].permute(1, 0, 2).reshape(8 * K, 9).contiguous()
    flat_idx = encode_fixed(blocks, cb_exp)  # 0 .. 8*K-1
    dir_idx = flat_idx // K      # 3-Bit Richtungs-Index (0..7)
    pat_idx = flat_idx % K       # 8-Bit Muster-Index (0..K-1)
    rec = cb_exp[flat_idx]
    return pat_idx, dir_idx, rec


@torch.no_grad()
def quant_rtn_4bit(W: torch.Tensor, group_size: int = 128):
    """Referenz: Standard 4-Bit-Quantisierung (RTN, Gruppengröße 128)."""
    M, N = W.shape
    Wg = W.view(-1, group_size)
    scale = Wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    q = torch.clamp(torch.round(Wg / scale), -8, 7)
    return (q * scale).view(M, N)


# ==============================================================================
# Fused Triton Zero-Decompress MatVec Kernel: y = W_3x3_codebook @ x
# Liest NUR die 8-Bit/16-Bit-Muster-Indizes aus dem VRAM + winziges SRAM-Codebook!
# ==============================================================================
@triton.jit
def _grid3x3_matvec_kernel(
    IDX_ptr,    # (bm, bn) uint8 oder uint16 Muster-Indizes
    CB_ptr,     # (K, 9) float32/fp16 Codebook (passt komplett in L1/L2 Cache!)
    X_ptr,      # (N_pad,) Eingangsvektor
    Y_ptr,      # (M_pad,) Ausgangsvektor
    bm, bn,
    BLOCK_BN: tl.constexpr,
):
    row_blk = tl.program_id(0)  # 0 .. bm-1 (berechnet 3 Ausgabezeilen gleichzeitig!)
    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0

    offs_bn = tl.arange(0, BLOCK_BN)
    for b_start in range(0, bn, BLOCK_BN):
        cols = b_start + offs_bn
        mask = cols < bn

        # 1) Lade NUR den komprimierten 3x3-Muster-Index (1 Byte bei 8-Bit!)
        p_idx = tl.load(IDX_ptr + row_blk * bn + cols, mask=mask, other=0).to(tl.int32)

        # 2) Lade die 3 Eingangs-Elemente pro 3x3-Spaltenblock
        x_base = cols * 3
        x0 = tl.load(X_ptr + x_base + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + x_base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + x_base + 2, mask=mask, other=0.0).to(tl.float32)

        # 3) Schlage die 9 Gewichte im winzigen SRAM/L1-Codebook nach (Zero-Decompress!)
        cb_base = p_idx * 9
        w00 = tl.load(CB_ptr + cb_base + 0, mask=mask, other=0.0).to(tl.float32)
        w01 = tl.load(CB_ptr + cb_base + 1, mask=mask, other=0.0).to(tl.float32)
        w02 = tl.load(CB_ptr + cb_base + 2, mask=mask, other=0.0).to(tl.float32)
        w10 = tl.load(CB_ptr + cb_base + 3, mask=mask, other=0.0).to(tl.float32)
        w11 = tl.load(CB_ptr + cb_base + 4, mask=mask, other=0.0).to(tl.float32)
        w12 = tl.load(CB_ptr + cb_base + 5, mask=mask, other=0.0).to(tl.float32)
        w20 = tl.load(CB_ptr + cb_base + 6, mask=mask, other=0.0).to(tl.float32)
        w21 = tl.load(CB_ptr + cb_base + 7, mask=mask, other=0.0).to(tl.float32)
        w22 = tl.load(CB_ptr + cb_base + 8, mask=mask, other=0.0).to(tl.float32)

        acc0 += tl.sum(w00 * x0 + w01 * x1 + w02 * x2, axis=0)
        acc1 += tl.sum(w10 * x0 + w11 * x1 + w12 * x2, axis=0)
        acc2 += tl.sum(w20 * x0 + w21 * x1 + w22 * x2, axis=0)

    tl.store(Y_ptr + row_blk * 3 + 0, acc0)
    tl.store(Y_ptr + row_blk * 3 + 1, acc1)
    tl.store(Y_ptr + row_blk * 3 + 2, acc2)


def matvec_grid3x3_triton(idx_2d: torch.Tensor, cb: torch.Tensor, x_pad: torch.Tensor):
    bm, bn = idx_2d.shape
    y = torch.empty(bm * 3, device=idx_2d.device, dtype=torch.float32)
    _grid3x3_matvec_kernel[(bm,)](idx_2d, cb, x_pad, y, bm, bn, BLOCK_BN=128)
    return y


def eval_quality(W_ref: torch.Tensor, W_rec: torch.Tensor, x_test: torch.Tensor):
    """Misst exakten Rekonstruktionsfehler UND echten Matrix-Vektor-Ausgabefehler (y = W @ x)."""
    y_ref = W_ref @ x_test
    y_rec = W_rec @ x_test
    cos_w = F.cosine_similarity(W_ref.reshape(-1), W_rec.reshape(-1), dim=0).item()
    cos_y = F.cosine_similarity(y_ref, y_rec, dim=0).item()
    rel_err_y = (y_ref - y_rec).norm().item() / y_ref.norm().item()
    return cos_w, cos_y, rel_err_y


def main():
    torch.manual_seed(42)
    name, W_cpu = find_qwen3_weight()
    W = W_cpu.cuda()
    M, N = W.shape
    n_params = W.numel()
    fp16_mb = n_params * 2 / 1e6
    print(f"=== Echte Qwen3-4B Gewichtsmatrix: {name} | Form: {M} x {N} ({n_params/1e6:.2f} M Params, {fp16_mb:.2f} MB in FP16) ===\n")

    blocks, meta = extract_3x3_blocks(W)
    _, _, bm, bn = meta
    x_test = torch.randn(N, device="cuda")
    x_pad = F.pad(x_test, (0, bn * 3 - N))

    results = []

    # 1) Achse 1a: 3x3-Gitter fest, 8-Bit (256 Muster -> 0,89 Bit/Param)
    t0 = time.time()
    cb8 = train_kmeans_gpu(blocks, K=256, n_iters=25)
    idx8 = encode_fixed(blocks, cb8)
    W8 = reconstruct_from_blocks(cb8[idx8], meta)
    cw, cy, ey = eval_quality(W, W8, x_test)
    bpp8 = (8.0 / 9.0) + (cb8.numel() * 16.0 / n_params)
    results.append(("Achse 1a: 3x3 fest, 8-Bit (256)", bpp8, 16.0 / bpp8, cb8.numel() * 2 / 1024, cw, cy, ey, time.time() - t0))

    # 2) Achse 2: 3x3-Gitter MIT 3-Bit-Richtungs-Index (256 Basis x 8 Richtungen = 2048 Muster -> 1,22 Bit/Param)
    t0 = time.time()
    pat_idx, dir_idx, rec_dir = encode_directional(blocks, cb8)
    W_dir = reconstruct_from_blocks(rec_dir, meta)
    cw, cy, ey = eval_quality(W, W_dir, x_test)
    bpp_dir = (11.0 / 9.0) + (cb8.numel() * 16.0 / n_params)
    results.append(("Achse 2 : 3x3 + 3-Bit Richtung (256x8)", bpp_dir, 16.0 / bpp_dir, cb8.numel() * 2 / 1024, cw, cy, ey, time.time() - t0))

    # 3) Achse 1b: 3x3-Gitter fest, 12-Bit (4096 Muster -> 1,33 Bit/Param)
    t0 = time.time()
    cb12 = train_kmeans_gpu(blocks, K=4096, n_iters=20)
    idx12 = encode_fixed(blocks, cb12)
    W12 = reconstruct_from_blocks(cb12[idx12], meta)
    cw, cy, ey = eval_quality(W, W12, x_test)
    bpp12 = (12.0 / 9.0) + (cb12.numel() * 16.0 / n_params)
    results.append(("Achse 1b: 3x3 fest, 12-Bit (4096)", bpp12, 16.0 / bpp12, cb12.numel() * 2 / 1024, cw, cy, ey, time.time() - t0))

    # 4) Referenz: Standard 4-Bit RTN
    t0 = time.time()
    W4 = quant_rtn_4bit(W, group_size=128)
    cw, cy, ey = eval_quality(W, W4, x_test)
    results.append(("Referenz: Standard 4-Bit (RTN-128)", 4.125, 16.0 / 4.125, 0.0, cw, cy, ey, time.time() - t0))

    print(f"{'Variante':40s} | {'Bit/P':>6s} | {'Faktor':>6s} | {'1T-Größe':>8s} | {'CB(KB)':>6s} | {'Cos(W)':>7s} | {'Cos(y)':>7s} | {'RelErr(y)':>9s}")
    print("-" * 108)
    for label, bpp, fac, cb_kb, cw, cy, ey, _ in results:
        size_1t_gb = (1e12 * bpp / 8.0) / 1e9
        print(f"{label:40s} | {bpp:6.2f} | {fac:5.1f}x | {size_1t_gb:6.0f} GB | {cb_kb:6.1f} | {cw:7.4f} | {cy:7.4f} | {ey*100:8.2f}%")

    # ==============================================================================
    # Echter Geschwindigkeits-Benchmark auf deiner RTX 4070: FP16 vs. Triton Zero-Decompress!
    # ==============================================================================
    print("\n=== GPU-Speed-Benchmark auf RTX 4070 (MatVec y = W @ x, 1 Token) ===")
    W_fp16 = W.half()
    x_fp16 = x_test.half()
    idx8_2d = idx8.view(bm, bn).to(torch.uint8).contiguous()
    idx12_2d = idx12.view(bm, bn).to(torch.uint16).contiguous()
    cb8_f = cb8.float().contiguous()
    cb12_f = cb12.float().contiguous()

    # Korrektheitscheck Triton vs PyTorch
    y_tr8 = matvec_grid3x3_triton(idx8_2d, cb8_f, x_pad)[:M]
    y_pt8 = W8 @ x_test
    print(f"Triton vs PyTorch max diff (8-Bit): {(y_tr8 - y_pt8).abs().max().item():.2e}")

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
    ms_tr8 = bench_ms(lambda: matvec_grid3x3_triton(idx8_2d, cb8_f, x_pad))
    ms_tr12 = bench_ms(lambda: matvec_grid3x3_triton(idx12_2d, cb12_f, x_pad))

    print(f"  FP16 Standard (torch.mv)       : {ms_fp16:.3f} ms  ({fp16_mb / (ms_fp16/1000) / 1000:.0f} GB/s effektiv)")
    print(f"  Triton 3x3 8-Bit (0,89 Bit/P)  : {ms_tr8:.3f} ms  ({ms_fp16/ms_tr8:.2f}x Speedup vs. FP16! | {fp16_mb / (ms_tr8/1000) / 1000:.0f} GB/s äquiv.)")
    print(f"  Triton 3x3 12-Bit (1,33 Bit/P) : {ms_tr12:.3f} ms  ({ms_fp16/ms_tr12:.2f}x Speedup vs. FP16! | {fp16_mb / (ms_tr12/1000) / 1000:.0f} GB/s äquiv.)")


if __name__ == "__main__":
    main()
