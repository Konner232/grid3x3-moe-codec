# Grid3x3-MoE-Codec – Zero-Decompress 3×3-Grid & Log-Polar Wave Compression for Local MoE LLMs

> 🇬🇧 **English** | 🇩🇪 **[Deutsche Version (README_DE.md)](README_DE.md)**

**Author:** Konrad Schaller  
**Hardware:** Single Consumer PC — NVIDIA GeForce RTX 4070 (12 GB VRAM), AMD Ryzen 7 5800X, 32 GB DDR4 (2133 MHz), SanDisk Ultra 3D NVMe  
**Framework:** PyTorch 2.7 (`bf16`) + Custom **Fused Batched Triton GPU Kernels**

![Grid3x3-MoE-Codec Results](docs/figures/fig1_grid3x3_results.png)

---

## Headline Result: ALL 48 Layers of a Real 30.5B, 128-Expert MoE Running 100% in 11.15 GB VRAM at 20.4 tok/s!

Using our **3×3-Grid Codebook (2-stage A+B + 6-bit packed 3-bit dihedral direction + sparse outliers)** with custom **Fused Batched 8-Expert Triton Zero-Decompress Kernels + Zero-Alloc Int8 Triton + 48-Layer CUDA-Graph**, we packed **`Qwen/Qwen3-30B-A3B`** (48 layers, 128 experts/layer = **6,144 experts**, originally **61.0 GB FP16**) and ran **ALL 48 layers 100% inside a single 12 GB RTX 4070 VRAM**:

- **100% All-in-VRAM (`run_qwen3_30b_vram_turbo.py`):** **ALL 48/48 layers fit in `11.15 GB` VRAM** (including 48-layer CUDA-Graph + KV-Cache, **zero RAM offload, zero PCIe transfer, zero NVMe streaming!**)
- **Live end-to-end speed:** **20.0 – 20.4 tok/s Decode** (full 48-layer decode with RoPE, GQA, QK-Norm, Top-8 router, 6-bit directional 3×3 Triton + fused sparse-outlier Triton + CUDA-Graph — **without** MTP/speculative decoding!)
- **Pure batched 8-expert Triton kernel throughput:** **91.1 tok/s** (`13.4×` faster than unbatched `6.8 tok/s`, `9.28×` PCIe+GPU speedup vs. FP16, max diff `5.96e-7`)
- **Live verified outputs (zero fine-tuning!):**
  - *Math (`45 km in 35 min`):* `45 km / 35 min = 1.2857 km/min = 77.14 km/h` ✅
  - *German Physics:* Accurate 2-sentence Rayleigh scattering explanation ✅
  - *Python (`is_prime(n)`):* Clean $O(\sqrt{n})$ implementation with explanation ✅

---

## 1. Three Research Axes (Systematically Ablated)

1. **Axis 1 — Fixed 3×3-Grid Codebook:** Non-overlapping 3×3 weight blocks encoded as 8-bit (`0.89 bit/p`, 18× smaller) or 12-bit (`1.36 bit/p`, 11.8× smaller) codebook indices, plus 2-stage residual addition (`A + B`).
2. **Axis 2 — 3×3-Grid + 3-Bit Dihedral Direction Index:** Every 256-entry L1-cache codebook (`4.5 KB`) is expanded across all **8 dihedral symmetries** (4 rotations × 2 flips = 3 bits), giving **2,048 effective 3×3 patterns** while keeping the codebook `8×` smaller.
3. **Axis 3 — Log-Polar Wave Encoding:** Weight pairs $(w_a, w_b)$ represented as complex waves $r \cdot e^{i\phi}$ with non-linear amplitude levels (including `0`) + uniform phase angles + per-group `r_max` scaling (`0 KB` codebook, packs 4B weights in `1.5s`).

---

## 2. Full 36-Layer `Qwen3-4B` Zero-Training Evaluation (3.63B Linear Weights)

All methods were evaluated on the exact same unseen German Wikipedia validation set (no fine-tuning, pure weight packing):

| Method (All 36 Layers `Qwen3-4B`) | Eff. Bit/Param (1T MoE) | Projected 1T Size | Codebook | Perplexity ↓ | Verdict |
|---|---:|---:|---:|---:|---|
| *Original BF16 (Baseline)* | 16.00 | 2,000 GB | — | **8.28** | Reference |
| *Standard 4-Bit RTN-128* | 4.12 | 515 GB | 0 KB | **9.18** | Standard |
| **Axis 3: Wave Log-Polar 3.56 Bit** *(3bA + 4bP)* 🥇 | **3.56** | **445 GB** | **0 KB** | **9.31** | Near-4-bit quality at **−14% size**, 1.5s pack |
| **Axis 2: AWQ 3×3 A+B (+Dir) + 1.0% Outliers** 🥇 | **2.81** | **351 GB** | **9 KB** | **10.62** | **−32% smaller than 4-bit**, fast Triton kernel |
| **Axis 2: AWQ 3×3 A+B (+Dir) + 0.5% Outliers** | **2.66** | **332 GB** | **9 KB** | **11.23** | Solves `35 min / 45 km = 77.4 km/h` |
| Wave Log-Polar 3.06 Bit + 0.5% Outliers | 3.22 | 402 GB | 0 KB | 11.56 | Strong low-bit wave option |
| 3×3 A+B (+Dir) + 1.0% Outliers *(no AWQ)* | 2.81 | 351 GB | 9 KB | 13.69 | Proves AWQ saves `−3.07` PPL at 0 extra bits |
| *3×3 A+B (+Dir) without Outlier Protection* | 2.51 | 314 GB | 9 KB | 439.68 | *Honest failure:* outliers must be protected |
| *Standard 2-Bit RTN-128* | 2.12 | 266 GB | 0 KB | 1,550,691 | Complete collapse |

---

## 3. Single-Matrix Ablation (`Qwen3-4B` `layers.10.mlp.gate_proj`, 24.9M Params)

| Group | Variant | Bit/P | Compression | Codebook | `Cos(y)` ↑ | Rel. Error ↓ |
|---|---|---:|---:|---:|---:|---:|
| Ref | Standard 2-Bit Scalar (RTN-128) | 2.12 | 7.5× | 0 KB | 0.7358 | 78.0% |
| Ref | Standard 4-Bit Scalar (RTN-128) | 4.12 | 3.9× | 0 KB | 0.9930 | 11.9% |
| 1-Base | 3×3 Fixed 8-Bit (256) | **0.89** | **18.0×** | 4.5 KB | 0.7836 | 62.2% |
| 1-Base | 3×3 8-Bit **+ 3-Bit Direction** | 1.22 | 13.1× | 4.5 KB | 0.8523 | 52.5% |
| 3-Add2 | 3×3 2-Stage A+B (fixed) | 1.78 | 9.0× | 9.0 KB | 0.9226 | 38.6% |
| 3-Add2 | **3×3 2-Stage A+B (+Direction)** | **2.45** | **6.5×** | **9.0 KB** | **0.9611** | **27.9%** |
| 4-Wave | **Wave Log-Polar (1b Amp + 3b Phase)** | **2.00** | **8.0×** | **0.1 KB** | **0.9307** | **36.7%** |
| 4-Wave | **Wave Log-Polar (2b Amp + 3b Phase)** | **2.50** | **6.4×** | **0.1 KB** | **0.9600** | **28.1%** |
| 6-Combo | **Amp4 + 4k-A + B (+Direction)** | **3.00** | **5.3×** | **13.5 KB** | **0.9781** | **20.9%** |

---

## 4. Quickstart (Reproduce on Your Own GPU)

```bash
# 1) Single-matrix ablation (3x3 fixed, directional, 2-stage, Wave Log-Polar)
python ablation_grid3x3.py

# 2) Full 36-layer Qwen3-4B AWQ 3x3-Grid evaluation
python test_opt2_awq_grid3x3.py

# 3) Batched 8-Expert Triton kernel speed benchmark (91.1 tok/s on RTX 4070)
python bench_batched_moe_triton.py

# 4) Pack & run Qwen3-30B-A3B (30.5B MoE) live on a 12 GB GPU + 32 GB RAM
python pack_qwen3_30b.py
python run_qwen3_30b_live.py
```

---

## License
Non-Commercial Research & Evaluation License — Copyright (c) 2026 Konrad Schaller. See [LICENSE](LICENSE).
