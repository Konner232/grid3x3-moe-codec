# Grid3x3-MoE-Codec – Zero-Decompress 3×3-Gitter- & Log-Polar-Wellen-Kompression für lokale MoE-LLMs

> 🇬🇧 **[English Version (README.md)](README.md)** | 🇩🇪 **Deutsch**

**Autor:** Konrad Schaller  
**Hardware:** Einzelner Consumer-PC — NVIDIA GeForce RTX 4070 (12 GB VRAM), AMD Ryzen 7 5800X, 32 GB DDR4 (2133 MHz), SanDisk Ultra 3D NVMe  
**Framework:** PyTorch 2.7 (`bf16`) + eigene **Fused Batched Triton-GPU-Kernel**

![Grid3x3-MoE-Codec Ergebnisse](docs/figures/fig1_grid3x3_results.png)

---

## Hauptergebnis: ALLE 48 Layer eines echten 30,5B-MoE (128 Experten) laufen zu 100 % in 11,15 GB VRAM mit 20,4 tok/s!

Mit unserem **3×3-Gitter-Codebook (2-Stufen A+B + 6-Bit-gepackter 3-Bit-Richtungs-Index + Sparse-Outliers)**, **Fused Batched 8-Experten Triton Zero-Decompress-Kerneln**, **Zero-Alloc Int8 Triton** und **48-Layer CUDA-Graph** haben wir **`Qwen/Qwen3-30B-A3B`** (48 Layer, 128 Experten/Layer = **6.144 Experten**, original **61,0 GB FP16**) komplett in eine einzige 12-GB-RTX 4070 gepackt:

- **100 % All-in-VRAM (`run_qwen3_30b_vram_turbo.py`):** **ALLE 48/48 Layer passen in `11,15 GB` VRAM** (inkl. 48-Layer-CUDA-Graph & KV-Cache — **0 RAM-Auslagerung, 0 PCIe-Transfer, 0 NVMe-Streaming!**)
- **Echte Live-Geschwindigkeit:** **20,0 – 20,4 tok/s Decode** (kompletter 48-Layer-Decode inkl. RoPE, GQA, QK-Norm, Top-8-Router, 6-Bit-3×3-Triton + Sparse-Outlier-Triton + CUDA-Graph — ganz **ohne** MTP/Speculative Decoding!)
- **Reiner Batched 8-Experten Triton-Kernel:** **91,1 tok/s** (`13,4×` schneller als unbatched `6,8 tok/s`, `9,28×` PCIe+GPU-Speedup vs. FP16, max. Abweichung `5,96e-7`)
- **Echte Live-Antworten (0 Finetuning!):**
  - *Mathe (`45 km in 35 Min`):* `45 km / 35 min = 1,2857 km/min = 77,14 km/h` ✅
  - *Physik (Deutsch):* Präzise 2-Satz-Erklärung der Rayleigh-Streuung ✅
  - *Python (`is_prime(n)`):* Fehlerfreie $O(\sqrt{n})$-Funktion inkl. Erklärung ✅

---

## 1. Unsere 3 systematisch getesteten Forschungsachsen

1. **Achse 1 — Festes 3×3-Gitter-Codebook:** Nicht-überlappende 3×3-Gewichtsblöcke als 8-Bit- (`0,89 Bit/P`, 18× kleiner) oder 12-Bit-Index (`1,36 Bit/P`, 11,8× kleiner), plus 2-Stufen-Rest-Addition (`A + B`).
2. **Achse 2 — 3×3-Gitter + 3-Bit-Richtungs-Index:** Ein winziges 256-Einträge-Codebook (`4,5 KB` im L1-Cache) wird über alle **8 Dihedral-Symmetrien** (4 Drehungen × 2 Spiegelungen = 3 Bit) auf **2.048 effektive 3×3-Muster** erweitert — bei `8×` kleinerem Codebook!
3. **Achse 3 — Log-Polar-Wellen-Codierung:** Gewichtspaare $(w_a, w_b)$ als komplexe Welle $r \cdot e^{i\phi}$ mit nichtlinearen Amplitudenstufen (inkl. `0`) + gleichmäßigen Phasenwinkeln + Gruppen-`r_max` (`0 KB` Codebook, packt 4B Gewichte in `1,5s`).

---

## 2. Komplett-Test über alle 36 Layer von `Qwen3-4B` (3,63 Mrd. Gewichte, ohne Training)

| Methode (alle 36 Layer `Qwen3-4B`) | Bit/P (1T-MoE) | 1T-Größe | Codebook | PPL ↓ | Fazit |
|---|---:|---:|---:|---:|---|
| *Original BF16 (Referenz)* | 16,00 | 2.000 GB | — | **8,28** | Basis |
| *Standard 4-Bit RTN-128* | 4,12 | 515 GB | 0 KB | **9,18** | Standard |
| **Achse 3: Welle Log-Polar 3,56 Bit** *(3bA + 4bP)* 🥇 | **3,56** | **445 GB** | **0 KB** | **9,31** | Fast 4-Bit-Qualität bei **−14 % Größe**, 1,5s Packzeit |
| **Achse 2: AWQ 3×3 A+B (+Richt.) + 1,0 % Ausreißer** 🥇 | **2,81** | **351 GB** | **9 KB** | **10,62** | **−32 % kleiner als 4-Bit**, schneller Triton-Kernel |
| **Achse 2: AWQ 3×3 A+B (+Richt.) + 0,5 % Ausreißer** | **2,66** | **332 GB** | **9 KB** | **11,23** | Rechnet `35 Min / 45 km = 77,4 km/h` ✅ |
| Welle Log-Polar 3,06 Bit + 0,5 % Ausreißer | 3,22 | 402 GB | 0 KB | 11,56 | Starke Low-Bit-Wellen-Option |
| 3×3 A+B (+Richt.) + 1,0 % Ausreißer *(ohne AWQ)* | 2,81 | 351 GB | 9 KB | 13,69 | Zeigt: AWQ spart `−3,07` PPL bei 0 Extra-Bits |
| *3×3 A+B (+Richt.) ohne Ausreißer-Schutz* | 2,51 | 314 GB | 9 KB | 439,68 | *Ehrlicher Befund:* Ausreißer müssen geschützt werden |
| *Standard 2-Bit RTN-128* | 2,12 | 266 GB | 0 KB | 1.550.691 | Kompletter Kollaps |

---

## 3. Reproduzieren auf eigener GPU

```bash
# 1) Einzelmatrix-Ablation (3x3 fest, Richtung, 2-Stufen, Welle Log-Polar)
python ablation_grid3x3.py

# 2) Komplettes 36-Layer Qwen3-4B AWQ 3x3-Gitter
python test_opt2_awq_grid3x3.py

# 3) Batched 8-Experten Triton-Kernel Speed-Benchmark (91,1 tok/s auf RTX 4070)
python bench_batched_moe_triton.py

# 4) Qwen3-30B-A3B (30,5B MoE) packen & live auf 12-GB-GPU + 32-GB-RAM starten
python pack_qwen3_30b.py
python run_qwen3_30b_live.py
```

---

## Lizenz
Non-Commercial Research & Evaluation License — Copyright (c) 2026 Konrad Schaller. Siehe [LICENSE](LICENSE).
