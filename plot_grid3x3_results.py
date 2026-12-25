# -*- coding: utf-8 -*-
"""
Erzeugt die publikationsreife Ergebnis-Grafik `docs/figures/fig1_grid3x3_results.png`
für das GitHub-Repo `grid3x3-moe-codec` und Reddit/LinkedIn-Posts.
"""
import os
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
})


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Panel A: Full 36-Layer Qwen3-4B Perplexity vs. Bit-Rate (Zero Training)
    methods = [
        ("AWQ 3×3-Grid + Dir\n+ 0.5% Out (9 KB CB)", 2.66, 11.23, "#0284c7", "D"),
        ("AWQ 3×3-Grid + Dir\n+ 1.0% Out (9 KB CB)", 2.81, 10.62, "#7c3aed", "D"),
        ("3×3-Grid + Dir + 1%\n(no AWQ)", 2.81, 13.69, "#94a3b8", "o"),
        ("Wave Log-Polar\n3.06b + 0.5% Out", 3.22, 11.56, "#0ea5e9", "^"),
        ("Wave Log-Polar\n3.56b (0 KB CB)", 3.56, 9.31, "#059669", "s"),
        ("Standard 4-Bit\nRTN-128", 4.12, 9.18, "#dc2626", "X"),
    ]
    for label, bpp, ppl, col, mk in methods:
        ax1.scatter(bpp, ppl, s=115, color=col, marker=mk, zorder=5, edgecolor="#0f172a", linewidth=0.7)

    # Pareto curve connecting best frontier
    ax1.plot([2.66, 2.81, 3.56, 4.12], [11.23, 10.62, 9.31, 9.18], "--", color="#64748b", lw=1.4, alpha=0.7, zorder=3)
    ax1.axhline(8.28, color="#1e293b", ls=":", lw=1.4, label="Original BF16 (16.0 bit -> PPL 8.28)")

    # Annotations
    ax1.annotate("AWQ 3×3 + Dir + 0.5%\n2.66b | PPL 11.23", xy=(2.66, 11.23), xytext=(2.40, 12.65),
                 arrowprops=dict(arrowstyle="->", color="#0284c7"), fontsize=8.6, fontweight="bold", color="#0369a1")
    ax1.annotate("AWQ 3×3 + Dir + 1%\n2.81b | PPL 10.62 (-32% size)", xy=(2.81, 10.62), xytext=(2.40, 9.35),
                 arrowprops=dict(arrowstyle="->", color="#7c3aed"), fontsize=8.6, fontweight="bold", color="#6d28d9")
    ax1.annotate("Wave 3.06b + 0.5%\n3.22b | PPL 11.56", xy=(3.22, 11.56), xytext=(3.18, 12.45),
                 arrowprops=dict(arrowstyle="->", color="#0ea5e9"), fontsize=8.3, color="#0284c7")
    ax1.annotate("No AWQ: 13.69\n(AWQ saves -3.07 PPL)", xy=(2.81, 13.69), xytext=(3.08, 13.75),
                 arrowprops=dict(arrowstyle="->", color="#64748b"), fontsize=8.3, color="#475569")
    ax1.annotate("Wave Log-Polar 3.56b\nPPL 9.31 (-14% vs 4-bit!)", xy=(3.56, 9.31), xytext=(3.32, 8.48),
                 arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=8.6, fontweight="bold", color="#047857")
    ax1.annotate("Std 4-Bit RTN\n4.12b | PPL 9.18", xy=(4.12, 9.18), xytext=(3.82, 10.75),
                 arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8.5, color="#b91c1c")

    ax1.text(2.40, 14.55, "Note: Std 2-Bit RTN (2.12b) collapses -> PPL 1,550,691",
             fontsize=8.3, style="italic", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fecaca"))

    ax1.set_title("A) Full 36-Layer Qwen3-4B: Perplexity vs. Bit-Rate (Zero Training)")
    ax1.set_xlabel("Effective Bits / Parameter (1T MoE Scale)")
    ax1.set_ylabel("Validation Perplexity (lower = better)")
    ax1.set_xlim(2.35, 4.32)
    ax1.set_ylim(7.9, 15.2)
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel B: Live Qwen3-30B-A3B (30.5B MoE, 128 Experts) on Single RTX 4070 12 GB
    cats = [
        "Original FP16\n(Won't fit 12GB)",
        "GGUF Q4_K_M\n(~40% CPU offload)",
        "Konrad 3×3-Grid\nDisk (14.5 GB)",
        "ALL 48/48 Layers in\nRTX 4070 VRAM!",
    ]
    vals = [61.0, 18.6, 14.53, 11.15]
    cols = ["#dc2626", "#f59e0b", "#0284c7", "#7c3aed"]
    y = np.arange(len(cats))
    bars = ax2.barh(y, vals, color=cols, height=0.56, edgecolor="#0f172a", linewidth=0.6)
    ax2.axvline(12.88, color="#059669", ls="--", lw=1.8, label="RTX 4070 VRAM Limit (12.88 GB)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 72)
    ax2.set_xlabel("Model Memory Footprint (GB)")
    ax2.set_title("B) Live Qwen3-30B-A3B (30.5B MoE) on Single RTX 4070")

    for b, v in zip(bars, vals):
        ax2.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f} GB", va="center", fontweight="bold", fontsize=9.5)

    ax2.text(
        22.5, 2.85,
        "ALL-IN-VRAM Verified on Single RTX 4070:\n"
        "• ALL 48/48 Layers in 11.15 GB VRAM (0 RAM offload!)\n"
        "• 6-bit Dir + Zero-Alloc Int8 Triton + CUDA-Graph\n"
        "• Live Decode: 20.4 tok/s (full 48L, no MTP!)\n"
        "• Pure Batched 8-Exp Triton: 91.1 tok/s\n"
        "• Math: 45 km / 35 min = 77.14 km/h",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef2ff", edgecolor="#a5b4fc"),
    )
    ax2.legend(loc="lower right", fontsize=8.4, frameon=True)

    fig.tight_layout()
    out_path = os.path.join(OUT, "fig1_grid3x3_results.png")
    fig.savefig(out_path)
    plt.close(fig)
    print("Gespeichert:", out_path)


if __name__ == "__main__":
    main()
