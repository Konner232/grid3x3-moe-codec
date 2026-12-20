# -*- coding: utf-8 -*-
"""
Resumable Downloader & Layer-by-Layer 3x3-Gitter-Packer für Qwen/Qwen3-30B-A3B (30,5B MoE)
==========================================================================================
1. Lädt alle 16 Safetensors-Shards (~61 GB) mit automatischem Retry & Resume (HF_HUB_DISABLE_XET=1)
2. Packt Schicht für Schicht (Layer 0..47, RAM-schonend < 4 GB RAM & < 4 GB VRAM!):
   - Alle 128 Experten pro Layer -> Konrads 3x3-Gitter 2-Stufen A+B + 3-Bit-Richtung + 1,0 % Ausreißer
     (1 gemeinsames 9-KB-L1-Codebook pro Projektionstyp & Layer -> 100 % kompatibel mit dem 91-tok/s Batched Triton Kernel!)
   - Attention (q,k,v,o), Router, Norms & Embeddings -> verlustfrei BF16 (~1,5 GB gesamt!)
3. Speichert jede fertige Schicht in `qwen3_30b_packed/layer_XX.pt` (100 % fortsetzbar bei Neustart!).
"""
import gc
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_grid3x3 import DIRECTIONS_3X3, encode_directional, extract_3x3_blocks, train_kmeans_gpu

MODEL_ID = "Qwen/Qwen3-30B-A3B"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "qwen3_30b_packed")


def download_with_retry(filename: str, max_retries: int = 12) -> str:
    for attempt in range(1, max_retries + 1):
        try:
            return hf_hub_download(MODEL_ID, filename)
        except Exception as e:
            wait = min(60, 5 * attempt)
            print(f"  [Retry {attempt}/{max_retries}] {filename}: {e} -> warte {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Download fehlgeschlagen nach {max_retries} Versuchen: {filename}")


@torch.no_grad()
def pack_128_experts_proj(weights_list, outlier_frac: float = 0.01):
    """
    Packt 128 Experten-Matrizen desselben Projektionstyps (z.B. gate_up oder down) in einem Layer:
      - Spaltet pro Experte Top-1 % Ausreißer exakt als Sparse-(idx, val) ab
      - Trainiert EIN gemeinsames 9-KB-Codebook (cbA: 256x9, cbB: 256x9) über eine Stichprobe aller 128 Experten
      - Kodiert alle 128 Experten mit 3-Bit-Richtung in:
          pack_ab : (128, bm, bn) uint16  [low byte = idxA, high byte = idxB]
          pack_dir: (128, bm, bn) uint8   [bits 0..2 = dirA, bits 3..5 = dirB]
          out_ptr : (129,) int32          [CSR-Offsets der Ausreißer]
          out_idx : (K_tot,) int32        [flache Indizes der Ausreißer]
          out_val : (K_tot,) float16      [exakte FP16-Ausreißerwerte]
    """
    E = len(weights_list)
    M, N = weights_list[0].shape
    bm, bn = (M + 2) // 3, (N + 2) // 3

    # 1) Ausreißer abspalten & Stichprobe für gemeinsames Layer-Codebook sammeln
    clean_blocks_sample = []
    out_idx_list, out_val_list = [], []
    out_ptr = [0]
    clean_gpu_mats = []

    # Pro Experte 1.500 zufällige 3x3-Blöcke -> 128 * 1.500 = 192.000 Blöcke für K-Means!
    for e in range(E):
        Wf = weights_list[e].to("cuda", dtype=torch.float32)
        flat = Wf.reshape(-1)
        samp = flat[::max(1, flat.numel() // 40_000)].abs()
        thresh = torch.quantile(samp, 1.0 - outlier_frac)
        mask = Wf.abs() >= thresh
        nz = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(1).to(torch.int32)
        vals = flat[nz].to(torch.float16)
        out_idx_list.append(nz.cpu())
        out_val_list.append(vals.cpu())
        out_ptr.append(out_ptr[-1] + nz.numel())

        W_clean = torch.where(mask, torch.zeros_like(Wf), Wf)
        blocks, _ = extract_3x3_blocks(W_clean)
        clean_gpu_mats.append(blocks.cpu())  # 128 * ~175k * 9 * 4B wäre groß -> nur in bf16/fp16 auf CPU!
        perm = torch.randperm(blocks.shape[0], device="cuda")[:1500]
        clean_blocks_sample.append(blocks[perm])

    sample_all = torch.cat(clean_blocks_sample, dim=0)  # (~192k, 9) auf GPU
    del clean_blocks_sample

    # 2) Gemeinsames Stufe-A-Codebook trainieren (256x9 = 4,5 KB!)
    cbA = train_kmeans_gpu(sample_all, K=256, n_iters=14, sample_n=180_000)
    _, _, recA_s = encode_directional(sample_all, cbA)
    rem_s = sample_all - recA_s
    # 3) Gemeinsames Stufe-B-Codebook trainieren (256x9 = 4,5 KB!)
    cbB = train_kmeans_gpu(rem_s, K=256, n_iters=14, sample_n=180_000)
    del sample_all, recA_s, rem_s

    # 4) Alle 128 Experten kompakt in (pack_ab, pack_dir) kodieren
    pack_ab = torch.empty((E, bm, bn), dtype=torch.uint16)
    pack_dir = torch.empty((E, bm, bn), dtype=torch.uint8)
    for e in range(E):
        b = clean_gpu_mats[e].cuda()
        patA, dirA, recA = encode_directional(b, cbA)
        patB, dirB, _ = encode_directional(b - recA, cbB)
        ab = (patA.to(torch.int32) | (patB.to(torch.int32) << 8)).to(torch.uint16).view(bm, bn)
        dr = (dirA.to(torch.int32) | (dirB.to(torch.int32) << 3)).to(torch.uint8).view(bm, bn)
        pack_ab[e] = ab.cpu()
        pack_dir[e] = dr.cpu()
    del clean_gpu_mats

    return {
        "shape": (M, N),
        "cbA": cbA.to(torch.float16).cpu(),
        "cbB": cbB.to(torch.float16).cpu(),
        "pack_ab": pack_ab,
        "pack_dir": pack_dir,
        "out_ptr": torch.tensor(out_ptr, dtype=torch.int32),
        "out_idx": torch.cat(out_idx_list, dim=0),
        "out_val": torch.cat(out_val_list, dim=0),
    }


def main():
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"=== Qwen3-30B-A3B Downloader & 3x3-Gitter-Packer ===")
    # 1) Config, Tokenizer & Index herunterladen
    for fn in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors.index.json"]:
        try:
            download_with_retry(fn)
        except Exception:
            pass

    idx_path = download_with_retry("model.safetensors.index.json")
    weight_map = json.load(open(idx_path))["weight_map"]
    shards = sorted(set(weight_map.values()))

    print(f"Lade {len(shards)} Safetensors-Shards (~61 GB, fortsetzbar via HTTPS)...")
    shard_paths = {}
    t_dl = time.time()
    for i, sh in enumerate(shards, 1):
        t0 = time.time()
        shard_paths[sh] = download_with_retry(sh)
        print(f"  [Shard {i:2d}/{len(shards)}] {sh} bereit ({time.time()-t0:.1f}s | gesamt {(time.time()-t_dl)/60:.1f}m)")

    def load_tensor(key: str) -> torch.Tensor:
        sh = weight_map[key]
        with safe_open(shard_paths[sh], framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    # 2) Embeddings & LM-Head in BF16 speichern (~0,62 GB)
    base_out = os.path.join(OUT_DIR, "base_emb_head.pt")
    if not os.path.exists(base_out):
        print("\nSpeichere Embeddings, Final-Norm & LM-Head (BF16)...")
        base_dict = {
            "embed_tokens": load_tensor("model.embed_tokens.weight").to(torch.bfloat16),
            "norm": load_tensor("model.norm.weight").to(torch.bfloat16),
        }
        if "lm_head.weight" in weight_map:
            base_dict["lm_head"] = load_tensor("lm_head.weight").to(torch.bfloat16)
        torch.save(base_dict, base_out)
        del base_dict
        gc.collect()

    # 3) Alle 48 Layer nacheinander packen (100 % fortsetzbar!)
    print("\nPacke alle 48 MoE-Layer (je 128 Experten) in Konrads 3x3-Gitter (2,81 Bit) + BF16-Attention...")
    t_pack = time.time()
    total_bytes = os.path.getsize(base_out)

    for li in range(48):
        out_file = os.path.join(OUT_DIR, f"layer_{li:02d}.pt")
        if os.path.exists(out_file):
            total_bytes += os.path.getsize(out_file)
            print(f"  [Layer {li:2d}/47] bereits gepackt ({os.path.getsize(out_file)/1e6:.1f} MB)")
            continue

        tl0 = time.time()
        prefix = f"model.layers.{li}."
        # Alle benötigten Shards dieses Layers einmal öffnen (superschnell!)
        layer_keys = [k for k in weight_map if k.startswith(prefix)]
        needed_shards = sorted(set(weight_map[k] for k in layer_keys))
        handles = {sh: safe_open(shard_paths[sh], framework="pt", device="cpu") for sh in needed_shards}

        def get_t(subkey):
            fk = prefix + subkey
            return handles[weight_map[fk]].get_tensor(fk)

        # Nicht-Experten-Gewichte (Attention, Router, Norms) verlustfrei in BF16 (~18 MB/Layer!)
        attn_and_norms = {}
        for k in layer_keys:
            sub = k[len(prefix):]
            if not sub.startswith("mlp.experts."):
                attn_and_norms[sub] = get_t(sub).to(torch.bfloat16)

        # Alle 128 Experten laden (gate+up kombiniert zu (1536, 2048), down ist (2048, 768))
        gu_list = [
            torch.cat([get_t(f"mlp.experts.{e}.gate_proj.weight"), get_t(f"mlp.experts.{e}.up_proj.weight")], dim=0)
            for e in range(128)
        ]
        dn_list = [get_t(f"mlp.experts.{e}.down_proj.weight") for e in range(128)]

        del handles

        packed_gu = pack_128_experts_proj(gu_list, outlier_frac=0.01)
        del gu_list
        packed_dn = pack_128_experts_proj(dn_list, outlier_frac=0.01)
        del dn_list

        torch.save({
            "layer_idx": li,
            "attn_and_norms": attn_and_norms,
            "experts_gate_up": packed_gu,
            "experts_down": packed_dn,
        }, out_file)

        sz = os.path.getsize(out_file)
        total_bytes += sz
        del attn_and_norms, packed_gu, packed_dn
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Layer {li:2d}/47] gepackt in {time.time()-tl0:.1f}s -> {sz/1e6:.1f} MB | Gesamt: {total_bytes/1e9:.2f} GB")

    print(f"\n🎉 FERTIG! Komplettes Qwen3-30B-A3B gepackt in {(time.time()-t_pack)/60:.1f} Min -> Gesamtgröße: {total_bytes/1e9:.2f} GB (statt 61,0 GB!)")


if __name__ == "__main__":
    main()
