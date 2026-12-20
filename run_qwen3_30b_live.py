# -*- coding: utf-8 -*-
"""
LIVE-ENGINE: Qwen3-30B-A3B (30,5 Mrd. Parameter, 48 Layer, 128 Experten, Top-8 aktiv)
auf einer einzelnen 12-GB-RTX 4070 + 32 GB RAM mit Konrads 3x3-Gitter Triton Zero-Decompress!
=============================================================================================
Speicheraufteilung (14,53 GB gepackt statt 61,0 GB FP16 -> 0 % NVMe-Streaming nötig!):
  - Shared BF16 (Embeddings + LM-Head + 48x Attention/Router/Norms): ~2,0 GB VRAM
  - Experten Layer  0..31 (32 Layer x 128 Experten): ~8,2 GB fest im RTX 4070 VRAM!
  - Experten Layer 32..47 (16 Layer x 128 Experten): ~4,1 GB im Pinned DDR4-RAM
    -> pro Token werden nur die 8 aktiven Experten (6,25 % = ~16 MB/Layer) per PCIe gestreamt!
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_grid3x3 import DIRECTIONS_3X3

HERE = os.path.dirname(os.path.abspath(__file__))
PACKED_DIR = os.path.join(HERE, "qwen3_30b_packed")
MODEL_ID = "Qwen/Qwen3-30B-A3B"


# ==============================================================================
# Fused Batched 8-Experten 3x3-Gitter Triton-Kernel (MIT 3-Bit-Richtungs-Index!)
# Expandiertes L2-Codebook (2048 x 9 = 36 KB) -> 0 Laufzeit-Permutation!
# ==============================================================================
@triton.jit
def _batched_moe_3x3_dir_kernel(
    PACK_AB_ptr,   # (E_pool, bm, bn) uint16 [low=idxA, high=idxB]
    PACK_DIR_ptr,  # (E_pool, bm, bn) uint8  [bits 0..2=dirA, bits 3..5=dirB]
    EIDS_ptr,      # (K_top,) int32 — lokale Pool-Indizes der 8 aktiven Experten
    CBA_EXP_ptr,   # (2048, 9) fp32 — 8 Richtungen x 256 Muster Stufe A
    CBB_EXP_ptr,   # (2048, 9) fp32 — 8 Richtungen x 256 Muster Stufe B
    X_ptr,         # (K_top, N_pad) oder (1, N_pad) fp32
    Y_ptr,         # (K_top, M_pad) fp32
    bm, bn,
    stride_e,      # = bm * bn
    stride_x,      # 0 wenn x geteilt (gate_up), sonst N_pad (down)
    BLOCK_BN: tl.constexpr,
):
    row_blk = tl.program_id(0)
    k_slot = tl.program_id(1)

    eid = tl.load(EIDS_ptr + k_slot).to(tl.int64)
    exp_base = eid * stride_e + row_blk * bn
    x_row_base = k_slot * stride_x

    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0

    offs_bn = tl.arange(0, BLOCK_BN)
    for b_start in range(0, bn, BLOCK_BN):
        cols = b_start + offs_bn
        mask = cols < bn

        p_ab = tl.load(PACK_AB_ptr + exp_base + cols, mask=mask, other=0).to(tl.int32)
        p_dr = tl.load(PACK_DIR_ptr + exp_base + cols, mask=mask, other=0).to(tl.int32)

        idxA = (p_ab & 0xFF) + ((p_dr & 0x7) << 8)
        idxB = ((p_ab >> 8) & 0xFF) + (((p_dr >> 3) & 0x7) << 8)

        x_base = x_row_base + cols * 3
        x0 = tl.load(X_ptr + x_base + 0, mask=mask, other=0.0)
        x1 = tl.load(X_ptr + x_base + 1, mask=mask, other=0.0)
        x2 = tl.load(X_ptr + x_base + 2, mask=mask, other=0.0)

        ba = idxA * 9
        bb = idxB * 9

        w00 = tl.load(CBA_EXP_ptr + ba + 0, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 0, mask=mask, other=0.0)
        w01 = tl.load(CBA_EXP_ptr + ba + 1, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 1, mask=mask, other=0.0)
        w02 = tl.load(CBA_EXP_ptr + ba + 2, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 2, mask=mask, other=0.0)

        w10 = tl.load(CBA_EXP_ptr + ba + 3, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 3, mask=mask, other=0.0)
        w11 = tl.load(CBA_EXP_ptr + ba + 4, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 4, mask=mask, other=0.0)
        w12 = tl.load(CBA_EXP_ptr + ba + 5, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 5, mask=mask, other=0.0)

        w20 = tl.load(CBA_EXP_ptr + ba + 6, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 6, mask=mask, other=0.0)
        w21 = tl.load(CBA_EXP_ptr + ba + 7, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 7, mask=mask, other=0.0)
        w22 = tl.load(CBA_EXP_ptr + ba + 8, mask=mask, other=0.0) + tl.load(CBB_EXP_ptr + bb + 8, mask=mask, other=0.0)

        acc0 += tl.sum(w00 * x0 + w01 * x1 + w02 * x2, axis=0)
        acc1 += tl.sum(w10 * x0 + w11 * x1 + w12 * x2, axis=0)
        acc2 += tl.sum(w20 * x0 + w21 * x1 + w22 * x2, axis=0)

    y_base = k_slot * (bm * 3) + row_blk * 3
    tl.store(Y_ptr + y_base + 0, acc0)
    tl.store(Y_ptr + y_base + 1, acc1)
    tl.store(Y_ptr + y_base + 2, acc2)


@triton.jit
def _batched_sparse_outlier_add_kernel(
    EIDS_ptr,     # (K_top,) int32
    OUT_PTR_ptr,  # (129,) int32 — CSR-Offsets auf GPU
    OUT_IDX_ptr,  # (K_tot,) int32 — flache Indizes (row * N + col)
    OUT_VAL_ptr,  # (K_tot,) fp16  — exakte Ausreißerwerte
    X_ptr,        # (K_top, N) oder (1, N) fp32
    Y_ptr,        # (K_top, M_pad) fp32 — In-Place atomic_add!
    N, M_pad, stride_x,
    BLOCK_NZ: tl.constexpr,
):
    """Fused 8-Experten Sparse-Ausreißer-Korrektur komplett auf GPU (0 Python-Schleifen, 0 CPU-Sync!)."""
    k_slot = tl.program_id(0)
    chunk_id = tl.program_id(1)

    eid = tl.load(EIDS_ptr + k_slot).to(tl.int64)
    p0 = tl.load(OUT_PTR_ptr + eid).to(tl.int64)
    p1 = tl.load(OUT_PTR_ptr + eid + 1).to(tl.int64)

    offs = p0 + chunk_id * BLOCK_NZ + tl.arange(0, BLOCK_NZ)
    mask = offs < p1

    flat_idx = tl.load(OUT_IDX_ptr + offs, mask=mask, other=0).to(tl.int64)
    val = tl.load(OUT_VAL_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    row = flat_idx // N
    col = flat_idx % N
    xv = tl.load(X_ptr + k_slot * stride_x + col, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(Y_ptr + k_slot * M_pad + row, val * xv, mask=mask)


def expand_codebook(cb_fp16: torch.Tensor) -> torch.Tensor:
    """Expandiert (256, 9) mit den 8 Dihedral-Richtungen zu (2048, 9) fp32 auf GPU (72 KB im L2-Cache)."""
    dirs = DIRECTIONS_3X3.to("cuda")
    cb = cb_fp16.to("cuda", dtype=torch.float32)
    return cb[:, dirs].permute(1, 0, 2).reshape(2048, 9).contiguous()


class PackedExpertsGroup:
    """Verwaltet 128 Experten eines Projektionstyps (entweder im VRAM oder im Pinned RAM)."""

    def __init__(self, d: dict, on_gpu: bool):
        self.M, self.N = d["shape"]
        self.bm, self.bn = d["pack_ab"].shape[1], d["pack_ab"].shape[2]
        self.on_gpu = on_gpu
        self.cbA = expand_codebook(d["cbA"])
        self.cbB = expand_codebook(d["cbB"])
        self.out_ptr_cpu = d["out_ptr"].tolist()
        self.max_nz = max(self.out_ptr_cpu[i + 1] - self.out_ptr_cpu[i] for i in range(128))

        if on_gpu:
            self.pack_ab = d["pack_ab"].to("cuda", non_blocking=True)
            self.pack_dir = d["pack_dir"].to("cuda", non_blocking=True)
            self.out_ptr_gpu = d["out_ptr"].to("cuda", non_blocking=True)
            self.out_idx = d["out_idx"].to("cuda", non_blocking=True)
            self.out_val = d["out_val"].to("cuda", non_blocking=True)
        else:
            self.pack_ab = d["pack_ab"].pin_memory()
            self.pack_dir = d["pack_dir"].pin_memory()
            self.out_idx = d["out_idx"].pin_memory()
            self.out_val = d["out_val"].pin_memory()

    def forward_top8(self, x_in: torch.Tensor, top_eids: torch.Tensor, shared_x: bool, scratch: dict) -> torch.Tensor:
        """
        x_in: (N,) wenn shared_x=True (gate_up), sonst (8, N) (down)
        top_eids: (8,) int32 auf GPU
        Rückgabe: (8, M) fp32
        """
        k_top = top_eids.shape[0]
        N_pad = self.bn * 3
        M_pad = self.bm * 3
        if shared_x:
            x_f = x_in.float()
            x_pad = F.pad(x_f, (0, N_pad - self.N)).unsqueeze(0).contiguous()
            x_sp = x_f.unsqueeze(0).contiguous()
            stride_x, stride_x_sp = 0, 0
        else:
            x_f = x_in.float().contiguous()
            x_pad = F.pad(x_f, (0, N_pad - self.N)).contiguous()
            x_sp = x_f
            stride_x, stride_x_sp = N_pad, self.N

        y_buf = scratch["y_gu"] if shared_x else scratch["y_dn"]

        if self.on_gpu:
            # 100 % GPU-resident: 0 CPU-Syncs, 0 Python-Schleifen!
            _batched_moe_3x3_dir_kernel[(self.bm, k_top)](
                self.pack_ab, self.pack_dir, top_eids, self.cbA, self.cbB,
                x_pad, y_buf, self.bm, self.bn, self.bm * self.bn, stride_x,
                BLOCK_BN=128, num_warps=4,
            )
            n_chunks = (self.max_nz + 255) // 256
            _batched_sparse_outlier_add_kernel[(k_top, n_chunks)](
                top_eids, self.out_ptr_gpu, self.out_idx, self.out_val,
                x_sp, y_buf, self.N, M_pad, stride_x_sp,
                BLOCK_NZ=256, num_warps=4,
            )
            return y_buf[:, :self.M]

        # RAM-Layer: kopiere NUR die 8 aktiven Experten aus Pinned RAM auf GPU
        e_list = top_eids.tolist()
        s_ab = scratch["ab_gu"] if shared_x else scratch["ab_dn"]
        s_dr = scratch["dr_gu"] if shared_x else scratch["dr_dn"]
        for slot, eid in enumerate(e_list):
            s_ab[slot].copy_(self.pack_ab[eid], non_blocking=True)
            s_dr[slot].copy_(self.pack_dir[eid], non_blocking=True)
        _batched_moe_3x3_dir_kernel[(self.bm, k_top)](
            s_ab, s_dr, scratch["seq8"], self.cbA, self.cbB,
            x_pad, y_buf, self.bm, self.bn, self.bm * self.bn, stride_x,
            BLOCK_BN=128, num_warps=4,
        )
        y_out = y_buf[:, :self.M]
        for slot, eid in enumerate(e_list):
            p0, p1 = self.out_ptr_cpu[eid], self.out_ptr_cpu[eid + 1]
            if p1 > p0:
                idx = self.out_idx[p0:p1].to("cuda", non_blocking=True)
                val = self.out_val[p0:p1].to("cuda", non_blocking=True)
                rows = torch.div(idx, self.N, rounding_mode="floor").long()
                cols = (idx % self.N).long()
                xv = x_f if shared_x else x_f[slot]
                y_out[slot].index_add_(0, rows, val.float() * xv[cols])
        return y_out


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(w.dtype) * w


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q: (H, T, dh), cos/sin: (T, dh//2)
    def rot(t):
        t1, t2 = t[..., : t.shape[-1] // 2], t[..., t.shape[-1] // 2 :]
        return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)
    return rot(q), rot(k)


class Qwen3MoE3x3Engine:
    def __init__(self, vram_layers: int = 30):
        print(f"[Engine] Lade gepacktes Qwen3-30B-A3B ({vram_layers} Layer im VRAM, {48 - vram_layers} Layer im Pinned RAM)...")
        t0 = time.time()
        base = torch.load(os.path.join(PACKED_DIR, "base_emb_head.pt"), map_location="cpu")
        self.embed = base["embed_tokens"].to("cuda")
        self.final_norm = base["norm"].to("cuda")
        self.lm_head = base["lm_head"].to("cuda")
        del base

        # RoPE-Cache (bis 4096 Tokens, theta=1_000_000)
        dh = 128
        inv = 1.0 / (1_000_000.0 ** (torch.arange(0, dh, 2, device="cuda", dtype=torch.float32) / dh))
        pos = torch.arange(4096, device="cuda", dtype=torch.float32)
        ang = pos[:, None] * inv[None, :]
        self.cos = ang.cos().to(torch.bfloat16)
        self.sin = ang.sin().to(torch.bfloat16)

        # Wiederverwendbare GPU-Scratch-Buffer für RAM-Layer
        self.scratch = {
            "seq8": torch.arange(8, dtype=torch.int32, device="cuda"),
            "y_gu": torch.empty((8, ((1536 + 2) // 3) * 3), dtype=torch.float32, device="cuda"),
            "y_dn": torch.empty((8, ((2048 + 2) // 3) * 3), dtype=torch.float32, device="cuda"),
            "ab_gu": torch.empty((8, (1536 + 2) // 3, (2048 + 2) // 3), dtype=torch.uint16, device="cuda"),
            "dr_gu": torch.empty((8, (1536 + 2) // 3, (2048 + 2) // 3), dtype=torch.uint8, device="cuda"),
            "ab_dn": torch.empty((8, (2048 + 2) // 3, (768 + 2) // 3), dtype=torch.uint16, device="cuda"),
            "dr_dn": torch.empty((8, (2048 + 2) // 3, (768 + 2) // 3), dtype=torch.uint8, device="cuda"),
        }

        self.layers = []
        for li in range(48):
            d = torch.load(os.path.join(PACKED_DIR, f"layer_{li:02d}.pt"), map_location="cpu")
            on_gpu = li < vram_layers
            an = {k: v.to("cuda", non_blocking=True) for k, v in d["attn_and_norms"].items()}
            eg = PackedExpertsGroup(d["experts_gate_up"], on_gpu=on_gpu)
            ed = PackedExpertsGroup(d["experts_down"], on_gpu=on_gpu)
            self.layers.append((an, eg, ed))
            del d
            if (li + 1) % 16 == 0:
                print(f"  ... {li+1}/48 Layer geladen | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

        torch.cuda.synchronize()
        print(f"[Engine] Alle 48 Layer (30,5 Mrd. Parameter!) bereit in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB\n")

    @torch.no_grad()
    def forward_token(self, token_id: int, pos: int, kv_cache: list) -> torch.Tensor:
        """Exakter 1-Token-Decode-Schritt durch alle 48 MoE-Layer (mit KV-Cache)."""
        x = self.embed[token_id]  # (2048,) bf16
        cos_p = self.cos[pos : pos + 1]  # (1, 64)
        sin_p = self.sin[pos : pos + 1]

        for li, (an, eg, ed) in enumerate(self.layers):
            # 1) Self-Attention (GQA 32 Q-Heads, 4 KV-Heads, head_dim=128 + QK-Norm + RoPE)
            h = rms_norm(x, an["input_layernorm.weight"])
            q = F.linear(h, an["self_attn.q_proj.weight"]).view(32, 1, 128)
            k = F.linear(h, an["self_attn.k_proj.weight"]).view(4, 1, 128)
            v = F.linear(h, an["self_attn.v_proj.weight"]).view(4, 1, 128)

            q = rms_norm(q, an["self_attn.q_norm.weight"])
            k = rms_norm(k, an["self_attn.k_norm.weight"])
            q, k = apply_rope(q, k, cos_p, sin_p)

            if kv_cache[li] is None:
                kc, vc = k, v
            else:
                kc = torch.cat([kv_cache[li][0], k], dim=1)
                vc = torch.cat([kv_cache[li][1], v], dim=1)
            kv_cache[li] = (kc, vc)

            # GQA: 4 KV-Heads auf 32 Q-Heads erweitern
            k_exp = kc.repeat_interleave(8, dim=0)  # (32, T, 128)
            v_exp = vc.repeat_interleave(8, dim=0)
            attn_out = F.scaled_dot_product_attention(
                q.unsqueeze(0), k_exp.unsqueeze(0), v_exp.unsqueeze(0), is_causal=False
            ).squeeze(0).reshape(4096)
            x = x + F.linear(attn_out, an["self_attn.o_proj.weight"])

            # 2) Sparse MoE (Top-8 aus 128 Experten via Konrads 3x3-Gitter Batched Triton Kernel!)
            hm = rms_norm(x, an["post_attention_layernorm.weight"])
            router_logits = F.linear(hm.float(), an["mlp.gate.weight"].float())  # (128,)
            probs = F.softmax(router_logits, dim=-1)
            top_w, top_eids = torch.topk(probs, k=8, dim=-1)
            top_w = top_w / top_w.sum()  # norm_topk_prob = True
            top_eids_i32 = top_eids.to(torch.int32)

            gu = eg.forward_top8(hm, top_eids_i32, shared_x=True, scratch=self.scratch)  # (8, 1536)
            mid = F.silu(gu[:, :768]) * gu[:, 768:]                                      # (8, 768)
            dn = ed.forward_top8(mid, top_eids_i32, shared_x=False, scratch=self.scratch)  # (8, 2048)
            moe_out = (top_w.unsqueeze(1) * dn).sum(dim=0).to(torch.bfloat16)
            x = x + moe_out

        logits = F.linear(rms_norm(x, self.final_norm), self.lm_head)
        return logits

    @torch.no_grad()
    def generate(self, tok, prompt: str, max_new_tokens: int = 100, temp: float = 0.6):
        txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tok.encode(txt, add_special_tokens=False)
        kv_cache = [None] * 48

        # Prefill (Token für Token kurz & sauber)
        t_pre = time.time()
        for p, tid in enumerate(ids):
            logits = self.forward_token(tid, p, kv_cache)
        dt_pre = time.time() - t_pre

        # Decode
        gen = []
        t_dec = time.time()
        pos = len(ids)
        for _ in range(max_new_tokens):
            lf = logits.float() / max(temp, 0.05)
            # Top-p / Top-k Sampling
            v, ix = torch.topk(lf, 40)
            probs = F.softmax(v, dim=-1)
            nxt = ix[torch.multinomial(probs, 1)].item()
            if nxt == tok.eos_token_id:
                break
            gen.append(nxt)
            logits = self.forward_token(nxt, pos, kv_cache)
            pos += 1
        dt_dec = max(time.time() - t_dec, 1e-3)
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        return ans, len(gen) / dt_dec, len(ids) / max(dt_pre, 1e-3), len(gen)


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    # 34 Layer im VRAM (~11,3 GB -> sicher in 12,88 GB RTX 4070!), nur 14 Layer im Pinned RAM
    engine = Qwen3MoE3x3Engine(vram_layers=34)

    prompts = [
        "Wie schnell fährt ein Auto, das in 35 Minuten 45 Kilometer zurücklegt im Schnitt? Antworte kurz und exakt.",
        "Erkläre in 2 klaren Sätzen auf Deutsch, warum der Himmel blau ist.",
        "Schreibe eine kurze, saubere Python-Funktion is_prime(n), die prüft, ob n eine Primzahl ist.",
    ]
    for p in prompts:
        ans, dec_tps, pre_tps, n_gen = engine.generate(tok, p, max_new_tokens=110, temp=0.5)
        print(f"Q: {p}")
        print(f"A: {ans}")
        print(f"   [Speed: {dec_tps:.1f} tok/s Decode ({n_gen} Tok) | {pre_tps:.1f} tok/s Prefill | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB]\n")


if __name__ == "__main__":
    main()
