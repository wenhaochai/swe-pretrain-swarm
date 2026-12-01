#!/usr/bin/env python3
"""Paired 2-seed real-/data/train unseen-repo study (#e032d28, sr-12 Group A).

Compares at BOTH equal steps/tokens AND equal compute time on real OpenHands
coding trajectories from /data/train ONLY (zero /data/dev access):
  1. dense_inkling2:            Dense Inkling 2 Mini (L=6 [2+3x2+2=10 visits], I=288)
  2. moe_inkling2:              Iso-Active Inkling-2-MoE (I_sh=144, Top-2/8 I_exp=72 -> I_act=288)
  3. moe_inkling2_dirpmi:       moe_inkling2 + Directed +1 Positive-PMI SVD Lexical Init (rank=24)
  4. moe_inkling2_dirpmi_conf06:moe_inkling2_dirpmi + annealed ConfPenalty-CE (beta=0.06 -> 0.0)
  5. qwen3_5to1_winner:         Matched-10L 5:1 SWA/Full Parallel-Qwen3 (Parallel + Gain8 + Shared 1xD Gate + DirPMI)
Plus zero-training static K=2 ensemble readouts (same-family vs cross-family Inkling-2-MoE + Parallel-Qwen3).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/exp03_a15m_inkling2_moe")
import model as M
import optim_zero1 as Z
import train as T_MOD

LN2 = math.log(2.0)
_ORIG_INKLING_ATTN_REF = M.inkling_attn_ref
_ACTIVE_WIN_LEN = 128


def _batched_inkling_attn_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact O(B * T^2) window-batched equivalent of inkling_attn_ref (avoids O((B*T)^2) cross-window matmul)."""
    N, H, hd = q.shape
    T = _ACTIVE_WIN_LEN
    if N == 0 or N % T != 0:
        return _ORIG_INKLING_ATTN_REF(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext)
    B = N // T
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5

    idx_glob = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx_glob, right=True)
    doc_start_bt = cu_seqlens[seg].view(B, T)
    win_base = (torch.arange(B, device=q.device, dtype=torch.int32) * T).unsqueeze(1)
    local_doc_start = (doc_start_bt - win_base).clamp_min(0)  # [B, T]

    qs = q.float().view(B, T, H, hd).permute(0, 2, 1, 3)  # [B, H, T, hd]
    ks = k.float().repeat_interleave(rep, dim=1).view(B, T, H, hd).permute(0, 2, 3, 1)  # [B, H, hd, T]
    vs = v.float().repeat_interleave(rep, dim=1).view(B, T, H, hd).permute(0, 2, 1, 3)  # [B, H, T, hd]
    scores = torch.matmul(qs, ks) * scale  # [B, H, T, T]

    rel_logits = F.linear(rel_states.float(), rel_proj_w.float()).view(B, T, H, rel_ext).permute(0, 2, 1, 3)
    t_idx = torch.arange(T, device=q.device, dtype=torch.int64)
    dist = t_idx[:, None] - t_idx[None, :]  # [T, T]
    gather_idx = dist.clamp(0, rel_ext - 1).view(1, 1, T, T).expand(B, H, T, T)
    pos_bias = rel_logits.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias

    k_pos = t_idx.view(1, 1, T)
    invalid = (dist.unsqueeze(0) < 0) | (k_pos < local_doc_start.unsqueeze(2))
    if is_sliding:
        invalid = invalid | (dist.unsqueeze(0) >= window)
    scores = scores.masked_fill(invalid.unsqueeze(1), float("-inf"))

    s_col = sinks.float().view(B, T, H).permute(0, 2, 1).unsqueeze(-1)  # [B, H, T, 1]
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, vs)  # [B, H, T, hd]
    return out.permute(0, 2, 1, 3).reshape(N, H, hd).to(q.dtype)


M.inkling_attn_ref = _batched_inkling_attn_cpu


def _fast_cpu_grouped_mm(x_sorted: torch.Tensor, w_oi: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Exact differentiable CPU grouped linear avoiding PyTorch CPU F.grouped_mm BF16 scalar fallback."""
    M_tot = x_sorted.shape[0]
    E, N_out, _ = w_oi.shape
    if M_tot == 0:
        return x_sorted.new_empty((0, N_out))
    chunks = []
    prev = 0
    offs_list = offs.tolist()
    x_f = x_sorted.float()
    w_f = w_oi.float()
    for e in range(E):
        end = offs_list[e]
        if end > prev:
            chunks.append(F.linear(x_f[prev:end], w_f[e]))
        prev = end
    return torch.cat(chunks, dim=0).to(x_sorted.dtype)


M.grouped_mm_bf16 = _fast_cpu_grouped_mm
M.fixed_tile_grouped_mm_cpu_eval = _fast_cpu_grouped_mm


# ---------------------------------------------------------------------------
# 1. Directed +1 Positive-PMI SVD Lexical Init (adapted from Levy & Goldberg
#    2014; sr-51/qwen60-directed count_init.py, strictly on train tokens only)
# ---------------------------------------------------------------------------
def fit_directed_pmi_svd(
    train_windows: np.ndarray,
    vocab_size: int,
    rank: int,
    excluded_ids: List[int],
    seed: int,
    discount: float = 0.75,
    power: float = 0.75,
    oversample: int = 16,
    n_iter: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes thin randomized SVD of discounted +1 adjacent positive-PMI on train windows ONLY."""
    toks = np.asarray(train_windows, dtype=np.int64)
    a = toks[:, :-1].reshape(-1)
    b = toks[:, 1:].reshape(-1)
    excl = np.zeros(vocab_size, dtype=bool)
    for eid in excluded_ids:
        if 0 <= eid < vocab_size:
            excl[eid] = True
    keep = (~excl[a]) & (~excl[b])
    a = a[keep]
    b = b[keep]
    if a.size == 0 or rank <= 0:
        z = torch.zeros(vocab_size, max(1, rank))
        m = torch.zeros(vocab_size, dtype=torch.bool)
        return z, z.clone(), m, m.clone()

    key = a * vocab_size + b
    uniq, cnt = np.unique(key, return_counts=True)
    rows = uniq // vocab_size
    cols = uniq % vocab_size
    cnt_f = cnt.astype(np.float64)

    left_tot = np.bincount(rows, weights=cnt_f, minlength=vocab_size)
    right_tot = np.bincount(cols, weights=cnt_f, minlength=vocab_size) ** power
    denom = max(float(right_tot.sum()), 1.0)
    expected = left_tot[rows] * (right_tot[cols] / denom)
    pmi = np.log(np.maximum(cnt_f - discount, 0.0) / np.maximum(expected, 1e-12) + 1e-12)
    pos = pmi > 0.0
    rows, cols, vals = rows[pos], cols[pos], pmi[pos].astype(np.float32)

    active_l = torch.from_numpy(np.bincount(rows, minlength=vocab_size) > 0)
    active_r = torch.from_numpy(np.bincount(cols, minlength=vocab_size) > 0)
    k = min(rank + oversample, vocab_size - 1)
    idx = torch.stack([torch.from_numpy(rows), torch.from_numpy(cols)], dim=0)
    mat = torch.sparse_coo_tensor(
        idx, torch.from_numpy(vals), size=(vocab_size, vocab_size), dtype=torch.float32
    ).coalesce()
    mat_t = mat.transpose(0, 1).coalesce()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 4242)
    q = torch.randn(vocab_size, k, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(torch.sparse.mm(mat, q), mode="reduced")
    for _ in range(n_iter):
        q, _ = torch.linalg.qr(torch.sparse.mm(mat_t, q), mode="reduced")
        q, _ = torch.linalg.qr(torch.sparse.mm(mat, q), mode="reduced")
    b_small = torch.sparse.mm(mat_t, q).transpose(0, 1)  # [k, V]
    u_hat, s_vals, vh = torch.linalg.svd(b_small, full_matrices=False)
    r_use = min(rank, s_vals.numel())
    rt = s_vals[:r_use].clamp_min(0.0).sqrt()
    dir_in = (q @ u_hat[:, :r_use]) * rt.unsqueeze(0)
    dir_out = vh[:r_use].transpose(0, 1) * rt.unsqueeze(0)
    return dir_in, dir_out, active_l, active_r


@torch.no_grad()
def install_directed_pmi(
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    fitted: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    special_ids: List[int],
) -> int:
    """Row-norm-preserving overwrite of columns :rank in embed & lm_head (exact Hyperball norm match)."""
    di, do, al, ar = fitted
    n_installed = 0
    for w, d, active in ((embed_weight, di, al), (lm_head_weight, do, ar)):
        r = min(w.shape[1], d.shape[1])
        wpart = w[:, :r]
        dpart = d[:, :r].to(device=w.device, dtype=torch.float32)
        act = active.clone().to(device=w.device)
        for sid in special_ids:
            if 0 <= sid < act.numel():
                act[sid] = False
        act &= (dpart.norm(dim=1) > 1e-8) & (wpart.float().norm(dim=1) > 1e-12)
        orig_slice_norm = wpart[act].float().norm(dim=1, keepdim=True)
        wpart[act] = (F.normalize(dpart[act], dim=1) * orig_slice_norm).to(w.dtype)
        n_installed = max(n_installed, int(act.sum().item()))
    return n_installed


# ---------------------------------------------------------------------------
# 2. Matched-Active-FLOP 5:1 Winner-Stack Parallel-Qwen3
#    (Parallel Attn+SwiGLU + 8x Embed Gain + Shared 1xD Gate + QK-Norm + <eos>-RoPE)
# ---------------------------------------------------------------------------
def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).flatten(-2)


class ParallelQwen3Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, intermediate: int, window: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.gqa = n_heads // n_kv_heads
        self.window = window

        self.attn_norm = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.mlp_norm = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.q_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(head_dim, dtype=torch.float32))
        # Stored 1D FP32 so GenericZeRO1MuonH routes to AdamW (wd=0.0); 2*sigmoid(0) = 1.0 at init
        self.head_gate = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False, dtype=torch.bfloat16)

        self.gate_proj = nn.Linear(d_model, intermediate, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(d_model, intermediate, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, d_model, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        swa_mask: torch.Tensor,
        full_mask: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        x_f = x.float()
        h_a = M.rms_norm(x_f, self.attn_norm, eps).to(torch.bfloat16)
        h_m = M.rms_norm(x_f, self.mlp_norm, eps).to(torch.bfloat16)

        q = self.q_proj(h_a).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(h_a).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h_a).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = M.rms_norm(q.float(), self.q_norm, eps).transpose(1, 2)
        k = M.rms_norm(k.float(), self.k_norm, eps).transpose(1, 2)
        q = _apply_rope(q, cos, sin).to(torch.bfloat16)
        k = _apply_rope(k, cos, sin).to(torch.bfloat16)
        if self.gqa > 1:
            k = k.repeat_interleave(self.gqa, dim=1)
            v = v.repeat_interleave(self.gqa, dim=1)

        mask = full_mask if self.window < 0 else swa_mask
        attn_y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        attn_y = attn_y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        gate_gain = (2.0 * torch.sigmoid(F.linear(h_a.float(), self.head_gate.unsqueeze(0)))).to(torch.bfloat16)
        attn_out = self.o_proj(attn_y * gate_gain)

        g = F.silu(self.gate_proj(h_m).float()) * self.up_proj(h_m).float()
        mlp_out = self.down_proj(g.to(torch.bfloat16))
        return (x_f + attn_out.float() + mlp_out.float()).to(torch.bfloat16)


class ParallelQwen3Winner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        intermediate: int,
        swa_window: int,
        eos_id: int,
        embed_gain: float = 8.0,
        rope_base: float = 10000.0,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.head_dim = head_dim
        self.swa_window = swa_window
        self.eos_id = eos_id
        self.embed_gain = embed_gain
        self.rms_eps = rms_eps

        self.embed = nn.Embedding(vocab_size, d_model, dtype=torch.float32)
        self.layers = nn.ModuleList([
            ParallelQwen3Block(
                d_model=d_model,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                intermediate=intermediate,
                window=-1 if ((i + 1) % 6 == 0 or i == n_layers - 1) else swa_window,
            )
            for i in range(n_layers)
        ])
        self.final_norm = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, dtype=torch.bfloat16)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def reset_parameters(self, seed: int = 0):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        D = self.d_model
        residual_std = (1.0 / math.sqrt(D)) / math.sqrt(2.0 * self.n_layers)

        def _tn(shape, std):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std, generator=gen)
            return t

        self.embed.weight.copy_(_tn(self.embed.weight.shape, 0.02))
        self.lm_head.weight.copy_(_tn(self.lm_head.weight.shape, 1.0 / math.sqrt(D)).to(torch.bfloat16))
        self.final_norm.fill_(1.0)
        for blk in self.layers:
            blk.attn_norm.fill_(1.0)
            blk.mlp_norm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.head_gate.zero_()
            for proj in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                proj.weight.copy_(_tn(proj.weight.shape, 1.0 / math.sqrt(D)).to(torch.bfloat16))
            blk.o_proj.weight.copy_(_tn(blk.o_proj.weight.shape, residual_std).to(torch.bfloat16))
            blk.down_proj.weight.copy_(_tn(blk.down_proj.weight.shape, residual_std).to(torch.bfloat16))

    def _seg_and_masks(self, ids_2d: torch.Tensor):
        B, T = ids_2d.shape
        device = ids_2d.device
        if self.eos_id >= 0 and T > 1:
            prev_eos = F.pad((ids_2d[:, :-1] == self.eos_id).to(torch.int32), (1, 0), value=0)
            seg_ids = prev_eos.cumsum(dim=1)
        else:
            seg_ids = torch.zeros((B, T), dtype=torch.int32, device=device)

        idx = torch.arange(T, device=device, dtype=torch.int64).unsqueeze(0).expand(B, T)
        seg_start = torch.zeros_like(idx)
        if T > 1:
            boundary = seg_ids[:, 1:] != seg_ids[:, :-1]
            b_pos = torch.where(boundary, idx[:, 1:], torch.zeros_like(idx[:, 1:]))
            seg_start[:, 1:] = torch.cummax(b_pos, dim=1).values
        pos = (idx - seg_start).float()
        freqs = pos.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        cos = freqs.cos().unsqueeze(1)
        sin = freqs.sin().unsqueeze(1)

        q_idx = torch.arange(T, device=device).view(1, 1, T, 1)
        k_idx = torch.arange(T, device=device).view(1, 1, 1, T)
        same_seg = seg_ids.view(B, 1, T, 1) == seg_ids.view(B, 1, 1, T)
        full_valid = same_seg & (k_idx <= q_idx)
        swa_valid = full_valid & ((q_idx - k_idx) < self.swa_window)
        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.bfloat16)
        zero = torch.tensor(0.0, device=device, dtype=torch.bfloat16)
        full_mask = torch.where(full_valid, zero, neg_inf)
        swa_mask = torch.where(swa_valid, zero, neg_inf)
        return cos, sin, swa_mask, full_mask

    def hidden_2d(self, ids_2d: torch.Tensor) -> torch.Tensor:
        cos, sin, swa_mask, full_mask = self._seg_and_masks(ids_2d)
        x = (self.embed_gain * self.embed(ids_2d)).to(torch.bfloat16)
        for blk in self.layers:
            x = blk(x, cos, sin, swa_mask, full_mask, self.rms_eps)
        return M.rms_norm_f32(x.float(), self.final_norm, self.rms_eps).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 3. Real /data/train Repository-Disjoint Fixture Builder (ZERO /data/dev reads)
# ---------------------------------------------------------------------------
def build_or_load_fixture(cache_path: str, data_root: str = "/data", vocab_size: int = 2048, seq_len: int = 128):
    if os.path.isfile(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    train_dir = os.path.join(data_root, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer.json"), data_root)
    src_toks, src_offs = T_MOD.load_source_tokens(train_dir)
    src_dec = T_MOD.SourceDecoder(tok_src_path)

    gz_path = os.path.join(train_dir, "sessions.jsonl.gz")
    repos_by_doc: List[str] = []
    target_scan = min(len(src_offs), 1200)
    with pa.input_stream(gz_path, compression="gzip") as stream:
        buf = b""
        while len(repos_by_doc) < target_scan:
            chunk = stream.read(262144)
            if not chunk:
                break
            buf += chunk
            while len(repos_by_doc) < target_scan:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                hdr = buf[: min(nl, 1024)]
                buf = buf[nl + 1 :]
                rk = ""
                for key_b in (b'"repo_key":"', b'"repo":"'):
                    p = hdr.find(key_b)
                    if p >= 0:
                        q0 = p + len(key_b)
                        q1 = hdr.find(b'"', q0)
                        if q1 > q0:
                            rk = hdr[q0:q1].decode("utf-8", "ignore")
                            break
                repos_by_doc.append(rk)

    by_repo = collections.defaultdict(list)
    for doc_i, rk in enumerate(repos_by_doc):
        slo, shi = int(src_offs[doc_i, 0]), int(src_offs[doc_i, 1])
        L = shi - slo
        if not rk:
            s_head, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
            rk = T_MOD._extract_repo_name_str(s_head)
        if rk and 1200 <= L <= 24000:
            by_repo[rk].append(doc_i)

    qual_repos = sorted([rk for rk, idxs in by_repo.items() if len(idxs) >= 2])
    rng_split = np.random.default_rng(20261201)
    perm = rng_split.permutation(len(qual_repos))
    train_repos = [qual_repos[i] for i in perm[:12]]
    hold_repos = [qual_repos[i] for i in perm[12:28]]

    train_doc_ids = []
    for rk in train_repos:
        train_doc_ids.extend(by_repo[rk][:2])
    hold_doc_ids = []
    for rk in hold_repos:
        hold_doc_ids.extend(by_repo[rk][:2])

    train_set = set(train_doc_ids)
    exclude_set = set(range(len(src_offs))) - train_set
    ctok = T_MOD.fit_copy_tokenizer(
        src_toks,
        src_offs,
        src_dec,
        target_vocab=vocab_size,
        fit_docs=len(train_doc_ids),
        seed=12,
        exclude_src_set=exclude_set,
        slice_toks=4096,
        max_mb=12.0,
        tc_frac=0.10,
    )
    tagger = T_MOD.ToolArgsTokenTagger(ctok)
    actual_vocab = ctok.vocab_size

    tok_byte_lens = np.zeros(actual_vocab, dtype=np.int32)
    special_ids = list(ctok.special_tokens.values())
    special_set = set(special_ids)
    for tid in range(actual_vocab):
        if tid in special_set:
            tok_byte_lens[tid] = 0
        else:
            tok_byte_lens[tid] = len(ctok.pb[tid])

    def _pack_docs(doc_ids: List[int]) -> Tuple[np.ndarray, np.ndarray, int]:
        stream_toks = []
        stream_cats = []
        for idx in doc_ids:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            if not s:
                continue
            body = ctok.encode(s)
            ids_no_eos = np.asarray(([ctok.bos_id] if hb else []) + body, dtype=np.int64)
            cats_no_eos = tagger.tag_session_slice(ids_no_eos, 0, len(ids_no_eos))
            full_ids = np.concatenate([ids_no_eos, np.array([ctok.eos_id], dtype=np.int64)]) if he else ids_no_eos
            full_cats = np.concatenate([cats_no_eos, np.zeros(1 if he else 0, dtype=np.uint8)])
            stream_toks.append(full_ids)
            stream_cats.append(full_cats)
        all_t = np.concatenate(stream_toks)
        all_c = np.concatenate(stream_cats)
        W = seq_len + 1
        n_win = len(all_t) // W
        win_t = all_t[: n_win * W].reshape(n_win, W)
        win_c = all_c[: n_win * W].reshape(n_win, W)
        return win_t, win_c, int(len(all_t))

    train_t, train_c, train_total_toks = _pack_docs(train_doc_ids)
    hold_t, hold_c, hold_total_toks = _pack_docs(hold_doc_ids)

    assert set(train_repos).isdisjoint(set(hold_repos)), "Repo leakage!"
    hold_tgt_t = hold_t[:, 1:]
    hold_tgt_c = hold_c[:, 1:]
    synth_bytes = int(tok_byte_lens[hold_tgt_t[hold_tgt_c == 6]].sum())
    copy_bytes = int(tok_byte_lens[hold_tgt_t[hold_tgt_c == 7]].sum())

    fixture = {
        "vocab_size": int(actual_vocab),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "special_ids": special_ids,
        "tok_byte_lens": tok_byte_lens,
        "train_t": train_t,
        "train_c": train_c,
        "hold_t": hold_t,
        "hold_c": hold_c,
        "n_train_repos": len(train_repos),
        "n_hold_repos": len(hold_repos),
        "n_train_docs": len(train_doc_ids),
        "n_hold_docs": len(hold_doc_ids),
        "train_total_toks": train_total_toks,
        "hold_total_toks": hold_total_toks,
        "hold_args_bytes": synth_bytes + copy_bytes,
        "hold_synth_bytes": synth_bytes,
        "hold_copy_bytes": copy_bytes,
        "build_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(fixture, cache_path)
    return fixture


# ---------------------------------------------------------------------------
# 4. Unified Forward + Exact Unseen-Repo Evaluation
# ---------------------------------------------------------------------------
def forward_hidden_flat(
    model: nn.Module,
    arch: str,
    x_np_2d: np.ndarray,
    eos_id: int,
    collect_moe: bool = False,
) -> torch.Tensor:
    B, T = x_np_2d.shape
    if arch == "inkling2":
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(x_np_2d, eos_id=eos_id)
        ids_flat = torch.from_numpy(x_np_2d.reshape(-1)).long()
        cu_t = torch.from_numpy(cu_np)
        return model.hidden(ids_flat, cu_t, max_seqlen=int(mx), collect_moe_counts=collect_moe)
    else:
        ids_2d = torch.from_numpy(x_np_2d).long()
        return model.hidden_2d(ids_2d).reshape(B * T, -1)


@torch.no_grad()
def eval_windows(
    model: nn.Module,
    arch: str,
    eos_id: int,
    win_t: np.ndarray,
    win_c: np.ndarray,
    tok_byte_lens: np.ndarray,
    return_arg_logprobs: bool = False,
) -> Tuple[Dict[str, float], Optional[torch.Tensor]]:
    was_train = model.training
    model.eval()
    total_nll_args = 0.0
    total_nll_synth = 0.0
    total_nll_copy = 0.0
    total_nll_tc = 0.0
    bytes_args = 0
    bytes_synth = 0
    bytes_copy = 0
    bytes_tc = 0
    arg_lp_chunks = []

    w_head_f32 = model.lm_head.weight.detach().float()
    bs = 64
    for i0 in range(0, len(win_t), bs):
        x_np = win_t[i0 : i0 + bs, :-1]
        y_np = win_t[i0 : i0 + bs, 1:]
        c_np = win_c[i0 : i0 + bs, 1:]

        # Mask targets immediately following <eos> (cross-session boundary)
        valid_mask = x_np != eos_id
        h_flat = forward_hidden_flat(model, arch, x_np, eos_id, collect_moe=False).float()
        logits = F.linear(h_flat, w_head_f32).view(x_np.shape[0], x_np.shape[1], -1)
        log_probs = F.log_softmax(logits, dim=-1)
        y_t = torch.from_numpy(y_np).long()
        tok_nll = -log_probs.gather(-1, y_t.unsqueeze(-1)).squeeze(-1).numpy()
        b_np = tok_byte_lens[y_np]

        m_synth = valid_mask & (c_np == 6) & (b_np > 0)
        m_copy = valid_mask & (c_np == 7) & (b_np > 0)
        m_args = m_synth | m_copy
        m_tc = valid_mask & ((c_np == 5) | m_args) & (b_np > 0)

        total_nll_synth += float(tok_nll[m_synth].sum())
        bytes_synth += int(b_np[m_synth].sum())
        total_nll_copy += float(tok_nll[m_copy].sum())
        bytes_copy += int(b_np[m_copy].sum())
        total_nll_args += float(tok_nll[m_args].sum())
        bytes_args += int(b_np[m_args].sum())
        total_nll_tc += float(tok_nll[m_tc].sum())
        bytes_tc += int(b_np[m_tc].sum())

        if return_arg_logprobs and m_args.any():
            arg_lp_chunks.append(log_probs[torch.from_numpy(m_args)].cpu())

    if was_train:
        model.train()
    metrics = {
        "bpb_tool_args": total_nll_args / max(1, bytes_args) / LN2,
        "bpb_args_synth": total_nll_synth / max(1, bytes_synth) / LN2,
        "bpb_args_copy": total_nll_copy / max(1, bytes_copy) / LN2,
        "bpb_tool_call": total_nll_tc / max(1, bytes_tc) / LN2,
        "bytes_args": bytes_args,
        "bytes_synth": bytes_synth,
        "bytes_copy": bytes_copy,
    }
    lp_cat = torch.cat(arg_lp_chunks, dim=0) if (return_arg_logprobs and arg_lp_chunks) else None
    return metrics, lp_cat


def eval_ensemble_from_arg_logprobs(
    lp_a: torch.Tensor,
    lp_b: torch.Tensor,
    eos_id: int,
    win_t: np.ndarray,
    win_c: np.ndarray,
    tok_byte_lens: np.ndarray,
    w_a: float = 0.5,
) -> Dict[str, float]:
    x_all = win_t[:, :-1]
    y_all = win_t[:, 1:]
    c_all = win_c[:, 1:]
    b_all = tok_byte_lens[y_all]
    valid_mask = x_all != eos_id
    m_synth = valid_mask & (c_all == 6) & (b_all > 0)
    m_copy = valid_mask & (c_all == 7) & (b_all > 0)
    m_args = m_synth | m_copy

    targets = torch.from_numpy(y_all[m_args]).long()
    is_synth = m_synth[m_args]
    is_copy = m_copy[m_args]
    b_args = b_all[m_args]

    log_mix = torch.logaddexp(lp_a + math.log(w_a), lp_b + math.log(1.0 - w_a))
    nll = -log_mix.gather(-1, targets.unsqueeze(-1)).squeeze(-1).numpy()
    return {
        "bpb_tool_args": float(nll.sum()) / max(1, int(b_args.sum())) / LN2,
        "bpb_args_synth": float(nll[is_synth].sum()) / max(1, int(b_args[is_synth].sum())) / LN2,
        "bpb_args_copy": float(nll[is_copy].sum()) / max(1, int(b_args[is_copy].sum())) / LN2,
    }


# ---------------------------------------------------------------------------
# 5. Paired Arm Runner (Exact GenericZeRO1MuonH + ToolCallMTPAdapter + SWA)
# ---------------------------------------------------------------------------
@dataclass
class ArmSpec:
    name: str
    arch: str  # "inkling2" or "qwen3_winner"
    moe_experts: int = 0
    dir_pmi_rank: int = 0
    conf_pen_beta: float = 0.0


def build_arm_model(
    arm: ArmSpec,
    fixture: dict,
    seed: int,
    d_model: int = 64,
    pmi_cache: Optional[dict] = None,
) -> Tuple[nn.Module, nn.Module, dict]:
    V = fixture["vocab_size"]
    eos_id = fixture["eos_id"]
    special_ids = fixture["special_ids"]
    torch.manual_seed(seed)

    if arm.arch == "inkling2":
        mcfg = dict(
            M.CONFIG,
            vocab=V,
            bos_id=fixture["bos_id"],
            eos_id=eos_id,
            eot_id=-1,
            seq_len=128,
            layers=6,  # 2 Prelude + 3 * 2 Core + 2 Coda = 10 logical visits (exact 5:1 SWA/Full)!
            hidden=d_model,
            inter=3 * d_model,  # 192
            heads=4,
            kv_heads=2,
            head_dim=16,
            loop_start=2,
            loop_end=4,
            loop_num_passes=3,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
            d_rel=16,
            rel_extent=48,
            sliding_window_size=48,
            sconv_kernel_size=4,
            moe_experts=arm.moe_experts,
            moe_top_k=2,
            moe_shared_inter=(3 * d_model) // 2,  # 96
            moe_expert_inter=(3 * d_model) // 4,  # 48 -> 96 + 2*48 = 192 exact iso-active & 16B-aligned!
            eval_num_passes=3,
        )
        model = M.Inkling2MoE(mcfg)
        model.reset_parameters(seed)
        pc = model.param_counts()
        info = {
            "phys_params": int(pc["total_params"]),
            "non_emb_params": int(pc["non_embed_params"]),
            "active_non_emb_params": int(pc["active_non_embed_params"]),
            "logical_active_non_emb": int(pc["logical_active_non_embed"]),
        }
    elif arm.arch == "qwen3_winner":
        model = ParallelQwen3Winner(
            vocab_size=V,
            d_model=d_model,
            n_layers=10,  # exact 10 logical visits matching Inkling-2 (2+3*2+2=10)!
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            intermediate=3 * d_model,  # 192 exact iso-active!
            swa_window=48,
            eos_id=eos_id,
            embed_gain=8.0,
        )
        model.reset_parameters(seed)
        n_phys = sum(p.numel() for p in model.parameters())
        n_emb = model.embed.weight.numel() + model.lm_head.weight.numel()
        info = {
            "phys_params": int(n_phys),
            "non_emb_params": int(n_phys - n_emb),
            "active_non_emb_params": int(n_phys - n_emb),
            "logical_active_non_emb": int(n_phys - n_emb),
        }
    else:
        raise ValueError(arm.arch)

    n_pmi_installed = 0
    if arm.dir_pmi_rank > 0:
        assert pmi_cache is not None
        n_pmi_installed = install_directed_pmi(
            model.embed.weight, model.lm_head.weight, pmi_cache[arm.dir_pmi_rank], special_ids
        )
    info["pmi_installed_tokens"] = int(n_pmi_installed)

    mtp = T_MOD.ToolCallMTPAdapter(d_model, eps=1e-6)
    mtp.init_weights(seed)
    return model, mtp, info


def run_single_arm(
    arm: ArmSpec,
    fixture: dict,
    seed: int,
    steps: int = 180,
    batch_size: int = 4,
    eval_every: int = 45,
    pmi_cache: Optional[dict] = None,
) -> Tuple[dict, torch.Tensor]:
    model, mtp, info = build_arm_model(arm, fixture, seed=seed, pmi_cache=pmi_cache)
    model.train()
    mtp.train()

    opt = Z.GenericZeRO1MuonH(
        model,
        rank=0,
        world=1,
        horizon_b2=True,
        mom_warm_steps=30,
        embed_wd=0.01,
    )
    mtp_opt = torch.optim.AdamW(mtp.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)

    base_scale = (512.0 / 64.0) ** 0.5
    peak_lr = 0.015 * base_scale
    peak_adam_lr = 0.006 * base_scale
    peak_mtp_lr = 0.0025 * base_scale

    cat_lut = torch.tensor([0.14, 0.05, 0.14, 0.14, 0.30, 1.00, 3.00, 1.80, 0.45], dtype=torch.float32)
    mtp_lut = torch.tensor([0.00, 0.00, 0.00, 0.00, 0.00, 0.50, 1.00, 1.00, 0.00], dtype=torch.float32)

    eos_id = fixture["eos_id"]
    train_t = fixture["train_t"]
    train_c = fixture["train_c"]
    hold_full_t = fixture["hold_t"]
    hold_full_c = fixture["hold_c"]
    tok_byte_lens = fixture["tok_byte_lens"]

    # Deterministic stratified unseen-repo & seen-repo eval subsets (single-batch bs=64 dispatch!)
    idx_final = np.linspace(0, len(hold_full_t) - 1, min(64, len(hold_full_t)), dtype=np.int64)
    idx_curve = np.linspace(0, len(hold_full_t) - 1, min(32, len(hold_full_t)), dtype=np.int64)
    idx_seen = np.linspace(0, len(train_t) - 1, min(32, len(train_t)), dtype=np.int64)
    hold_final_t, hold_final_c = hold_full_t[idx_final], hold_full_c[idx_final]
    hold_curve_t, hold_curve_c = hold_full_t[idx_curve], hold_full_c[idx_curve]
    seen_t, seen_c = train_t[idx_seen], train_c[idx_seen]

    # Paired RNG: identical batch sequence across all 5 arms for each seed!
    rng = np.random.default_rng(seed + 777)
    n_win = len(train_t)
    order = np.empty(0, dtype=np.int64)
    ptr = 0

    swa_start_step = int(round(steps * 0.72))
    has_moe = arm.arch == "inkling2" and arm.moe_experts > 0
    moe_max_last, moe_min_last = 1.0, 1.0

    curve = []
    train_wall = 0.0

    for step in range(1, steps + 1):
        batch_idx = []
        while len(batch_idx) < batch_size:
            if ptr >= len(order):
                order = rng.permutation(n_win)
                ptr = 0
            take = min(batch_size - len(batch_idx), len(order) - ptr)
            batch_idx.extend(order[ptr : ptr + take].tolist())
            ptr += take

        x_np = train_t[batch_idx, :-1]
        y_np = train_t[batch_idx, 1:]
        c_np = train_c[batch_idx, 1:]
        B_cur, T_cur = x_np.shape

        frac = step / steps
        if frac < 0.10:
            lr_mult = frac / 0.10
            mom_cd = 0.0
        elif frac < 0.72:
            lr_mult = 1.0
            mom_cd = 0.0
        else:
            u = min(1.0, (frac - 0.72) / 0.28)
            lr_mult = max(0.02, 1.0 - math.sqrt(u))
            mom_cd = u

        lr_cur = peak_lr * lr_mult
        adam_lr_cur = peak_adam_lr * lr_mult

        t_s0 = time.perf_counter()
        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=True)

        h_flat = forward_hidden_flat(model, arm.arch, x_np, eos_id, collect_moe=has_moe)
        w_head_req = opt.head_act.detach().float().requires_grad_(True)
        logits_flat = F.linear(h_flat.float(), w_head_req)

        y_flat = torch.from_numpy(y_np.reshape(-1)).long()
        c_flat = torch.from_numpy(c_np.reshape(-1)).long()
        valid_flat = torch.from_numpy((x_np != eos_id).reshape(-1))

        ce = F.cross_entropy(logits_flat, y_flat, reduction="none")
        if arm.conf_pen_beta > 0.0 and step < swa_start_step:
            beta_t = arm.conf_pen_beta * max(0.0, 1.0 - (step / max(1, swa_start_step)))
            if beta_t > 0.0:
                log_p = F.log_softmax(logits_flat, dim=-1)
                neg_ent = (log_p.exp() * log_p).sum(dim=-1)
                ce = ce + beta_t * neg_ent

        w_tok = cat_lut[c_flat] * valid_flat.float()
        main_loss = (ce * w_tok).sum() / w_tok.sum().clamp_min(1e-6)

        # Detached-head ToolCallMTP (+2 token offset, annealed to 0 at swa_start)
        mtp_loss = torch.zeros((), dtype=torch.float32)
        if step < swa_start_step:
            mtp_coef = 0.10 * max(0.0, 1.0 - step / max(1, swa_start_step))
            h_2d = h_flat.view(B_cur, T_cur, -1)[:, :-1].reshape(-1, h_flat.size(-1))
            y2_flat = torch.from_numpy(y_np[:, 1:].reshape(-1)).long()
            c2_flat = torch.from_numpy(c_np[:, 1:].reshape(-1)).long()
            v2_flat = torch.from_numpy(((x_np[:, :-1] != eos_id) & (x_np[:, 1:] != eos_id)).reshape(-1))
            w2 = mtp_lut[c2_flat] * v2_flat.float()
            sel = torch.nonzero(w2 > 0.0, as_tuple=False).squeeze(-1)
            if sel.numel() > 0:
                x1_flat = torch.from_numpy(x_np[:, 1:].reshape(-1)).long()
                e1_sel = model.embed(x1_flat.index_select(0, sel)).detach().to(h_2d.dtype)
                z2 = mtp.head2(h_2d.index_select(0, sel), e1_sel)
                l2 = F.linear(z2.float(), w_head_req.detach())
                ce2 = F.cross_entropy(l2, y2_flat.index_select(0, sel), reduction="none")
                w2_sel = w2.index_select(0, sel)
                mtp_loss = mtp_coef * (ce2 * w2_sel).sum() / w2_sel.sum().clamp_min(1e-6)

        total_loss = main_loss + mtp_loss
        total_loss.backward()

        assert w_head_req.grad is not None
        opt.step(lr_cur, adam_lr_cur, w_head_req.grad.detach().float(), [], mom_cd_frac=mom_cd, batch_mult=1.0)
        model.lm_head.weight.data.copy_(opt.head_act.to(model.lm_head.weight.dtype))

        if has_moe:
            gamma_cur = 0.002 if step < swa_start_step else 0.0
            moe_max_last, moe_min_last = model.update_router_biases(
                gamma=gamma_cur, max_bias=0.50, use_ddp=False, return_stats=(step == steps)
            )

        if step < swa_start_step and any(p.grad is not None for p in mtp.parameters()):
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
            for grp in mtp_opt.param_groups:
                grp["lr"] = peak_mtp_lr * lr_mult
            mtp_opt.step()

        if step >= swa_start_step:
            opt.update_swa("wide")

        train_wall += time.perf_counter() - t_s0

        if step % eval_every == 0 or step == steps:
            hold_m, _ = eval_windows(model, arm.arch, eos_id, hold_curve_t, hold_curve_c, tok_byte_lens)
            seen_m, _ = eval_windows(model, arm.arch, eos_id, seen_t, seen_c, tok_byte_lens)
            curve.append({
                "step": step,
                "tokens": int(step * B_cur * T_cur),
                "train_wall_s": round(train_wall, 3),
                "hold_bpb_tool_args": round(hold_m["bpb_tool_args"], 5),
                "hold_bpb_synth": round(hold_m["bpb_args_synth"], 5),
                "hold_bpb_copy": round(hold_m["bpb_args_copy"], 5),
                "seen_bpb_tool_args": round(seen_m["bpb_tool_args"], 5),
                "gen_gap_bpb": round(hold_m["bpb_tool_args"] - seen_m["bpb_tool_args"], 5),
            })

    # Final comparison on 256 unseen-repo windows: Raw vs Euclidean-SWA vs Frobenius-Sphere-SWA!
    opt.sync_fp32_to_model("raw", reproject_sphere=False)
    raw_hold, _ = eval_windows(model, arm.arch, eos_id, hold_final_t, hold_final_c, tok_byte_lens)

    opt.sync_fp32_to_model("wide", reproject_sphere=False)
    euc_swa_hold, _ = eval_windows(model, arm.arch, eos_id, hold_final_t, hold_final_c, tok_byte_lens)

    opt.sync_fp32_to_model("wide", reproject_sphere=True)
    sph_swa_hold, sph_arg_lp = eval_windows(
        model, arm.arch, eos_id, hold_final_t, hold_final_c, tok_byte_lens, return_arg_logprobs=True
    )
    sph_swa_seen, _ = eval_windows(model, arm.arch, eos_id, seen_t, seen_c, tok_byte_lens)

    assert sph_arg_lp is not None
    res = {
        "arm": arm.name,
        "seed": seed,
        "info": info,
        "steps": steps,
        "tokens": int(steps * batch_size * (train_t.shape[1] - 1)),
        "train_wall_s": round(train_wall, 3),
        "ms_per_step": round(1000.0 * train_wall / steps, 2),
        "raw_hold_bpb": round(raw_hold["bpb_tool_args"], 5),
        "euc_swa_hold_bpb": round(euc_swa_hold["bpb_tool_args"], 5),
        "sph_swa_hold_bpb": round(sph_swa_hold["bpb_tool_args"], 5),
        "sph_swa_synth_bpb": round(sph_swa_hold["bpb_args_synth"], 5),
        "sph_swa_copy_bpb": round(sph_swa_hold["bpb_args_copy"], 5),
        "sph_swa_tool_call_bpb": round(sph_swa_hold["bpb_tool_call"], 5),
        "sph_swa_seen_bpb": round(sph_swa_seen["bpb_tool_args"], 5),
        "sph_swa_gen_gap": round(sph_swa_hold["bpb_tool_args"] - sph_swa_seen["bpb_tool_args"], 5),
        "final_eval_args_bytes": int(sph_swa_hold["bytes_args"]),
        "final_eval_synth_bytes": int(sph_swa_hold["bytes_synth"]),
        "final_eval_copy_bytes": int(sph_swa_hold["bytes_copy"]),
        "moe_load_max_min": [round(float(moe_max_last), 3), round(float(moe_min_last), 3)],
        "curve": curve,
    }
    return res, sph_arg_lp, hold_final_t, hold_final_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/workspace/exp03b_a15m_cpu_study/fixture_v2048_t128.pt")
    ap.add_argument("--out", default="/workspace/exp03b_a15m_cpu_study/results.json")
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--arms_filter", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    fixture = build_or_load_fixture(args.cache)
    print(
        f"[fixture] V={fixture['vocab_size']} train_repos={fixture['n_train_repos']}({fixture['n_train_docs']} docs, "
        f"{len(fixture['train_t'])} wins) hold_repos={fixture['n_hold_repos']}({fixture['n_hold_docs']} docs, "
        f"{len(fixture['hold_t'])} wins, args_bytes={fixture['hold_args_bytes']}: synth={fixture['hold_synth_bytes']}, "
        f"copy={fixture['hold_copy_bytes']}) build_s={fixture['build_s']}s",
        flush=True,
    )

    arms = [
        ArmSpec("dense_inkling2", arch="inkling2", moe_experts=0, dir_pmi_rank=0, conf_pen_beta=0.0),
        ArmSpec("moe_inkling2", arch="inkling2", moe_experts=8, dir_pmi_rank=0, conf_pen_beta=0.0),
        ArmSpec("moe_inkling2_dirpmi", arch="inkling2", moe_experts=8, dir_pmi_rank=16, conf_pen_beta=0.0),
        ArmSpec("moe_inkling2_dirpmi_conf06", arch="inkling2", moe_experts=8, dir_pmi_rank=16, conf_pen_beta=0.06),
        ArmSpec("qwen3_5to1_winner", arch="qwen3_winner", moe_experts=0, dir_pmi_rank=16, conf_pen_beta=0.0),
    ]
    if args.arms_filter:
        allow = {s.strip() for s in args.arms_filter.split(",") if s.strip()}
        arms = [a for a in arms if a.name in allow]
    if args.smoke:
        seeds = [101]
        steps = 4
        eval_every = 4
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        steps = args.steps
        eval_every = args.eval_every

    all_runs = []
    ensembles = []

    for seed in seeds:
        t_pmi0 = time.perf_counter()
        pmi_16 = fit_directed_pmi_svd(
            fixture["train_t"],
            vocab_size=fixture["vocab_size"],
            rank=16,
            excluded_ids=fixture["special_ids"],
            seed=seed,
        )
        pmi_s = round(time.perf_counter() - t_pmi0, 3)
        print(f"\n=== Seed {seed} (Directed +1 PMI SVD rank=16 fit in {pmi_s}s) ===", flush=True)

        seed_lps: Dict[str, torch.Tensor] = {}
        seed_res: Dict[str, dict] = {}
        hold_ft = hold_fc = None
        arm_cache_dir = os.path.join(os.path.dirname(args.out), "_arm_cache")
        if not args.smoke:
            os.makedirs(arm_cache_dir, exist_ok=True)
        for arm in arms:
            ckpt_p = os.path.join(arm_cache_dir, f"s{seed}_{arm.name}_st{steps}.pt")
            if (not args.smoke) and os.path.isfile(ckpt_p):
                saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                res, arg_lp, hold_ft, hold_fc = saved["res"], saved["arg_lp"], saved["hold_ft"], saved["hold_fc"]
            else:
                res, arg_lp, hold_ft, hold_fc = run_single_arm(
                    arm,
                    fixture,
                    seed=seed,
                    steps=steps,
                    batch_size=args.batch,
                    eval_every=eval_every,
                    pmi_cache={16: pmi_16},
                )
                res["pmi_fit_s"] = pmi_s if arm.dir_pmi_rank > 0 else 0.0
                if not args.smoke:
                    torch.save({"res": res, "arg_lp": arg_lp, "hold_ft": hold_ft, "hold_fc": hold_fc}, ckpt_p)
            all_runs.append(res)
            seed_lps[arm.name] = arg_lp
            seed_res[arm.name] = res
            print(
                f"  [{arm.name:28s}] wall={res['train_wall_s']:5.1f}s ({res['ms_per_step']:5.1f}ms/st) "
                f"raw={res['raw_hold_bpb']:.5f} euc_swa={res['euc_swa_hold_bpb']:.5f} "
                f"sph_swa={res['sph_swa_hold_bpb']:.5f} (synth={res['sph_swa_synth_bpb']:.5f}, "
                f"copy={res['sph_swa_copy_bpb']:.5f}) seen={res['sph_swa_seen_bpb']:.5f} "
                f"moe={res['moe_load_max_min']}",
                flush=True,
            )

        assert hold_ft is not None and hold_fc is not None
        for ens_name, a_name, b_name in [
            ("k2_same_family_dense+moe_dirpmi", "dense_inkling2", "moe_inkling2_dirpmi"),
            ("k2_cross_family_moe_dirpmi+qwen3_winner", "moe_inkling2_dirpmi", "qwen3_5to1_winner"),
            ("k2_cross_family_moe_conf06+qwen3_winner", "moe_inkling2_dirpmi_conf06", "qwen3_5to1_winner"),
        ]:
            if a_name not in seed_lps or b_name not in seed_lps:
                continue
            em = eval_ensemble_from_arg_logprobs(
                seed_lps[a_name], seed_lps[b_name], fixture["eos_id"], hold_ft, hold_fc, fixture["tok_byte_lens"]
            )
            best_single = min(seed_res[a_name]["sph_swa_hold_bpb"], seed_res[b_name]["sph_swa_hold_bpb"])
            erow = {
                "ensemble": ens_name,
                "seed": seed,
                "member_a": a_name,
                "member_b": b_name,
                "bpb_tool_args": round(em["bpb_tool_args"], 5),
                "bpb_args_synth": round(em["bpb_args_synth"], 5),
                "bpb_args_copy": round(em["bpb_args_copy"], 5),
                "delta_vs_best_single": round(em["bpb_tool_args"] - best_single, 5),
            }
            ensembles.append(erow)
            print(
                f"  [{ens_name:40s}] bpb={erow['bpb_tool_args']:.5f} "
                f"(synth={erow['bpb_args_synth']:.5f}, copy={erow['bpb_args_copy']:.5f}) "
                f"delta_vs_best_single={erow['delta_vs_best_single']:+.5f}",
                flush=True,
            )

        summary = {
            "issue": "#e032d28",
            "fixture": {k: v for k, v in fixture.items() if not isinstance(v, np.ndarray)},
            "runs": all_runs,
            "ensembles": ensembles,
        }
        if not args.smoke:
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"[checkpoint] Saved {len(all_runs)} runs to {args.out}", flush=True)

    print(f"\nCompleted study ({len(all_runs)} runs, {len(ensembles)} ensembles) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
