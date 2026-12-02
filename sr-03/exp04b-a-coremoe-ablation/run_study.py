"""Pre-registered 2-Seed Repo-Disjoint Ablation on PassConditionedCoreMoE Inkling 2 Mini (Forum #ee81e4d).

Tests 4 matched pure-static causal LM arms (`seed in {101, 202}`) strictly on `/data/train` (zero held-out dev access):
  1. `ctrl`         : Stock PassConditionedCoreMoE Inkling 2 Mini
  2. `surf_emb`     : Compile-away disjoint morphological SurfaceEmbedding (`1/2 ID, 1/4 norm, 1/8 pfx3, 1/8 sfx3`),
                      folded algebraically into `embed.weight` post-SWA (`0` extra params, `0.00 ms` inference cost;
                      Bojanowski et al. 2017; sr-51/layout-surface@7269e05)
  3. `sconv_router` : Zero-init pass-indexed 3-lag document-isolated causal phrase filter `router_lag: [P, 3, E]`
                      on pre-sigmoid router logits (`48` FLOPs/tok, bitwise-identical Step-0 output;
                      Sieberling et al. 2026; Su 2025)
  4. `unnorm_sig`   : Unrenormalized sigmoid top-k expert gate `top_w = top_raw * (routed_scale / (0.5 * K))`
                      (`= 2.0 * top_raw` at `K=2`, exact Step-0 parity `top_w = [1, 1]`, preserving common-mode
                      router gradients and variable routed amplitude in `(0, 4)`; Liu et al. 2024 DeepSeek-V3)
  (+ combined arm automatically evaluated across both seeds iff >= 2 single-component arms independently beat `ctrl` on 2/2 seeds.)
"""
import argparse
import collections
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time

for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

EXP04_DIR = "/workspace/exp04"
if EXP04_DIR not in sys.path:
    sys.path.insert(0, EXP04_DIR)
for _p in (os.environ.get("NANOTB_ROOT"), "/task"):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import model as M04
import optim_zero1 as OZ04
import train as T04


# ------------------------------------------------ Compile-Away Disjoint Morphological SurfaceEmbedding
def build_surface_rows(pieces: list[bytes], canonical: np.ndarray, specials=()) -> tuple[torch.Tensor, dict]:
    """Builds `[V, 3]` representative row indices `(stem_norm, masked_pfx3, masked_sfx3)` over `CopyTikTok` pieces."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_alnum = 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            n_alnum += 1
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    stats = {
        "vocab_size": V,
        "n_alnum_pieces": n_alnum,
        "unique_norm": len(dictionaries[0]),
        "unique_pfx3": len(dictionaries[1]),
        "unique_sfx3": len(dictionaries[2]),
        "shared_norm_rows": int(np.sum(out[:, 0] != np.arange(V))),
        "shared_pfx3_rows": int(np.sum(out[:, 1] != np.arange(V))),
        "shared_sfx3_rows": int(np.sum(out[:, 2] != np.arange(V))),
    }
    return torch.from_numpy(out), stats


def surface_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    assert d % 8 == 0, f"hidden={d} must be divisible by 8 for SurfaceEmbedding"
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r = rows.index_select(0, ids)
    return torch.cat(
        [
            F.embedding(ids, weight[:, cuts[0]:cuts[1]]),
            F.embedding(r[:, 0], weight[:, cuts[1]:cuts[2]]),
            F.embedding(r[:, 1], weight[:, cuts[2]:cuts[3]]),
            F.embedding(r[:, 2], weight[:, cuts[3]:cuts[4]]),
        ],
        dim=-1,
    )


@torch.no_grad()
def fold_surface_weight_inplace(weight: torch.Tensor, rows: torch.Tensor):
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    src = weight.detach().clone()
    for j, (a, b) in enumerate(zip(cuts[1:-1], cuts[2:])):
        weight[:, a:b].copy_(src.index_select(0, rows[:, j])[:, a:b])


# ------------------------------------------------ Exact Native-FP32 CPU PassConditionedCoreMoE Inkling2Mini
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def softcap_swiglu(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gu.float().chunk(2, dim=-1)
    return (F.silu(torch.tanh(g / gate_cap) * gate_cap) * (torch.tanh(u / up_cap) * up_cap)).to(gu.dtype)


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.float(), w_proj.float()).view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def block_attn_res(blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    V = torch.stack([*blocks, partial], dim=0).float()  # [S, N, D]
    K = F.rms_norm(V, (V.shape[-1],), eps=eps)
    logits = torch.einsum("d, s n d -> s n", query.float(), K)
    return torch.einsum("s n, s n d -> n d", logits.softmax(dim=0), V)


def message_attn_res_all(blocks: list[torch.Tensor], final_partial: torch.Tensor, queries: torch.Tensor, eps: float):
    V = torch.stack([*blocks, final_partial], dim=0).float()
    K = F.rms_norm(V, (V.shape[-1],), eps=eps)
    logits = torch.einsum("l g d, s n d -> l g s n", queries.float(), K)
    return torch.einsum("l g s n, s n d -> l g n d", logits.softmax(dim=2), V)


class MessageGate(nn.Module):
    def __init__(self, hidden: int, rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.msg_norm = nn.Parameter(torch.ones(hidden))
        self.gate_a = nn.Linear(hidden, rank, bias=False)
        self.gate_b = nn.Linear(rank, hidden, bias=False)

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        normed_x = F.rms_norm(x.float(), (x.shape[-1],), eps=self.eps)
        gate = torch.sigmoid(self.gate_b(self.gate_a(normed_x)))
        normed_msg = F.rms_norm(message.float(), (message.shape[-1],), weight=self.msg_norm.float(), eps=self.eps)
        return x.float() + gate * normed_msg


class StudyCoreMoE(nn.Module):
    def __init__(self, c: dict, in_loop: bool):
        super().__init__()
        D = int(c["hidden"])
        self.hidden = D
        self.num_experts = int(c["moe_num_experts"])
        self.top_k = int(c["moe_top_k"])
        self.shared_inter = int(c["moe_shared_inter"])
        self.routed_inter = int(c["moe_routed_inter"])
        self.routed_scale = float(c["moe_routed_scale"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.active_inter = self.shared_inter + self.top_k * self.routed_inter
        self.n_router_passes = int(c["loop_num_passes"]) if (in_loop and c.get("moe_pass_router", True)) else 1
        self.unnorm_sigmoid = bool(c.get("moe_unnorm_sigmoid", False))

        self.w_shared_gate_up = nn.Parameter(torch.empty(2 * self.shared_inter, D))
        self.w_shared_down = nn.Parameter(torch.empty(D, self.shared_inter))
        self.w_routed_gate_up = nn.Parameter(torch.empty(self.num_experts, 2 * self.routed_inter, D))
        self.w_routed_down = nn.Parameter(torch.empty(self.num_experts, D, self.routed_inter))
        self.router_weight = nn.Parameter(torch.empty(self.n_router_passes, self.num_experts, D))
        if c.get("moe_sconv_router", False):
            self.router_lag = nn.Parameter(torch.zeros(self.n_router_passes, 3, self.num_experts))
        else:
            self.register_parameter("router_lag", None)

        self.register_buffer("expert_bias", torch.zeros(self.n_router_passes, self.num_experts, dtype=torch.float32))
        self.register_buffer("_expert_ids", torch.arange(self.num_experts, dtype=torch.int64), persistent=False)
        self._last_counts: list[torch.Tensor | None] = [None] * self.n_router_passes

    def reset_last_counts(self):
        for i in range(len(self._last_counts)):
            self._last_counts[i] = None

    def forward(self, mlp_in_f32, ln_w, pm_sconv_w, same1, same2, same3, pass_idx: int, eps: float):
        h = rms_norm(mlp_in_f32, ln_w, eps)
        N, D = h.shape
        E, K, I_e = self.num_experts, self.top_k, self.routed_inter

        gu_s = F.linear(h, self.w_shared_gate_up)
        act_s = softcap_swiglu(gu_s, self.gate_cap, self.up_cap)
        out_shared = F.linear(act_s, self.w_shared_down)
        if N == 0:
            return static_sconv(out_shared, pm_sconv_w, same1, same2, same3).float()

        p_idx = min(max(int(pass_idx), 0), self.n_router_passes - 1)
        rw = self.router_weight[p_idx]
        rb = self.expert_bias[p_idx]
        z_raw = F.linear(h.float(), rw.float())
        if self.router_lag is not None:
            rl = self.router_lag[p_idx].float()  # [3, E]
            z = z_raw
            if N > 1:
                z = z + F.pad(z_raw[:-1] * same1, (0, 0, 1, 0)) * rl[0]
            if N > 2:
                z = z + F.pad(z_raw[:-2] * same2, (0, 0, 2, 0)) * rl[1]
            if N > 3:
                z = z + F.pad(z_raw[:-3] * same3, (0, 0, 3, 0)) * rl[2]
        else:
            z = z_raw

        scores = torch.sigmoid(z)
        _, top_idx = torch.topk(scores + rb.unsqueeze(0), k=K, dim=-1)
        top_raw = scores.gather(1, top_idx)
        if self.unnorm_sigmoid:
            top_w = top_raw * (self.routed_scale / max(0.5, 0.5 * K))
        else:
            top_w = (top_raw / (top_raw.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scale

        if self.training and torch.is_grad_enabled():
            flat_idx = top_idx.reshape(-1)
            counts_i32 = (flat_idx.unsqueeze(-1) == self._expert_ids).sum(dim=0, dtype=torch.int32)
            self._last_counts[p_idx] = counts_i32.detach().to(torch.float32)

        out_routed = torch.zeros_like(out_shared)
        for e in range(E):
            tok_e, slot_e = torch.nonzero(top_idx == e, as_tuple=True)
            if tok_e.numel() == 0:
                continue
            h_e = h.index_select(0, tok_e)
            gu_e = F.linear(h_e, self.w_routed_gate_up[e])
            w_e = top_w[tok_e, slot_e].unsqueeze(-1)
            act_e = (softcap_swiglu(gu_e, self.gate_cap, self.up_cap).float() * w_e).to(h.dtype)
            out_e = F.linear(act_e, self.w_routed_down[e])
            out_routed.index_add_(0, tok_e, out_e)
        out = out_shared + out_routed
        return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_ATTN_GRID_CACHE: dict[tuple[int, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}


def fast_cpu_inkling_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    B: int,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Zero-gather strided-skew batched FP32 Inkling-2 attention (`<= 3e-6` fwd+bwd vs `M04.inkling_attn_ref`)."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    T = N // B
    KV = k.shape[1]
    gqa = H // KV
    scale = hd ** -0.5

    rl = F.linear(rel_states.float(), rel_proj_w.float()).view(B, T, H, rel_ext).permute(0, 2, 1, 3)
    eff_ext = min(T, rel_ext)
    rl_f = rl[..., :eff_ext].flip(-1)
    padded = F.pad(rl_f, (T - eff_ext, T))
    flat = padded.reshape(B, H, T * 2 * T)
    pos_bias = flat.as_strided(
        (B, H, T, T),
        (flat.stride(0), flat.stride(1), 2 * T - 1, 1),
        storage_offset=flat.storage_offset() + (T - 1),
    )

    qs = q.float().view(B, T, KV, gqa, hd).permute(0, 2, 3, 1, 4)
    ks = k.float().view(B, T, KV, 1, hd).permute(0, 2, 3, 4, 1)
    vs = v.float().view(B, T, KV, 1, hd).permute(0, 2, 3, 1, 4)
    scores = torch.matmul(qs, ks).view(B, H, T, T) * scale + pos_bias

    g_key = (T, int(window), bool(is_sliding))
    cached = _ATTN_GRID_CACHE.get(g_key)
    if cached is None:
        idx_t = torch.arange(T, dtype=torch.int32)
        dist = idx_t[:, None] - idx_t[None, :]
        base_inv = dist < 0
        if is_sliding:
            base_inv = base_inv | (dist >= window)
        cached = (idx_t[None, None, :], base_inv.unsqueeze(0))
        _ATTN_GRID_CACHE[g_key] = cached
    idx_11t, base_inv_1tt = cached

    row_base = (torch.arange(B, dtype=torch.int32) * T)[:, None]
    loc_ds = (doc_start.view(B, T) - row_base)[:, :, None]
    invalid = base_inv_1tt | (idx_11t < loc_ds)
    scores = scores.masked_fill(invalid.unsqueeze(1), float("-inf"))

    s_col = sinks.float().view(B, T, H).permute(0, 2, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs.view(B, KV, gqa, T, T), vs).permute(0, 3, 1, 2, 4).reshape(N, H, hd)
    return out.to(q.dtype)


class StudyBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        self.c = c
        self.layer_idx = layer_idx
        D = int(c["hidden"])
        H, KV, hd = int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"])
        K = int(c["sconv_kernel_size"])
        d_rel, rel_ext = int(c["d_rel"]), int(c["rel_extent"])
        self.eps = float(c["eps"])
        self.heads, self.kv_heads, self.head_dim, self.d_rel = H, KV, hd, d_rel
        self.rel_ext = rel_ext
        self.win = int(c["sliding_window_size"])
        full_layers = set(c.get("full_attn_layers", [li for li in range(c["layers"]) if (li + 1) % 6 == 0]))
        self.is_sliding = layer_idx not in full_layers
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.in_loop = (int(c["loop_start"]) <= layer_idx < int(c["loop_end"]))
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(K, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(K, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(K, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * K, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(K, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * K, bias=False)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)
        self.post_attn_sconv = nn.Parameter(torch.zeros(K, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(K, 1, D))

        moe_scope = c.get("moe_scope", "core")
        self.use_moe = (moe_scope == "all") or (moe_scope == "core" and self.in_loop)
        if self.use_moe:
            self.moe = StudyCoreMoE(c, in_loop=self.in_loop)
            self.gate_proj = self.up_proj = self.down_proj = None
        else:
            self.moe = None
            I = int(c["inter"])
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

        if self.in_loop:
            rank = int(c["loop_gate_rank"])
            self.q_msg_gate = MessageGate(D, rank, self.eps)
            self.k_msg_gate = MessageGate(D, rank, self.eps)
            self.v_msg_gate = MessageGate(D, rank, self.eps)
            self.mlp_msg_gate = MessageGate(D, rank, self.eps)

    def forward(self, block_residual, normed_blocks, messages, meta, pass_idx: int = 0):
        doc_start, _, log_scale, same1, same2, same3, batch_B = meta
        N = block_residual.shape[0]
        H, KV, hd, d_rel = self.heads, self.kv_heads, self.head_dim, self.d_rel
        dtype = block_residual.dtype

        if self.is_sliding:
            attn_in = (
                block_residual.float()
                if self.attn_res_query is None
                else M04._block_attn_res_impl(normed_blocks, block_residual, self.attn_res_query, self.eps)
            )
            if messages is not None:
                qm, km, vm, mm = messages
                q_in = rms_norm(self.q_msg_gate(attn_in, qm), self.input_layernorm, self.eps)
                k_in = rms_norm(self.k_msg_gate(attn_in, km), self.input_layernorm, self.eps)
                v_in = rms_norm(self.v_msg_gate(attn_in, vm), self.input_layernorm, self.eps)
            else:
                q_in = k_in = v_in = rms_norm(attn_in, self.input_layernorm, self.eps)
            q = M04.scaled_l2_clip(self.q_proj(q_in).view(N, H, hd), self.q_scale.view(H, hd), self.qk_clip)
            k_c = static_sconv(self.k_proj(k_in), self.k_sconv, same1, same2, same3).view(N, KV, hd)
            v_c = static_sconv(self.v_proj(v_in), self.v_sconv, same1, same2, same3).view(N, KV, hd)
            k = M04.l2_clip(k_c, self.qk_clip)
            v = unweighted_rms_norm(v_c, self.eps)
            sinks = self.sink_proj(q_in).float()
            rel_states = M04.scaled_l2_clip(
                self.rel_linear(q_in).view(N, H, d_rel), self.rel_scale.view(H, d_rel), self.rel_clip
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = block_residual.float()
            else:
                qh, kh, vh = M04._block_attn_res_impl(normed_blocks, block_residual, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm(qh, self.q_input_layernorm, self.eps)
            k_in = rms_norm(kh, self.k_input_layernorm, self.eps)
            v_in = rms_norm(vh, self.v_input_layernorm, self.eps)
            ls = log_scale[:, None, None]
            q = M04.scaled_l2_clip(self.q_proj(q_in).view(N, H, hd), self.q_scale.view(H, hd), self.qk_clip) * ls
            k_c = dynamic_sconv(
                self.k_proj(k_in), k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            v_c = dynamic_sconv(
                self.v_proj(v_in), v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            k = M04.l2_clip(k_c, self.qk_clip)
            v = unweighted_rms_norm(v_c, self.eps)
            sinks = self.sink_proj(q_in).float()
            rel_states = M04.scaled_l2_clip(
                self.rel_linear(q_in).view(N, H, d_rel), self.rel_scale.view(H, d_rel), self.rel_clip
            ) * ls

        attn_out = fast_cpu_inkling_attn(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            doc_start, batch_B, self.is_sliding, self.win, self.rel_ext,
        ).reshape(N, H * hd)
        gated = attn_out * torch.sigmoid(self.o_gate_proj(q_in))
        a_f32 = static_sconv(self.o_proj(gated), self.post_attn_sconv, same1, same2, same3).float()

        if self.is_block_boundary:
            normed_br = unweighted_rms_norm(block_residual, self.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = M04._block_attn_res_impl(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        if self.use_moe:
            m_f32 = self.moe(
                m_in, self.post_attention_layernorm, self.post_mlp_sconv, same1, same2, same3, pass_idx, self.eps
            )
        else:
            h_m = rms_norm(m_in, self.post_attention_layernorm, self.eps)
            gu = torch.cat([self.gate_proj(h_m), self.up_proj(h_m)], dim=-1)
            m_f32 = static_sconv(
                self.down_proj(softcap_swiglu(gu, self.gate_cap, self.up_cap)),
                self.post_mlp_sconv, same1, same2, same3,
            ).float()
        return (residual + m_f32).to(dtype), normed_br


class StudyInkling2Mini(nn.Module):
    def __init__(self, c: dict, surface_rows: torch.Tensor | None = None):
        super().__init__()
        self.c = dict(c)
        D = int(self.c["hidden"])
        num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([StudyBlock(self.c, i) for i in range(int(self.c["layers"]))])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False)
        if surface_rows is not None and bool(self.c.get("use_surface_embed", False)):
            self.register_buffer("surface_rows", surface_rows.to(torch.long), persistent=False)
        else:
            self.surface_rows = None
        self._surface_folded = False

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None and not self._surface_folded:
            return surface_embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    @torch.no_grad()
    def fold_surface_embedding(self):
        if self.surface_rows is not None and not self._surface_folded:
            fold_surface_weight_inplace(self.embed.weight, self.surface_rows)
            self._surface_folded = True

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.use_moe and blk.moe is not None:
                moe = blk.moe
                in_scale = 1.0 / math.sqrt(D)
                down_scale = 1.0 / math.sqrt(moe.active_inter)
                moe.w_shared_gate_up.copy_(tn(moe.w_shared_gate_up.shape) * in_scale)
                moe.w_shared_down.copy_(tn(moe.w_shared_down.shape) * down_scale)
                moe.w_routed_gate_up.copy_(tn(moe.w_routed_gate_up.shape) * in_scale)
                moe.w_routed_down.copy_(tn(moe.w_routed_down.shape) * down_scale)
                moe.router_weight.copy_(tn(moe.router_weight.shape) * (0.01 * in_scale))
                moe.expert_bias.zero_()
                if moe.router_lag is not None:
                    moe.router_lag.zero_()
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

    def moe_modules(self) -> list[StudyCoreMoE]:
        return [blk.moe for blk in self.layers if blk.use_moe and blk.moe is not None]

    def reset_moe_counts(self):
        for moe in self.moe_modules():
            moe.reset_last_counts()

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, batch_B: int = 1):
        n_passes = int(self.c["loop_num_passes"])
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = M04.build_doc_meta(
            cu_seqlens, ids.numel(), int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, int(batch_B))
        hidden_states = rms_norm(self.embed_tokens(ids), self.embed_norm, eps)
        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for pass_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = M04.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, pass_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = M04._block_attn_res_impl(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm(final_h, self.norm, eps)


# ------------------------------------------------ Repo-Disjoint `/data/train` Corpus & Per-Repo Unseen Scorer
def build_repo_disjoint_dataset(seed: int, n_train_repos: int = 48, n_eval_repos: int = 24, target_vocab: int = 8192):
    train_dir = "/data/train"
    assert os.path.isdir(train_dir) and "dev" not in train_dir
    tok_src_path = M04.resolve_tokenizer_path("/data/tokenizer.json", "/data")
    src_toks, src_offs = T04.load_source_tokens(train_dir)
    src_dec = T04.SourceDecoder(tok_src_path)

    rng = np.random.default_rng((seed, 20261201))
    perm = rng.permutation(len(src_offs))

    by_repo = collections.defaultdict(list)
    target_distinct = n_train_repos + n_eval_repos + 24
    for idx_raw in perm:
        idx = int(idx_raw)
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L < 512 or L > 8192:
            continue
        s, hb, he = src_dec.decode_body(src_toks, slo, shi)
        if not s:
            continue
        repo = T04._extract_repo_name_str(s)
        if not repo:
            continue
        asst_sp = assistant_spans(s)
        tc_sp = tool_call_spans(s, asst_sp)
        a_spans = tool_args_spans(s, tc_sp)
        a_bytes = span_bytes(s, a_spans)
        if a_bytes < 64:
            continue
        if len(by_repo[repo]) < 2:
            by_repo[repo].append((idx, s, hb, he, a_bytes))
        if len(by_repo) >= target_distinct and sum(len(v) >= 2 for v in by_repo.values()) >= n_train_repos:
            break

    all_repos = sorted(by_repo.keys())
    rng.shuffle(all_repos)
    multi_repos = [r for r in all_repos if len(by_repo[r]) >= 2]
    single_or_rest = [r for r in all_repos if r not in set(multi_repos[:n_train_repos])]
    train_repos = multi_repos[:n_train_repos]
    if len(train_repos) < n_train_repos:
        need = n_train_repos - len(train_repos)
        train_repos.extend(single_or_rest[:need])
        single_or_rest = single_or_rest[need:]
    eval_repos = single_or_rest[:n_eval_repos]

    assert len(set(train_repos) & set(eval_repos)) == 0, "Repo overlap detected!"
    assert len(eval_repos) == n_eval_repos, f"Expected {n_eval_repos} eval repos, got {len(eval_repos)}"

    train_docs_raw = [doc for r in train_repos for doc in by_repo[r]]
    eval_docs_raw = [by_repo[r][0] + (r,) for r in eval_repos]

    # Fit CopyTikTok STRICTLY on training split texts (`exclude_src_set` = everything outside `train_src_indices`)
    train_src_set = {doc[0] for doc in train_docs_raw}
    excl_set = set(range(len(src_offs))) - train_src_set
    ctok = T04.fit_copy_tokenizer(
        src_toks,
        src_offs,
        src_dec,
        target_vocab=target_vocab,
        fit_docs=len(train_docs_raw),
        seed=seed,
        exclude_src_set=excl_set,
        slice_toks=4096,
        max_mb=16.0,
        tc_frac=0.12,
    )
    tagger = T04.ToolArgsTokenTagger(ctok)
    phi_arr, _, canon_lut, conj_stats = M04.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
    surf_rows, surf_stats = build_surface_rows(ctok.pb, canon_lut, ctok.special_tokens.values())

    # Encode & tag training sessions
    tok_parts, cat_parts, offs_list = [], [], []
    cur = 0
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    for _, s, hb, he, _ in train_docs_raw:
        ids_body = ctok.encode_native(s)
        arr = []
        if hb:
            arr.append(bos_id)
        arr.extend(int(x) for x in ids_body)
        if he:
            arr.append(eos_id)
        arr_np = np.asarray(arr, dtype=np.uint16)
        ids_no_eos = np.asarray(arr[:len(arr) - int(he)], dtype=np.int64)
        c_arr = tagger.tag_session_slice(ids_no_eos, 0, len(arr))
        tok_parts.append(arr_np)
        cat_parts.append(c_arr)
        offs_list.append((cur, cur + len(arr_np)))
        cur += len(arr_np)

    toks = np.concatenate(tok_parts)
    cats = np.concatenate(cat_parts)
    offs = np.asarray(offs_list, dtype=np.int64)

    return {
        "ctok": ctok,
        "tagger": tagger,
        "phi_arr": phi_arr,
        "canon_lut": canon_lut,
        "conj_stats": conj_stats,
        "surf_rows": surf_rows,
        "surf_stats": surf_stats,
        "toks": toks,
        "cats": cats,
        "offs": offs,
        "n_train_repos": len(train_repos),
        "n_train_docs": len(train_docs_raw),
        "n_eval_repos": len(eval_repos),
        "eval_docs_raw": eval_docs_raw,
    }


def build_eval_repo_windows(ctok, tagger, eval_docs_raw, seq_len: int, max_wins_per_repo: int = 2):
    """Builds exact official-scorer windows + category masks (`synth` cat=6 vs `copy` cat=7) for 24 unseen repos."""
    S = max(1, seq_len // 2)
    repo_items = []
    total_arg_bytes = 0
    for r_i, (_, text, _, _, _, repo_name) in enumerate(eval_docs_raw):
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        ids_list = ctok.encode(text)
        offs_list = ctok.token_offsets(text)
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        cats_doc = tagger.tag_session_slice(np.asarray(ids_list, dtype=np.int64), 0, len(ids_list))
        tok_bytes = np.array([ctok.pb_lens[int(t)] for t in ids_list], dtype=np.int64)

        cand_wins = []
        n_tok = len(ids_list)
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            w_ids = ids_list[lo:hi]
            w_mask = a_mask[lo:hi]
            w_cats = cats_doc[lo:hi]
            w_tbytes = tok_bytes[lo + sf:hi]
            if len(w_ids) > sf and bool(w_mask[sf:].any()):
                m_tail = np.asarray(w_mask[sf:], dtype=bool)
                c_tail = np.asarray(w_cats[sf:], dtype=np.uint8)
                wb_tot = int(w_tbytes[m_tail].sum())
                wb_syn = int(w_tbytes[m_tail & (c_tail == 6)].sum())
                wb_cpy = max(0, wb_tot - wb_syn)
                if wb_tot > 0:
                    cand_wins.append((
                        wb_tot,
                        wb_syn,
                        wb_cpy,
                        (np.asarray(w_ids, dtype=np.int64), int(sf), m_tail, c_tail),
                    ))
            if hi == n_tok:
                break
            prev = hi
            lo += S

        if len(cand_wins) > max_wins_per_repo:
            # Deterministic top-`max_wins_per_repo` windows by `<tool_args>` byte coverage, in chronological order
            top_k_idx = sorted(
                sorted(range(len(cand_wins)), key=lambda k_i: (-cand_wins[k_i][0], k_i))[:max_wins_per_repo]
            )
            cand_wins = [cand_wins[k_i] for k_i in top_k_idx]

        r_arg_bytes = sum(x[0] for x in cand_wins)
        synth_bytes = sum(x[1] for x in cand_wins)
        copy_bytes = sum(x[2] for x in cand_wins)
        wins = [x[3] for x in cand_wins]
        if r_arg_bytes <= 0:
            continue
        total_arg_bytes += int(r_arg_bytes)
        repo_items.append({
            "repo_idx": len(repo_items),
            "repo": repo_name,
            "arg_bytes": int(r_arg_bytes),
            "synth_bytes": max(1, int(synth_bytes)),
            "copy_bytes": max(1, int(copy_bytes)),
            "windows": wins,
        })
    return repo_items, total_arg_bytes


@torch.no_grad()
def evaluate_unseen_repos(model: StudyInkling2Mini, repo_items: list, total_arg_bytes: int, eval_batch_size: int = 8):
    was_training = model.training
    model.eval()
    eos_id = int(model.c["eos_id"])
    seq_len = int(model.c["seq_len"])
    ln2 = math.log(2.0)
    W = model.lm_head.weight.detach().float()

    per_repo_bits = np.zeros(len(repo_items), dtype=np.float64)
    per_repo_bytes = np.zeros(len(repo_items), dtype=np.float64)
    synth_bits_tot = 0.0
    synth_bytes_tot = 0
    copy_bits_tot = 0.0
    copy_bytes_tot = 0

    flat_wins = []
    for r_i, item in enumerate(repo_items):
        per_repo_bytes[r_i] = float(item["arg_bytes"])
        synth_bytes_tot += int(item["synth_bytes"])
        copy_bytes_tot += int(item["copy_bytes"])
        for w_ids_np, sf, sel_mask_np, sel_cats_np in item["windows"]:
            sel_rel_np = np.flatnonzero(sel_mask_np)
            if len(sel_rel_np) > 0:
                flat_wins.append((r_i, w_ids_np, int(sf), sel_rel_np, sel_cats_np))

    for b0 in range(0, len(flat_wins), eval_batch_size):
        chunk = flat_wins[b0:b0 + eval_batch_size]
        B_cur = len(chunk)
        ids_mat = np.full((B_cur, seq_len), eos_id, dtype=np.int64)
        for j, (_, w_ids_np, _, _, _) in enumerate(chunk):
            ids_mat[j, :len(w_ids_np)] = w_ids_np
        ids_2d = torch.from_numpy(ids_mat)
        cu, mx = M04.doc_boundaries(ids_2d, eos_id=eos_id)
        h_all = model.hidden(ids_2d.reshape(-1), cu, mx, batch_B=B_cur).view(B_cur, seq_len, -1)

        pred_list, tgt_list, meta_slices = [], [], []
        cur_off = 0
        for j, (r_i, w_ids_np, sf, sel_rel_np, sel_cats_np) in enumerate(chunk):
            sel_rel = torch.from_numpy(sel_rel_np).to(dtype=torch.long)
            pred_list.append(h_all[j].index_select(0, sel_rel + (sf - 1)))
            tgt_list.append(ids_2d[j].index_select(0, sel_rel + sf))
            n_sel = len(sel_rel_np)
            meta_slices.append((r_i, cur_off, cur_off + n_sel, sel_cats_np[sel_rel_np]))
            cur_off += n_sel

        if cur_off > 0:
            logits_cat = F.linear(torch.cat(pred_list, dim=0).float(), W)
            tgt_cat = torch.cat(tgt_list, dim=0)
            bits_cat = (F.cross_entropy(logits_cat, tgt_cat, reduction="none").double() / ln2).cpu().numpy()
            for r_i, s0, s1, cats_sel in meta_slices:
                b_seg = bits_cat[s0:s1]
                per_repo_bits[r_i] += float(b_seg.sum())
                is_synth = (cats_sel == 6)
                synth_bits_tot += float(b_seg[is_synth].sum())
                copy_bits_tot += float(b_seg[~is_synth].sum())

    if was_training:
        model.train()

    bpb_total = float(per_repo_bits.sum() / max(1.0, float(total_arg_bytes)))
    per_repo_bpb = per_repo_bits / np.maximum(per_repo_bytes, 1.0)
    return {
        "bpb": bpb_total,
        "bpb_synth": float(synth_bits_tot / max(1, synth_bytes_tot)),
        "bpb_copy": float(copy_bits_tot / max(1, copy_bytes_tot)),
        "per_repo_bits": per_repo_bits,
        "per_repo_bytes": per_repo_bytes,
        "per_repo_bpb": per_repo_bpb,
    }


@torch.no_grad()
def verify_causality_and_statelessness(model: StudyInkling2Mini, ids_sample: np.ndarray) -> dict:
    model.eval()
    eos_id = int(model.c["eos_id"])
    W = model.lm_head.weight.detach().float()

    def _logits(ids_2d: torch.Tensor) -> torch.Tensor:
        cu, mx = M04.doc_boundaries(ids_2d, eos_id=eos_id)
        h = model.hidden(ids_2d.reshape(-1), cu, mx)
        return F.linear(h.float(), W).view(ids_2d.shape[0], ids_2d.shape[1], -1)

    x = torch.from_numpy(ids_sample[:128]).to(dtype=torch.long).unsqueeze(0)
    y1 = _logits(x)
    # Perturb second half to test strict prefix causality
    x_pert = x.clone()
    p_cut = 64
    x_pert[0, p_cut:] = (x_pert[0, p_cut:] + 17) % int(model.c["vocab"] - 16)
    y_pert = _logits(x_pert)
    causal_diff = float((y1[:, :p_cut] - y_pert[:, :p_cut]).abs().max().item())

    # Interleave unrelated call then re-evaluate `x` to test statelessness
    _ = _logits(x_pert)
    y2 = _logits(x)
    stateless_diff = float((y1 - y2).abs().max().item())
    return {"causal_check": causal_diff, "stateless_check": stateless_diff}


def prebuild_paired_batches(ds: dict, seed: int, steps: int, seq_len: int, batch_size: int):
    """Builds deterministic `(ids, cu, mx, tgt, cat_tgt, valid)` batches shared identically across all arms."""
    toks, cats, offs = ds["toks"], ds["cats"], ds["offs"]
    bos_id, eos_id = int(ds["ctok"].bos_id), int(ds["ctok"].eos_id)
    n_docs = len(offs)
    sess_hashes = np.array(
        [
            int.from_bytes(hashlib.blake2b(toks[int(a):min(int(b), int(a) + 512)].tobytes(), digest_size=8).digest(), "little")
            for a, b in offs
        ],
        dtype=np.uint64,
    )

    batches = []
    ep = 0
    while len(batches) < steps:
        bins = T04.build_eval_aligned_bins(
            offs, seq_len, np.arange(n_docs, dtype=np.int64),
            one_win_per_sess=True, sess_hashes=sess_hashes, ctx_warmup=64, epoch=ep,
        )
        rng = np.random.default_rng((seed, 99991, ep))
        perm = rng.permutation(len(bins))
        for b0 in range(0, len(perm) - batch_size + 1, batch_size):
            ids_2d = np.empty((batch_size, seq_len), dtype=np.int64)
            cats_2d = np.empty((batch_size, seq_len), dtype=np.uint8)
            elig_2d = np.empty((batch_size, seq_len), dtype=bool)
            for j in range(batch_size):
                b_idx = int(perm[b0 + j])
                i1, c1, e1 = T04.assemble_and_tag_bin_fast(
                    toks, cats, bins[b_idx], seq_len, bos_id, eos_id, orphan_damp=True, orphan_prefix=512
                )
                ids_2d[j], cats_2d[j], elig_2d[j] = i1, c1, e1
            tgt_flat, cat_flat, val_flat = T04.build_dense_targets(ids_2d, cats_2d, elig_2d, eos_id)
            cu_np, mx, _, _ = M04.doc_boundaries_and_pos_np(ids_2d, eos_id=eos_id)
            batches.append((
                torch.from_numpy(ids_2d.reshape(-1)),
                torch.from_numpy(cu_np),
                int(mx),
                torch.from_numpy(tgt_flat),
                torch.from_numpy(cat_flat),
                torch.from_numpy(val_flat),
            ))
            if len(batches) >= steps:
                break
        ep += 1
    return batches


def run_arm(
    arm_name: str,
    arm_flags: dict,
    ds: dict,
    batches: list,
    repo_items: list,
    total_arg_bytes: int,
    seed: int,
    steps: int,
    seq_len: int,
    curve_steps: tuple[int, ...],
):
    ctok = ds["ctok"]
    mcfg = dict(
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=64,
        inter=192,
        layers=6,
        heads=4,
        kv_heads=2,
        head_dim=16,
        sliding_window_size=min(256, max(64, seq_len // 4)),
        full_attn_layers=[3, 5],  # 1 core full layer (3 visits) + 1 coda full layer (1 visit) -> 4/10 full visits
        d_rel=8,
        rel_extent=min(256, max(64, seq_len // 4)),
        log_scaling_n_floor=max(128, seq_len // 2),
        log_scaling_alpha=0.1,
        qk_l2_clip_threshold=2.0 * math.sqrt(16.0),
        rel_l2_clip_threshold=2.0 * math.sqrt(8.0),
        sconv_kernel_size=4,
        sconv_init_std=0.02,
        n_layers_per_attn_res_block=2,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        loop_start=2,
        loop_end=4,
        loop_num_passes=3,
        loop_gate_rank=16,
        moe_scope="core",
        moe_num_experts=8,
        moe_top_k=2,
        moe_shared_inter=64,
        moe_routed_inter=48,
        moe_routed_scale=2.0,
        moe_pass_router=True,
        use_surface_embed=bool(arm_flags.get("use_surface_embed", False)),
        moe_sconv_router=bool(arm_flags.get("moe_sconv_router", False)),
        moe_unnorm_sigmoid=bool(arm_flags.get("moe_unnorm_sigmoid", False)),
        eps=1e-6,
        seq_len=seq_len,
    )

    torch.manual_seed(seed)
    model = StudyInkling2Mini(mcfg, surface_rows=ds["surf_rows"])
    model.init_weights(seed)
    model.train()

    opt = OZ04.ShardedSplitMuonH(
        model,
        rank=0,
        world=1,
        horizon_b2=True,
        mom_warm_steps=30,
        routed_lr_mult=0.85,
        router_lr_scale=0.05,
        router_wd=0.01,
    )
    mtp_mod = T04.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"])
    mtp_mod.init_weights(seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
    mtp_cap = 256

    phi_lut = torch.from_numpy(ds["phi_arr"]).to(dtype=torch.long)
    has_conj = bool(np.any(ds["phi_arr"] >= 0))

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42, 0.0], dtype=torch.float32)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.42], dtype=torch.float32)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool)

    base_scale = (512.0 / mcfg["hidden"]) ** 0.5 * 0.92
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    gW_buf = torch.zeros_like(model.lm_head.weight, dtype=torch.float32)

    curve = {}
    step0_loss = None
    eval_in_loop_s = 0.0
    t0 = time.perf_counter()

    for step_idx in range(1, steps + 1):
        ids, cu, mx, tgt, cat_tgt, valid = batches[step_idx - 1]
        t_frac = (step_idx - 0.5) / float(max(1, steps))
        lr_cur, af_cur, mom_cd_cur = T04.clock_wsd_schedule(
            step=step_idx,
            t_frac=t_frac,
            peak_lr=peak_lr,
            warmup_steps=12,
            wsd_decay=0.66,
            min_lr_frac=0.015,
            anneal_start=0.68,
            anneal_min=0.15,
            mom_cooldown=True,
        )
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

        p_cal = min(1.0, max(0.0, (t_frac - 0.65) / 0.35))
        w6_cur = (1.0 - p_cal) * 1.24 + p_cal * 1.00
        w7_cur = (1.0 - p_cal) * 0.96 + p_cal * 1.00
        aux_scale = 0.0 if t_frac >= 0.65 else (1.0 if t_frac <= 0.20 else 1.0 - (t_frac - 0.20) / 0.45)
        beta_conj = (0.10 * aux_scale) if has_conj else 0.0
        lam2 = 0.12 * aux_scale
        lam3 = 0.06 * aux_scale

        vf = valid.float()
        cat_idx = cat_tgt.long()
        w_lut = af_cur * (w_dead_lut + w_ctx_lut + w_src_lut) + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        w_tot = w_lut.index_select(0, cat_idx) * vf
        w_denom = w_tot.sum().clamp(min=1e-8)

        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=True)
        model.reset_moe_counts()

        h = model.hidden(ids, cu, mx, batch_B=max(1, ids.numel() // seq_len))
        head_w = opt.head_act.detach().requires_grad_(True)
        logits = F.linear(h, head_w)
        ce_main = F.cross_entropy(logits, tgt, reduction="none")
        if beta_conj > 0.0:
            raw_phi = phi_lut.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid & (raw_phi >= 0)
            safe_phi = torch.where(use_conj, raw_phi, tgt)
            # Exact algebraic identity: (1-b)*CE(z,y) + b*CE(z,phi) == CE(z,y) + b*(z[y] - z[phi])
            z_tgt = logits.gather(1, tgt.unsqueeze(1)).squeeze(1)
            z_phi = logits.gather(1, safe_phi.unsqueeze(1)).squeeze(1)
            ce_main = ce_main + torch.where(use_conj, beta_conj * (z_tgt - z_phi), torch.zeros_like(ce_main))
        loss_main = (ce_main * w_tot).sum() / w_denom
        if step_idx == 1:
            step0_loss = float(loss_main.detach().item())

        total_loss = loss_main
        if lam2 > 0.0 or lam3 > 0.0:
            W_det = opt.head_act.detach()
            N_loc = valid.shape[0]
            if lam2 > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.float()
                w2_sel, idx2 = torch.topk(w2_cand, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False)
                e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                z2 = mtp_mod.head2(h.index_select(0, idx2), e1_2)
                logits2 = 8.0 * torch.tanh(F.linear(z2, W_det) / 8.0)
                loss2 = (F.cross_entropy(logits2, tgt.index_select(0, idx2 + 1), reduction="none") * w2_sel).sum() / w2_sel.sum().clamp(min=1.0)
                total_loss = total_loss + lam2 * loss2
            if lam3 > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.float()
                w3_sel, idx3 = torch.topk(w3_cand, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False)
                e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                z3 = mtp_mod.head3(h.index_select(0, idx3), e1_3, e2_3)
                logits3 = 8.0 * torch.tanh(F.linear(z3, W_det) / 8.0)
                loss3 = (F.cross_entropy(logits3, tgt.index_select(0, idx3 + 2), reduction="none") * w3_sel).sum() / w3_sel.sum().clamp(min=1.0)
                total_loss = total_loss + lam3 * loss3

        total_loss.backward()
        gW_buf.copy_(head_w.grad.detach())
        opt.step(lr_cur, adam_lr_cur, gW_buf, [], mom_cd_frac=mom_cd_cur, batch_mult=1.0)

        if t_frac < 0.85:
            OZ04.update_moe_expert_biases(model, gamma_sign=0.003, gamma_prop=0.036)

        if lam2 > 0.0 or lam3 > 0.0:
            torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
            for grp in mtp_opt.param_groups:
                grp["lr"] = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
            mtp_opt.step()

        if t_frac >= 0.80 and (step_idx % 4 == 0 or step_idx == steps):
            opt.accumulate_swa()

        if step_idx in curve_steps and step_idx < steps:
            t_ev0 = time.perf_counter()
            opt.sync_candidate_to_model("final")
            ev_mid = evaluate_unseen_repos(model, repo_items, total_arg_bytes)
            curve[str(step_idx)] = round(ev_mid["bpb"], 6)
            opt.restore_training_weights()
            model.train()
            eval_in_loop_s += time.perf_counter() - t_ev0

    train_s = max(0.0, (time.perf_counter() - t0) - eval_in_loop_s)
    ms_per_step = 1000.0 * train_s / max(1, steps)

    # Final evaluation (`final` and `sphere_swa`) + exact algebraic SurfaceEmbedding fold verification
    opt.sync_candidate_to_model("final")
    ev_final = evaluate_unseen_repos(model, repo_items, total_arg_bytes)
    curve[str(steps)] = round(ev_final["bpb"], 6)

    opt.sync_candidate_to_model("sphere_swa")
    ev_swa = evaluate_unseen_repos(model, repo_items, total_arg_bytes)

    # Restore best of (`final`, `sphere_swa`) and verify exact algebraic fold + causality + statelessness
    best_mode = "sphere_swa" if ev_swa["bpb"] < ev_final["bpb"] - 1e-6 else "final"
    opt.sync_candidate_to_model(best_mode)
    fold_max_diff = 0.0
    if model.surface_rows is not None:
        sample_ids = torch.arange(min(2048, ctok.vocab_size), dtype=torch.long)
        pre_fold_emb = model.embed_tokens(sample_ids).detach().clone()
        model.fold_surface_embedding()
        post_fold_emb = model.embed(sample_ids).detach()
        fold_max_diff = float((pre_fold_emb - post_fold_emb).abs().max().item())

    checks = verify_causality_and_statelessness(model, repo_items[0]["windows"][0][0])

    # Inspect router diagnostics (`router_lag` magnitudes, bias std)
    rl_stats = None
    if arm_flags.get("moe_sconv_router", False):
        rls = torch.stack([m.router_lag.detach().float() for m in model.moe_modules()], dim=0)  # [L_moe, P, 3, E]
        rl_stats = {
            "abs_mean_by_lag": [round(float(rls[:, :, k].abs().mean().item()), 5) for k in range(3)],
            "abs_max": round(float(rls.abs().max().item()), 5),
            "pass_rms": [round(float(rls[:, p].pow(2).mean().sqrt().item()), 5) for p in range(rls.shape[1])],
        }

    return {
        "arm": arm_name,
        "seed": seed,
        "steps": steps,
        "step0_loss": round(step0_loss, 6),
        "ms_per_step": round(ms_per_step, 2),
        "train_s": round(train_s, 2),
        "curve_final_bpb": curve,
        "final": {
            "bpb": round(ev_final["bpb"], 6),
            "bpb_synth": round(ev_final["bpb_synth"], 6),
            "bpb_copy": round(ev_final["bpb_copy"], 6),
            "per_repo_bits": ev_final["per_repo_bits"].tolist(),
            "per_repo_bytes": ev_final["per_repo_bytes"].tolist(),
            "per_repo_bpb": ev_final["per_repo_bpb"].tolist(),
        },
        "sphere_swa": {
            "bpb": round(ev_swa["bpb"], 6),
            "bpb_synth": round(ev_swa["bpb_synth"], 6),
            "bpb_copy": round(ev_swa["bpb_copy"], 6),
            "per_repo_bits": ev_swa["per_repo_bits"].tolist(),
            "per_repo_bytes": ev_swa["per_repo_bytes"].tolist(),
            "per_repo_bpb": ev_swa["per_repo_bpb"].tolist(),
        },
        "chosen_mode": best_mode,
        "fold_max_diff": fold_max_diff,
        "causal_check": checks["causal_check"],
        "stateless_check": checks["stateless_check"],
        "router_lag_stats": rl_stats,
    }


def paired_repo_bootstrap(arm_res: dict, ctrl_res: dict, mode: str = "final", n_boot: int = 10000, seed: int = 777):
    """Paired cluster bootstrap over the 24 unseen repositories (ratio-of-sums exact byte-weighted BPB delta)."""
    a_bits = np.asarray(arm_res[mode]["per_repo_bits"], dtype=np.float64)
    c_bits = np.asarray(ctrl_res[mode]["per_repo_bits"], dtype=np.float64)
    r_bytes = np.asarray(ctrl_res[mode]["per_repo_bytes"], dtype=np.float64)
    a_repo_bpb = np.asarray(arm_res[mode]["per_repo_bpb"], dtype=np.float64)
    c_repo_bpb = np.asarray(ctrl_res[mode]["per_repo_bpb"], dtype=np.float64)

    n_repos = len(r_bytes)
    wins = int(np.sum(a_repo_bpb < c_repo_bpb - 1e-12))
    point_delta = float((a_bits.sum() - c_bits.sum()) / r_bytes.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_repos, size=(n_boot, n_repos))
    d_bits = (a_bits - c_bits)[idx].sum(axis=1)
    tot_b = r_bytes[idx].sum(axis=1)
    boot_deltas = d_bits / np.maximum(tot_b, 1.0)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    p_win = float(np.mean(boot_deltas < 0.0))
    return {
        "delta_bpb": round(point_delta, 6),
        "repo_wins": f"{wins}/{n_repos}",
        "wins_int": wins,
        "n_repos": n_repos,
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "boot_p_better": round(p_win, 4),
    }


_FORK_DATASETS = {}


def _worker_run_arm(task):
    sd, arm_name, arm_flags, steps, seq_len, curve_steps, cache_dir = task
    torch.set_num_threads(1)
    cache_path = os.path.join(cache_dir, f"seed{sd}_{arm_name}_s{steps}_l{seq_len}.json")
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        return sd, arm_name, res
    ds, repo_items, total_arg_bytes, batches = _FORK_DATASETS[sd]
    res = run_arm(
        arm_name, arm_flags, ds, batches, repo_items, total_arg_bytes,
        seed=sd, steps=steps, seq_len=seq_len, curve_steps=curve_steps,
    )
    os.makedirs(cache_dir, exist_ok=True)
    tmp_path = f"{cache_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp_path, cache_path)
    return sd, arm_name, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--steps", type=int, default=90)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache_dir", type=str, default="/workspace/ablation_ee81e4d/cache")
    ap.add_argument("--out", type=str, default="/workspace/ablation_ee81e4d/results.json")
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    curve_steps = tuple(sorted({max(1, args.steps // 2), args.steps}))

    base_arms = [
        ("ctrl", dict(use_surface_embed=False, moe_sconv_router=False, moe_unnorm_sigmoid=False)),
        ("surf_emb", dict(use_surface_embed=True, moe_sconv_router=False, moe_unnorm_sigmoid=False)),
        ("sconv_router", dict(use_surface_embed=False, moe_sconv_router=True, moe_unnorm_sigmoid=False)),
        ("unnorm_sig", dict(use_surface_embed=False, moe_sconv_router=False, moe_unnorm_sigmoid=True)),
    ]

    datasets_by_seed = {}
    all_runs = {name: {} for name, _ in base_arms}
    ds_meta = {}

    for sd in seeds:
        t_ds0 = time.perf_counter()
        ds = build_repo_disjoint_dataset(seed=sd, n_train_repos=48, n_eval_repos=24, target_vocab=args.vocab)
        repo_items, total_arg_bytes = build_eval_repo_windows(ds["ctok"], ds["tagger"], ds["eval_docs_raw"], args.seq_len)
        batches = prebuild_paired_batches(ds, seed=sd, steps=args.steps, seq_len=args.seq_len, batch_size=args.batch_size)
        datasets_by_seed[sd] = (ds, repo_items, total_arg_bytes, batches)
        ds_meta[str(sd)] = {
            "prep_s": round(time.perf_counter() - t_ds0, 2),
            "n_train_repos": ds["n_train_repos"],
            "n_train_docs": ds["n_train_docs"],
            "train_tokens": int(len(ds["toks"])),
            "n_eval_repos": ds["n_eval_repos"],
            "eval_arg_bytes": int(total_arg_bytes),
            "vocab_size": int(ds["ctok"].vocab_size),
            "conj_stats": ds["conj_stats"],
            "surf_stats": ds["surf_stats"],
        }
        print(f"[seed={sd} dataset] {json.dumps(ds_meta[str(sd)])}", flush=True)

    _FORK_DATASETS.clear()
    _FORK_DATASETS.update(datasets_by_seed)
    tasks = [
        (sd, arm_name, arm_flags, args.steps, args.seq_len, curve_steps, args.cache_dir)
        for sd in seeds
        for arm_name, arm_flags in base_arms
    ]
    n_workers = max(1, min(int(args.workers), len(tasks)))
    if n_workers == 1:
        for t in tasks:
            sd, arm_name, res = _worker_run_arm(t)
            all_runs[arm_name][str(sd)] = res
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=n_workers) as pool:
            for sd, arm_name, res in pool.imap_unordered(_worker_run_arm, tasks):
                all_runs[arm_name][str(sd)] = res
                print(
                    f"[done seed={sd} arm={arm_name:12s}] step0={res['step0_loss']:.5f} "
                    f"final_bpb={res['final']['bpb']:.5f} swa_bpb={res['sphere_swa']['bpb']:.5f} "
                    f"ms/step={res['ms_per_step']:.1f}",
                    flush=True,
                )

    for sd in seeds:
        ctrl_r = all_runs["ctrl"][str(sd)]
        for arm_name, _ in base_arms:
            res = all_runs[arm_name][str(sd)]
            d_fin = res["final"]["bpb"] - ctrl_r["final"]["bpb"]
            d_swa = res["sphere_swa"]["bpb"] - ctrl_r["sphere_swa"]["bpb"]
            print(
                f"[seed={sd} arm={arm_name:12s}] step0={res['step0_loss']:.5f} "
                f"final_bpb={res['final']['bpb']:.5f} (d={d_fin:+.5f}, synth={res['final']['bpb_synth']:.5f}, copy={res['final']['bpb_copy']:.5f}) "
                f"swa_bpb={res['sphere_swa']['bpb']:.5f} (d={d_swa:+.5f}) "
                f"ms/step={res['ms_per_step']:.1f} fold_diff={res['fold_max_diff']:.1e} "
                f"causal={res['causal_check']:.1e} stateless={res['stateless_check']:.1e}",
                flush=True,
            )

    # Check pre-registered promotion gate: which single-component arms beat `ctrl` across ALL seeds (`2/2`)?
    passing_arms = []
    summary = {}
    for arm_name, arm_flags in base_arms:
        if arm_name == "ctrl":
            continue
        per_seed_stats = {}
        wins_all_final = True
        wins_all_swa = True
        for sd in seeds:
            r_a = all_runs[arm_name][str(sd)]
            r_c = all_runs["ctrl"][str(sd)]
            bf = paired_repo_bootstrap(r_a, r_c, mode="final", seed=700 + sd)
            bs = paired_repo_bootstrap(r_a, r_c, mode="sphere_swa", seed=800 + sd)
            per_seed_stats[str(sd)] = {"final": bf, "sphere_swa": bs}
            if bf["delta_bpb"] >= 0.0:
                wins_all_final = False
            if bs["delta_bpb"] >= 0.0:
                wins_all_swa = False
        #Pooled 48-repo bootstrap across both seeds
        if len(seeds) >= 2:
            pooled_a = {
                m: {
                    "per_repo_bits": [x for sd in seeds for x in all_runs[arm_name][str(sd)][m]["per_repo_bits"]],
                    "per_repo_bytes": [x for sd in seeds for x in all_runs[arm_name][str(sd)][m]["per_repo_bytes"]],
                    "per_repo_bpb": [x for sd in seeds for x in all_runs[arm_name][str(sd)][m]["per_repo_bpb"]],
                }
                for m in ("final", "sphere_swa")
            }
            pooled_c = {
                m: {
                    "per_repo_bits": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bits"]],
                    "per_repo_bytes": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bytes"]],
                    "per_repo_bpb": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bpb"]],
                }
                for m in ("final", "sphere_swa")
            }
            pooled_stats = {
                "final": paired_repo_bootstrap(pooled_a, pooled_c, mode="final", seed=901),
                "sphere_swa": paired_repo_bootstrap(pooled_a, pooled_c, mode="sphere_swa", seed=902),
            }
        else:
            pooled_stats = None

        passes = wins_all_final and (pooled_stats is None or pooled_stats["final"]["delta_bpb"] < 0.0)
        if passes:
            passing_arms.append((arm_name, arm_flags))
        summary[arm_name] = {
            "passes_2seed_gate": passes,
            "wins_all_final": wins_all_final,
            "wins_all_swa": wins_all_swa,
            "per_seed": per_seed_stats,
            "pooled": pooled_stats,
        }

    # Pre-registered rule: run combined arm iff >= 2 single-component arms independently pass 2/2 seeds!
    if len(passing_arms) >= 2:
        comb_flags = dict(use_surface_embed=False, moe_sconv_router=False, moe_unnorm_sigmoid=False)
        comb_names = []
        for nm, fl in passing_arms:
            comb_names.append(nm)
            for k, v in fl.items():
                if v:
                    comb_flags[k] = True
        comb_arm_name = "comb_" + "_".join(comb_names)
        all_runs[comb_arm_name] = {}
        comb_tasks = [
            (sd, comb_arm_name, comb_flags, args.steps, args.seq_len, curve_steps, args.cache_dir)
            for sd in seeds
        ]
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=max(1, len(comb_tasks))) as pool:
            for sd, _, res in pool.imap_unordered(_worker_run_arm, comb_tasks):
                all_runs[comb_arm_name][str(sd)] = res
        for sd in seeds:
            res = all_runs[comb_arm_name][str(sd)]
            ctrl_r = all_runs["ctrl"][str(sd)]
            print(
                f"[seed={sd} arm={comb_arm_name}] final_bpb={res['final']['bpb']:.5f} "
                f"(d={res['final']['bpb']-ctrl_r['final']['bpb']:+.5f}) "
                f"swa_bpb={res['sphere_swa']['bpb']:.5f} (d={res['sphere_swa']['bpb']-ctrl_r['sphere_swa']['bpb']:+.5f})",
                flush=True,
            )
        per_seed_c = {}
        for sd in seeds:
            r_a = all_runs[comb_arm_name][str(sd)]
            r_c = all_runs["ctrl"][str(sd)]
            per_seed_c[str(sd)] = {
                "final": paired_repo_bootstrap(r_a, r_c, mode="final", seed=950 + sd),
                "sphere_swa": paired_repo_bootstrap(r_a, r_c, mode="sphere_swa", seed=960 + sd),
            }
        pooled_a = {
            m: {
                "per_repo_bits": [x for sd in seeds for x in all_runs[comb_arm_name][str(sd)][m]["per_repo_bits"]],
                "per_repo_bytes": [x for sd in seeds for x in all_runs[comb_arm_name][str(sd)][m]["per_repo_bytes"]],
                "per_repo_bpb": [x for sd in seeds for x in all_runs[comb_arm_name][str(sd)][m]["per_repo_bpb"]],
            }
            for m in ("final", "sphere_swa")
        }
        pooled_c = {
            m: {
                "per_repo_bits": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bits"]],
                "per_repo_bytes": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bytes"]],
                "per_repo_bpb": [x for sd in seeds for x in all_runs["ctrl"][str(sd)][m]["per_repo_bpb"]],
            }
            for m in ("final", "sphere_swa")
        }
        summary[comb_arm_name] = {
            "per_seed": per_seed_c,
            "pooled": {
                "final": paired_repo_bootstrap(pooled_a, pooled_c, mode="final", seed=991),
                "sphere_swa": paired_repo_bootstrap(pooled_a, pooled_c, mode="sphere_swa", seed=992),
            },
        }

    # strip bulky per-repo arrays into compact rounded form for clean JSON serialization
    out_payload = {
        "issue": "ee81e4d",
        "seeds": seeds,
        "steps": args.steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "vocab": args.vocab,
        "datasets": ds_meta,
        "passing_single_arms": [nm for nm, _ in passing_arms],
        "summary": summary,
        "runs": all_runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[done] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
