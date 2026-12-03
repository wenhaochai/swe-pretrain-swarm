"""Preregistered 2-seed repo-disjoint /data/train NextTransformer x 1-Pass Inkling 2 Mini study (0 /data/dev reads).

Tests NextTransformer (commit 3165d26) #1 Hydra, #2 MSAR, and #3 Full AttnRes one factor at a time on 1-pass Inkling 2 Mini:
  - N0_ctrl            : 1-pass Inkling 2 Mini (loop_num_passes=1, block=3) control [exact match to U1_12L_p1_b3_s36]
  - N1_full_attnres    : Full AttnRes (n_layers_per_attn_res_block=1, one depth source per physical layer)
  - N2_hydra_ngram_src : <eos>-isolated Hydra {2,3}-gram depth source (ngram_inject="source", NorMuonH W_proj * zero-init g_mem)
  - N2b_hydra_ngram_emb: <eos>-isolated {2,3}-gram input addition (ngram_inject="embed", N-gram AttnRes-Canon control)
  - N3_msar_init_src   : <eos>-isolated MSAR multi-horizon [K=4, 8, 12] causal depthwise temporal depth sources on h0 (0 tables)
  - N4_msar_block_src  : <eos>-isolated MSAR [K=12] causal depthwise temporal companion source on h0 + each block boundary (0 tables)
  - N5_msar_full4      : Faithful <eos>-isolated 4-stream MSAR ([raw, K=4, K=8, K=12] + per-stream depth softmax + HPre)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import gzip
import re
from pathlib import Path
import argparse
import collections
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

RECIPE_DIR = str(Path(__file__).resolve().parents[1] / "inkling2-unloop24-60m" / "recipe")
sys.path.insert(0, RECIPE_DIR)

import model as M
import optim_zero1 as OZ
import train as TR

ArmCfg = collections.namedtuple("ArmCfg", ["name", "layers", "block_sz", "mode", "steps"])

ARMS_12L = [
    ArmCfg("N0_ctrl",             12, 3, "ctrl",            36),
    ArmCfg("N1_full_attnres",     12, 1, "ctrl",            36),
    ArmCfg("N2_hydra_ngram_src",  12, 3, "hydra_ngram_src", 36),
    ArmCfg("N2b_hydra_ngram_emb", 12, 3, "hydra_ngram_emb", 36),
    ArmCfg("N3_msar_init_src",    12, 3, "msar_init_src",   36),
    ArmCfg("N4_msar_block_src",   12, 3, "msar_block_src",  36),
    ArmCfg("N5_msar_full4",       12, 3, "msar_full4",      36),
    ArmCfg("N6_msar_ms_block",    12, 3, "msar_ms_block",   36),
]

MULTIPLIERS = (
    (1000003, 999983, 999979),
    (1300021, 1299989, 1299971),
    (1600033, 1599997, 1599991),
    (1900009, 1899997, 1899991),
)
PRIMES_SMALL = (4093, 4091, 4079, 4073)


def _eos_causal_dwconv(x: torch.Tensor, w: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """<eos>-isolated causal depthwise convolution: x [N, D], w [D, K], seg [N] int32 doc segment id -> [N, D].
    Tap k=0 is current token t; tap k>=1 is t-k masked to 0 if seg[t] != seg[t-k].
    """
    N, D = x.shape
    K = w.shape[1]
    out = x * w[:, 0]
    for lag in range(1, min(K, N)):
        same = (seg[lag:] == seg[:-lag]).float().unsqueeze(-1)
        shifted = F.pad(x[:-lag] * same, (0, 0, lag, 0))
        out = out + shifted * w[:, lag]
    return out


class HydraEosNgramSource(nn.Module):
    """<eos>-isolated causal {2, 3}-gram hashed memory (Hydra, NextTransformer #1) adapted for MuonH + Inkling AttnRes."""

    def __init__(self, d_model: int, vocab_size: int, head_dim: int = 16):
        super().__init__()
        self.orders = (2, 3)
        self.heads = 2
        self.pad = int(vocab_size)
        self.head_dim = int(head_dim)
        self.sizes = PRIMES_SMALL[: len(self.orders) * self.heads]
        # Store as 3D [sz, 1, head_dim] so ShardedInklingMuonH routes tables into fused Adam cleanly
        self.tables = nn.ParameterList(nn.Parameter(torch.empty(sz, 1, self.head_dim)) for sz in self.sizes)
        mem_dim = len(self.sizes) * self.head_dim
        self.proj = nn.Linear(mem_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(d_model))

    def forward(self, ids_flat: torch.Tensor, seg: torch.Tensor, eps: float) -> torch.Tensor:
        N = ids_flat.shape[0]
        idx = ids_flat.long()
        shifted = [idx]
        for lag in (1, 2):
            if lag < N:
                same = seg[lag:] == seg[:-lag]
                prev = torch.where(same, idx[:-lag], torch.full_like(idx[:-lag], self.pad))
                shifted.append(torch.cat([torch.full((lag,), self.pad, dtype=idx.dtype, device=idx.device), prev], dim=0))
            else:
                shifted.append(torch.full_like(idx, self.pad))
        parts = []
        slot = 0
        for n in self.orders:
            for _ in range(self.heads):
                mult = MULTIPLIERS[slot]
                code = shifted[0] * mult[0]
                for back in range(1, n):
                    code = code + (shifted[back] + 1) * mult[back]
                parts.append(self.tables[slot].squeeze(1)[code % self.sizes[slot]].float())
                slot += 1
        cat = M.unweighted_rms_norm_f32(torch.cat(parts, dim=-1), eps)
        return F.linear(cat, self.proj.weight) * self.gate


class MSARDepthRead(nn.Module):
    """MSAR 4-stream DepthRead (Qin et al., arXiv:2610.13630; msar/ops.py) with 4 pseudo-queries + HPre."""

    def __init__(self, width: int):
        super().__init__()
        self._query = nn.Parameter(torch.zeros(4, 1, width))
        # Keep proj_pre as 3D [1, 4*width, 4] so ShardedInklingMuonH routes it to Adam no_decay (matching NextTransformer)
        self.proj_pre = nn.Parameter(torch.empty(1, 4 * width, 4))
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.bias_pre = nn.Parameter(torch.zeros(4))

    @property
    def query(self):
        return self._query.squeeze(1)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: [N, 4, D]
        flat = streams.flatten(-2)  # [N, 4*D]
        ms = flat.square().mean(-1, keepdim=True)
        safe_ms = torch.where(ms > 0, ms, torch.ones_like(ms))
        logits = (flat @ self.proj_pre.squeeze(0)) * safe_ms.rsqrt()
        gates = torch.sigmoid(logits * self.alpha_pre + self.bias_pre)  # [N, 4]
        return (gates.unsqueeze(-1) * streams).sum(-2)


def _msar_augment(raw: torch.Tensor, taps: nn.ParameterList, seg: torch.Tensor) -> torch.Tensor:
    """raw [N, D] -> [N, 4, D] over [raw, conv4(raw), conv8(raw), conv12(raw)] (<eos>-isolated)."""
    branches = [raw]
    for w in taps:
        branches.append(_eos_causal_dwconv(raw, w, seg))
    return torch.stack(branches, dim=1)


def _msar_stream_key(streams: torch.Tensor, eps: float) -> torch.Tensor:
    return streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + eps)


def _msar_read_streams(completed: list, keys: list, partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    # completed / keys: list of [N, 4, D]; partial: [N, 4, D]; query: [4, D]
    scale = partial.shape[-1] ** -0.5
    p_key = _msar_stream_key(partial, eps)
    all_srcs = [*completed, partial]
    all_keys = [*keys, p_key]
    qf = query.float() * scale  # [4, D]
    scores = torch.stack([(k * qf.unsqueeze(0)).sum(dim=-1) for k in all_keys], dim=0)  # [C, N, 4]
    probs = F.softmax(scores, dim=0)  # [C, N, 4]
    out = probs[0].unsqueeze(-1) * all_srcs[0]
    for idx in range(1, len(all_srcs)):
        out = out + probs[idx].unsqueeze(-1) * all_srcs[idx]
    return out  # [N, 4, D]


def _sconv_static_fp32(x: torch.Tensor, w: torch.Tensor, same1, same2, same3) -> torch.Tensor:
    return M.static_sconv(x, w, same1, same2, same3)


def _sconv_dyn_fp32(x: torch.Tensor, h_in: torch.Tensor, w_static: torch.Tensor, w_proj: torch.Tensor,
                    same1, same2, same3, KV: int, hd: int) -> torch.Tensor:
    N, C = x.shape
    dyn_w = F.linear(h_in, w_proj).view(N, KV, 1, 4)
    st_w = w_static.squeeze(1).T.view(1, KV, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = x * w[0]
    if N > 1:
        y = y + F.pad(x[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(x[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(x[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + x) * (1.0 / 3.0)).view(N, KV, hd)


def _batched_rel_sink_attn_fp32(q, k, v, rel_states, rel_proj_w, sinks, B: int, T: int,
                                is_sliding: bool, window: int, rel_ext: int):
    H, hd = q.shape[1], q.shape[2]
    KV = k.shape[1]
    rep = H // KV
    qb = q.view(B, T, H, hd).permute(0, 2, 1, 3)
    kb = k.view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    vb = v.view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    scores = torch.matmul(qb, kb.transpose(-1, -2)) * (hd ** -0.5)

    rel_logits = F.linear(rel_states, rel_proj_w).view(B, T, H, rel_ext).permute(0, 2, 1, 3)
    idx = torch.arange(T)
    dist = idx[:, None] - idx[None, :]
    g_idx = dist.clamp(0, rel_ext - 1).view(1, 1, T, T).expand(B, H, T, T)
    pos_bias = rel_logits.gather(-1, g_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias

    invalid = dist < 0
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.view(1, 1, T, T), float("-inf"))
    s_col = sinks.view(B, T, H).permute(0, 2, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, vb)
    return out.permute(0, 2, 1, 3).reshape(B * T, H, hd)


class ScreenedNextTInkling(nn.Module):
    def __init__(self, cfg: dict, mode: str):
        super().__init__()
        self.mode = mode
        self.base = M.Inkling2Mini(cfg)
        self.base.register_parameter("message_queries", None)
        for blk in self.base.layers:
            if getattr(blk, "is_loop_layer", False):
                blk.is_loop_layer = False
                for attr in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                    if hasattr(blk, attr):
                        delattr(blk, attr)

        D = cfg["hidden"]
        L = cfg["layers"]
        self.fast_adam_params = []

        # Enable layer-0 attn_res_query when extra initial depth sources exist
        if mode in ("hydra_ngram_src", "msar_init_src", "msar_block_src", "msar_ms_block"):
            blk0 = self.base.layers[0]
            if blk0.attn_res_query is None:
                blk0.attn_res_query = nn.Parameter(torch.zeros(D) if blk0.is_sliding else torch.zeros(3, 1, D))

        if mode in ("hydra_ngram_src", "hydra_ngram_emb"):
            self.hydra_mem = HydraEosNgramSource(D, cfg["vocab"], head_dim=16)
            self.fast_adam_params.append(self.hydra_mem.gate)
        elif mode == "msar_init_src":
            # 3D shape [D, 1, K] so ShardedInklingMuonH routes to non_2d Adam
            self.msar_init_taps = nn.ParameterList(nn.Parameter(torch.zeros(D, 1, k)) for k in (4, 8, 12))
            self.fast_adam_params.extend(list(self.msar_init_taps))
        elif mode == "msar_block_src":
            n_bounds = 1 + sum(1 for blk in self.base.layers if blk.is_block_boundary)
            self.msar_blk_taps = nn.ParameterList(nn.Parameter(torch.zeros(D, 1, 12)) for _ in range(n_bounds))
            self.fast_adam_params.extend(list(self.msar_blk_taps))
        elif mode == "msar_ms_block":
            n_bounds = 1 + sum(1 for blk in self.base.layers if blk.is_block_boundary)
            self.msar_ms_taps = nn.ModuleList(
                nn.ParameterList(nn.Parameter(torch.zeros(D, 1, k)) for k in (4, 8, 12))
                for _ in range(n_bounds)
            )
            for plist in self.msar_ms_taps:
                self.fast_adam_params.extend(list(plist))
        elif mode == "msar_full4":
            self.msar_initial = nn.ParameterList(nn.Parameter(torch.zeros(D, 1, k)) for k in (4, 8, 12))
            self.msar_writes = nn.ModuleList(
                nn.ParameterList(nn.Parameter(torch.zeros(D, 1, k)) for k in (4, 8, 12))
                for _ in range(2 * L - 1)
            )
            self.msar_reads = nn.ModuleList(MSARDepthRead(D) for _ in range(2 * L - 1))
            self.fast_adam_params.extend(list(self.msar_initial))
            for plist in self.msar_writes:
                self.fast_adam_params.extend(list(plist))

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.base.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.base.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        c = self.base.c
        D = c["hidden"]
        sconv_std = c.get("sconv_init_std", 0.02)
        z = tn(self.base.embed.weight.shape)
        self.base.embed.weight.copy_(z / D)
        self.base.lm_head.weight.copy_(z / math.sqrt(D))
        self.base.embed_norm.fill_(1.0)
        self.base.norm.fill_(1.0)
        self.base.final_input_query.zero_()

        for l_idx, blk in enumerate(self.base.layers):
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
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

        # Draw extra module RNG AFTER base trunk so baseline weights match N0_ctrl bit-for-bit!
        if hasattr(self, "hydra_mem"):
            for tbl in self.hydra_mem.tables:
                tbl.copy_(tn(tbl.shape) * 0.5)
            self.hydra_mem.proj.weight.copy_(tn(self.hydra_mem.proj.weight.shape) / math.sqrt(self.hydra_mem.proj.weight.shape[1]))
            self.hydra_mem.gate.zero_()
        if hasattr(self, "msar_reads"):
            for rd in self.msar_reads:
                rd.query.zero_()
                rd.proj_pre.copy_(tn(rd.proj_pre.shape) * 0.006)
                rd.alpha_pre.fill_(0.01)
                rd.bias_pre.zero_()

    def _attn_sublayer(self, blk: M.Block, h_in_or_triple, B: int, T: int, log_scale, same1, same2, same3) -> torch.Tensor:
        N = B * T
        if blk.is_sliding:
            h_in = h_in_or_triple
            q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps)
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float()
            k_conv = _sconv_static_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            k = M.l2_clip(k_conv, blk.qk_clip).float()
            v_conv = _sconv_static_fp32(F.linear(v_in, blk.v_proj.weight), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float()
        else:
            if isinstance(h_in_or_triple, tuple):
                qh, kh, vh = h_in_or_triple
            else:
                qh = kh = vh = h_in_or_triple
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps)
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls
            k_conv = _sconv_dyn_fp32(
                F.linear(k_in, blk.k_proj.weight), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight,
                same1, same2, same3, blk.KV, blk.hd
            )
            k = M.l2_clip(k_conv, blk.qk_clip).float()
            v_conv = _sconv_dyn_fp32(
                F.linear(v_in, blk.v_proj.weight), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight,
                same1, same2, same3, blk.KV, blk.hd
            )
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls

        attn_out = _batched_rel_sink_attn_fp32(
            q, k, v, rel_states, blk.rel_proj.weight, sinks, B, T, blk.is_sliding, blk.window, blk.rel_ext
        )
        g_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        return _sconv_static_fp32(
            F.linear(attn_out.reshape(N, -1) * g_o, blk.o_proj.weight), blk.post_attn_sconv, same1, same2, same3
        )

    def _mlp_sublayer(self, blk: M.Block, m_in: torch.Tensor, same1, same2, same3) -> torch.Tensor:
        m_norm = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps)
        gp = blk.gate_cap * torch.tanh(F.linear(m_norm, blk.gate_proj.weight) / blk.gate_cap)
        up = blk.up_cap * torch.tanh(F.linear(m_norm, blk.up_proj.weight) / blk.up_cap)
        return _sconv_static_fp32(F.linear(F.silu(gp) * up, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3)

    def hidden(self, ids_2d: torch.Tensor):
        B, T = ids_2d.shape
        ids = ids_2d.reshape(-1)
        c = self.base.c
        eps = c["eps"]
        cu, _ = M.doc_boundaries(ids_2d, int(c["eos_id"]))
        doc_start, _, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu, B * T, c["log_scaling_n_floor"], c["log_scaling_alpha"]
        )
        seg = doc_start  # unique per-document start token index -> exact <eos>-isolated segment id!
        s1f, s2f, s3f = same1.float(), same2.float(), same3.float()

        h0 = M.rms_norm_f32(self.base.embed(ids), self.base.embed_norm, eps)
        anchor = None
        if hasattr(self, 'anchor_gates'):
            anchor = h0.roll(h0.shape[-1] // 2, dims=-1) if self.rotate_anchor else h0

        if self.mode == "msar_full4":
            L = c["layers"]
            bsz = c["n_layers_per_attn_res_block"]
            taps0 = [w.squeeze(1) for w in self.msar_initial]
            completed = [_msar_augment(h0, taps0, seg)]
            keys = [_msar_stream_key(completed[0], eps)]
            event = 0
            for start_l in range(0, L, bsz):
                blk_layers = min(bsz, L - start_l)
                stop = event + 2 * blk_layers
                raw = None
                partial = None
                for step in range(event, stop):
                    blk = self.base.layers[step // 2]
                    if step == 0:
                        h_sub = h0
                    else:
                        rd = self.msar_reads[step - 1]
                        if partial is None:
                            # Exact completed-only read at block boundary
                            qf = rd.query.float() * (h0.shape[-1] ** -0.5)
                            sc = torch.stack([(k * qf.unsqueeze(0)).sum(-1) for k in keys], dim=0)
                            pr = F.softmax(sc, dim=0)
                            streams = pr[0].unsqueeze(-1) * completed[0]
                            for ci in range(1, len(completed)):
                                streams = streams + pr[ci].unsqueeze(-1) * completed[ci]
                        else:
                            streams = _msar_read_streams(completed, keys, partial, rd.query, eps)
                        h_sub = rd(streams)
                    out = (
                        self._attn_sublayer(blk, h_sub, B, T, log_scale, s1f, s2f, s3f)
                        if step % 2 == 0
                        else self._mlp_sublayer(blk, h_sub, s1f, s2f, s3f)
                    )
                    if step == 2 * L - 1:
                        return M.rms_norm_f32(h_sub + out, self.base.norm, eps)
                    raw = out if raw is None else raw + out
                    wtaps = [w.squeeze(1) for w in self.msar_writes[step]]
                    partial = _msar_augment(raw, wtaps, seg)
                completed.append(partial)
                keys.append(_msar_stream_key(partial, eps))
                event = stop

        normed_blocks = []
        if self.mode == "hydra_ngram_emb":
            hidden_states = h0 + self.hydra_mem(ids, seg, eps)
        else:
            hidden_states = h0

        if self.mode == "hydra_ngram_src":
            normed_blocks.append(self.hydra_mem(ids, seg, eps))
        elif self.mode == "msar_init_src":
            for w3 in self.msar_init_taps:
                normed_blocks.append(_eos_causal_dwconv(h0, w3.squeeze(1), seg))
        elif self.mode == "msar_block_src":
            normed_blocks.append(_eos_causal_dwconv(h0, self.msar_blk_taps[0].squeeze(1), seg))
        elif self.mode == "msar_ms_block":
            for w3 in self.msar_ms_taps[0]:
                normed_blocks.append(_eos_causal_dwconv(h0, w3.squeeze(1), seg))

        bnd_idx = 1
        for l_idx in range(c["layers"]):
            blk = self.base.layers[l_idx]
            h_in = (
                hidden_states
                if blk.attn_res_query is None
                else M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            )
            a_f32 = self._attn_sublayer(blk, h_in, B, T, log_scale, s1f, s2f, s3f)
            if blk.is_block_boundary:
                normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps)
                if self.mode == "msar_block_src":
                    tau_br = _eos_causal_dwconv(normed_br, self.msar_blk_taps[bnd_idx].squeeze(1), seg)
                    bnd_idx += 1
                    mlp_blocks = [*normed_blocks, normed_br, tau_br]
                elif self.mode == "msar_ms_block":
                    taus = [_eos_causal_dwconv(normed_br, w3.squeeze(1), seg) for w3 in self.msar_ms_taps[bnd_idx]]
                    bnd_idx += 1
                    mlp_blocks = [*normed_blocks, normed_br, *taus]
                else:
                    mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = hidden_states + a_f32

            m_in = M._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            if anchor is not None:
                m_in = m_in + self.anchor_gates[l_idx] * anchor
            m_f32 = self._mlp_sublayer(blk, m_in, s1f, s2f, s3f)
            hidden_states = residual + m_f32
            if normed_br is not None:
                normed_blocks = mlp_blocks

        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, self.base.final_input_query, eps)
        return M.rms_norm_f32(final_h, self.base.norm, eps)


class ExtendedMuonHOptimizer:
    """Wraps ShardedInklingMuonH and cleanly configures true lr_scale Adam groups (hash tables lr_scale=2.0, convs/gates lr_scale=3.0)."""

    def __init__(self, wrapper: ScreenedNextTInkling):
        # Route hydra_mem.proj (2D matrix) through NorMuonH by appending a lightweight holder module if present
        wrapper.layers = wrapper.base.layers
        wrapper.embed = wrapper.base.embed
        wrapper.lm_head = wrapper.base.lm_head
        self._holder = None
        if hasattr(wrapper, "hydra_mem"):
            self._holder = nn.Module()
            self._holder.proj = wrapper.hydra_mem.proj
            wrapper.layers = nn.ModuleList(list(wrapper.base.layers) + [self._holder])

        self.inner = OZ.ShardedInklingMuonH(wrapper, rank=0, world=1, horizon_b2=True, mom_warm_steps=12, emb_wd=0.0)

        tbl_params = list(wrapper.hydra_mem.tables) if hasattr(wrapper, "hydra_mem") else []
        fast_params = list(wrapper.fast_adam_params)
        special_ids = {id(p) for p in tbl_params} | {id(p) for p in fast_params}
        if special_ids:
            base_params = [p for p in self.inner.adam_params if id(p) not in special_ids]
            groups = [{"params": base_params, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0}]
            if tbl_params:
                groups.append({"params": tbl_params, "lr": 0.0, "lr_scale": 2.0, "weight_decay": 0.01})
            if fast_params:
                groups.append({"params": fast_params, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0})
            self.inner._adam_groups_spec = groups
            self.inner._init_adam()

    @property
    def head_act(self):
        return self.inner.head_act

    def zero_grads(self):
        self.inner.zero_grads()

    def step(self, lr: float, alr: float, g_head: torch.Tensor, mom_cd_frac: float):
        self.inner.step(lr, alr, g_head, [], mom_cd_frac=mom_cd_frac, batch_mult=1.0)

    def sync_fp32_to_model(self):
        self.inner.sync_fp32_to_model()


@torch.no_grad()
def eval_tool_args_bpb(wrapper: ScreenedNextTInkling, wins, pb_lens: np.ndarray) -> float:
    wrapper.eval()
    tot_nll = 0.0
    tot_bytes = 0
    W = wrapper.base.lm_head.weight.float()
    for i in range(0, len(wins), 8):
        chunk = wins[i : i + 8]
        ids_2d = np.stack([w[0] for w in chunk], axis=0)
        cats_2d = np.stack([w[1] for w in chunk], axis=0)
        B, T = ids_2d.shape
        h = wrapper.hidden(torch.from_numpy(ids_2d)).view(B, T, -1)
        for b in range(B):
            c = cats_2d[b]
            arg_idx = np.flatnonzero(((c == 6) | (c == 7)) & (np.arange(T) >= 16))
            if len(arg_idx) == 0:
                continue
            pred_pos = torch.from_numpy(arg_idx - 1)
            tgt_np = ids_2d[b, arg_idx]
            logits = F.linear(h[b].index_select(0, pred_pos), W)
            tot_nll += float(F.cross_entropy(logits, torch.from_numpy(tgt_np), reduction="sum").item())
            tot_bytes += int(pb_lens[tgt_np].sum())
    wrapper.train()
    return tot_nll / (tot_bytes * math.log(2.0))


def run_arm(arm: ArmCfg, seed: int, payload: dict, after_train=None):
    train_wins = payload["train_wins"]
    val_wins = payload["val_wins"]
    pb_lens = payload["pb_lens"]
    T = train_wins[0][0].shape[0]
    cfg = dict(
        M.CONFIG,
        vocab=payload["vocab_size"],
        bos_id=payload["bos_id"],
        eos_id=payload["eos_id"],
        hidden=64,
        inter=160,
        layers=arm.layers,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=T,
        sliding_window_size=24,
        d_rel=8,
        rel_extent=24,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(16), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        sconv_kernel_size=4,
        loop_num_passes=1,
        loop_start=3,
        loop_end=max(6, arm.layers - 3),
        n_layers_per_attn_res_block=arm.block_sz,
        loop_gate_rank=4,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )
    torch.manual_seed(seed)
    wrapper = ScreenedNextTInkling(cfg, arm.mode)
    wrapper.init_weights(seed)
    opt = ExtendedMuonHOptimizer(wrapper)

    rng = np.random.default_rng(seed + 900)
    B = 4
    w_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.00, 1.00, 0.36], dtype=np.float32)
    peak_lr = 0.024
    peak_alr = 0.0096
    steps = arm.steps
    step0_loss = None

    for step in range(1, steps + 1):
        idxs = (payload['batch_plan'][step-1] if 'batch_plan' in payload else
                rng.integers(0, len(train_wins), size=B))
        ids_2d = np.stack([train_wins[i][0] for i in idxs], axis=0)
        cats_2d = np.stack([train_wins[i][1] for i in idxs], axis=0)
        elig_2d = np.ones_like(cats_2d, dtype=bool)
        elig_2d[:, :payload.get("train_warmup", 16)] = False
        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, payload["eos_id"])
        w_np = w_lut[cat_tgt_flat] * valid_flat.astype(np.float32)
        if 'weight_rule' in payload:
            w_np = payload['weight_rule'](w_np, cat_tgt_flat, valid_flat, ids_2d.shape)
        w_sum = max(1e-6, float(w_np.sum()))

        opt.zero_grads()
        h = wrapper.hidden(torch.from_numpy(ids_2d))
        W_act = opt.head_act.detach().float().requires_grad_(True)
        logits = F.linear(h, W_act)
        loss = (F.cross_entropy(logits, torch.from_numpy(tgt_flat), reduction="none") * torch.from_numpy(w_np)).sum() / w_sum
        if step == 1:
            step0_loss = float(loss.item())
        loss.backward()

        t_frac = (step - 0.5) / steps
        lr, _, mom_cd = TR.clock_wsd_schedule(step, t_frac, peak_lr, warmup_steps=5, wsd_decay=0.78)
        alr = peak_alr * (lr / peak_lr)
        opt.step(lr, alr, W_act.grad, mom_cd_frac=mom_cd)
        if 'step_probe' in payload:
            payload['step_probe'](step, wrapper, opt)

    opt.sync_fp32_to_model()
    seen_bpb = eval_tool_args_bpb(wrapper, train_wins[:32], pb_lens)
    unseen_bpb = eval_tool_args_bpb(wrapper, val_wins, pb_lens)
    n_params = sum(p.numel() for p in wrapper.parameters())
    if after_train is not None:
        after_train(wrapper, payload)
    return step0_loss, seen_bpb, unseen_bpb, n_params


def build_windows(T: int = 96, V: int = 2048, separate_calibration=False, independent_panel=False, replication_panel=False, noninitial_only=False, fresh_split=False, uniform_train=False, tile_context=None, refresh_pairs=False):
    train_dir = "/data/train"
    assert os.path.abspath(train_dir) == "/data/train"
    tok_src_path = M.resolve_tokenizer_path(
        "/data/tokenizer/tokenizer.json",
        "/data/train/tokenizer.json",
    )
    src_toks, src_offs = TR.load_source_tokens(train_dir)
    src_dec = TR.SourceDecoder(tok_src_path)

    re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
    re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
    re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
    gz_path = "/data/train/sessions.jsonl.gz"
    if not os.path.isfile(gz_path):
        gz_path = "/data/train/traces.jsonl.gz"
    by_repo = collections.defaultdict(list)
    later = collections.defaultdict(list)
    prior_keys = set()
    limit = 9000 if replication_panel else 4500 if independent_panel or fresh_split else 1500
    with gzip.open(gz_path, "rb") as gf:
        for i in range(min(limit, len(src_offs))):
            line = gf.readline()
            if not line:
                break
            hdr = line[:1024]
            mr = re_res.search(hdr)
            mk = re_repo.search(hdr) or re_repo2.search(hdr)
            rv = 1 if (mr and mr.group(1) in (b"1", b"true")) else (0 if (mr and mr.group(1) in (b"0", b"false")) else -1)
            rk = mk.group(1).decode("utf-8", "ignore") if mk else ""
            L = int(src_offs[i, 1] - src_offs[i, 0])
            if replication_panel and i < 4500 and rk:
                prior_keys.add(rk)
            if rk and 600 <= L <= 24000 and rv != 0:
                if i < 1500:
                    by_repo[rk].append(i)
                elif not replication_panel or i >= 4500:
                    later[rk].append(i)

    if fresh_split:
        assert not (independent_panel or replication_panel)
        prior = set(by_repo)
        by_repo = {k: v for k, v in later.items() if k not in prior}
        assert prior.isdisjoint(by_repo) and len(by_repo) >= 48

    repo_keys = sorted(by_repo.keys(), key=lambda k: (len(by_repo[k]), k))
    unseen_repos = set(repo_keys[:28])
    seen_repos = [rk for rk in repo_keys[28:100]]
    assert unseen_repos.isdisjoint(set(seen_repos))

    seen_doc_idxs = [idx for rk in seen_repos for idx in by_repo[rk][:3]]
    unseen_doc_idxs = [idx for rk in sorted(unseen_repos) for idx in by_repo[rk][:2]]

    sub_offs = src_offs[np.asarray(seen_doc_idxs, dtype=np.int64)]
    ctok = TR.fit_copy_tokenizer(
        src_toks, sub_offs, src_dec,
        target_vocab=V, fit_docs=min(80, len(sub_offs)), seed=42,
        slice_toks=2048, max_mb=4.0, tc_frac=0.10,
    )
    tagger = TR.ToolArgsTokenTagger(ctok)
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)

    def extract_windows(doc_list, max_wins: int, uniform=False):
        wins = []
        alts = []
        for s_idx in doc_list:
            slo, shi = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
            txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 10000))
            if not txt:
                continue
            ids = np.asarray(ctok.encode(txt), dtype=np.int64)
            if len(ids) < T + 8:
                continue
            cats = tagger.tag_session_slice(ids, 0, len(ids))
            if uniform:
                rng = np.random.default_rng([5297, int(s_idx)])
                span = len(ids) - T
                k = min(2, max_wins - len(wins), span)
                starts = 1 + rng.choice(span, size=k, replace=False)
                rem = np.setdiff1d(np.arange(1, span + 1), starts, assume_unique=True)
                alt_starts = rng.choice(rem, size=k, replace=False) if len(rem) >= k else starts
                for lo, alo in zip(starts, alt_starts):
                    wins.append((ids[lo:lo+T].copy(), cats[lo:lo+T].copy()))
                    alts.append((ids[alo:alo+T].copy(), cats[alo:alo+T].copy()))
                if len(wins) >= max_wins:
                    break
                continue
            arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
            arg_pos = arg_pos[arg_pos >= T // 2]
            if len(arg_pos) < 4:
                continue
            used_starts = []
            for p_end in arg_pos[::max(1, len(arg_pos) // 3)]:
                hi = min(len(ids), int(p_end) + 8)
                lo = hi - T
                if lo < int(noninitial_only) or any(abs(lo - u) < T // 2 for u in used_starts):
                    continue
                w_ids = ids[lo:hi].copy()
                w_cats = cats[lo:hi].copy()
                if int(np.sum((w_cats[16:] == 6) | (w_cats[16:] == 7))) >= 4:
                    wins.append((w_ids, w_cats))
                    used_starts.append(lo)
                    if len(used_starts) >= 2:
                        break
            if len(wins) >= max_wins:
                break
        return (wins, alts) if (uniform and refresh_pairs) else wins

    train_wins = extract_windows(seen_doc_idxs, max_wins=144, uniform=uniform_train)
    alt_wins = None
    if refresh_pairs:
        train_wins, alt_wins = train_wins
    val_wins = extract_windows(unseen_doc_idxs, max_wins=48)
    payload = {
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
        "pb_lens": pb_lens,
        "train_wins": train_wins,
        "alt_wins": alt_wins,
        "val_wins": val_wins,
        "n_seen_repos": len(seen_repos),
        "n_unseen_repos": len(unseen_repos),
    }
    if tile_context is not None:
        k = tile_context
        assert 16 <= k < T
        tiles, n_docs, total = [], 0, np.zeros(2, dtype=np.int64)
        for idx in unseen_doc_idxs:
            a, b = map(int, src_offs[idx])
            text, _, _ = src_dec.decode_body(src_toks, a, min(b, a + 10000))
            ids = np.asarray(ctok.encode(text), dtype=np.int64)
            if len(ids) <= k:
                continue
            n_docs += 1
            cats = tagger.tag_session_slice(ids, 0, len(ids))
            args = ids[k:][np.isin(cats[k:], (6, 7))]
            total += (len(args), pb_lens[args].sum())
            next_target = k
            while next_target < len(ids):
                lo = next_target - k
                hi = min(lo + T, len(ids))
                row = np.full(T, ctok.eos_id, dtype=np.int64)
                roles = np.zeros(T, dtype=cats.dtype)
                row[:hi-lo] = ids[lo:hi]
                roles[k:hi-lo] = cats[next_target:hi]
                tiles.append((row, roles))
                next_target = hi
        payload.update(tiles=tiles, tile_docs=n_docs, tile_counts=total)
    if separate_calibration:
        # Alternate repositories rather than windows, so no trajectory spans the split.
        keys = sorted(unseen_repos)
        for name, group in [('cal', keys[::2]), ('test', keys[1::2])]:
            docs = [idx for rk in group for idx in by_repo[rk][:2]]
            payload[name] = extract_windows(docs, max_wins=24)
            assert payload[name]
    if independent_panel or replication_panel:
        # Never use a repository eligible for the first panel (including optimizer/tokenizer training).
        fresh = sorted(set(later) - set(by_repo) - prior_keys)
        np.random.default_rng(5210).shuffle(fresh)
        assert len(fresh) >= 28
        assert set(fresh).isdisjoint(prior_keys | set(by_repo))
        for name, group in [('cal', fresh[::2]), ('test', fresh[1::2])]:
            repos = []
            for rk in group:
                ws = extract_windows(later[rk][:2], max_wins=2)[:2]
                if ws:
                    repos.append(ws)
                if len(repos) == 24:
                    break
            assert len(repos) >= 10
            payload[name + '_repos'] = repos
            payload[name] = [w for ws in repos for w in ws]
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--arms", default="all")
    args = ap.parse_args()

    payload = build_windows()
    arms = [a._replace(layers=args.layers) for a in ARMS_12L]
    sel = arms if args.arms == "all" else [a for a in arms if a.name in args.arms.split(",")]
    for arm in sel:
        t0 = time.perf_counter()
        s0, seen, unseen, n_p = run_arm(arm, args.seed, payload)
        print(
            f"seed={args.seed:3d} | {arm.name:20s} | L={arm.layers:2d} | p={n_p:8d} | s0={s0:.5f} | "
            f"seen={seen:.5f} | unseen={unseen:.5f} | gap={unseen-seen:.5f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
