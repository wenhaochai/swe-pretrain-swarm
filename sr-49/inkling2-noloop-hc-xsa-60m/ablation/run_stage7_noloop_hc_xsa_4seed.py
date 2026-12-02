#!/usr/bin/env python3
"""Stage-7 4-seed, 10-arm repo-disjoint /data/train ablation on 1-pass Inkling 2 Mini (#0fd6d3f).

Tests NextTransformer Hyper-Connections (SimpleHC arXiv:2611.05984, mHC arXiv:2512.24880,
Multi-Head BlockAttnRes from canon_depth_lab, and Hybrid SimpleHC+BlockAttnRes),
Exclusive Self-Attention (XSA arXiv:2603.09078 on Full-32K vs all layers),
and Unit-Gain Identity ShortConv (sconv_out scale=1.0 vs stock 1/sqrt(5)).

Strictly /data/train only (ZERO /data/dev reads). Evaluates seen_bpb, unseen_bpb,
mem_gap, stateless_diff == 0.0, and causal_diff == 0.0 across 4 seeds {101, 202, 303, 404}.
"""
import json
import math
import multiprocessing as mp
import pickle
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from run_x0_vres_ablation import (  # noqa: E402
    IM,
    MuonH,
    build_seed_dataset,
    eval_tool_args_bpb,
    inkling_attn_batched,
    load_repo_grouped_sessions,
    lr_factor,
)


def sconv_scaled(x, w3, same1, same2, same3, scale: float):
    N = x.shape[0]
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * scale).to(x.dtype)


def mh_block_attn_res(normed_blocks, partial, query, eps: float, depth_heads: int):
    """Multi-head subspace BlockAttnRes (canon_depth_lab/__init__.py:88-99).
    If depth_heads == 1, matches stock IM._BLOCK_AR bit-for-bit.
    """
    p_norm = IM.unweighted_rms_norm_f32(partial, eps)
    states = [*normed_blocks, p_norm]  # K tensors of [N, D]
    N, D = p_norm.shape
    G = depth_heads
    hd = D // G
    scale = hd ** -0.5

    if query.ndim == 1:
        # [D] -> [G, hd]
        qg = query.float().view(G, hd) * scale
        scores = torch.stack(
            [(s.float().view(N, G, hd) * qg.unsqueeze(0)).sum(dim=-1) for s in states],
            dim=0,
        )  # [K, N, G]
        probs = F.softmax(scores, dim=0)  # [K, N, G]
        out = torch.zeros((N, G, hd), dtype=torch.float32, device=p_norm.device)
        for k, s in enumerate(states):
            out = out + probs[k].unsqueeze(-1) * s.float().view(N, G, hd)
        return out.view(N, D)
    else:
        # [3, 1, D] -> 3-tuple of [N, D]
        Q = query.shape[0]
        qg = query.float().view(Q, G, hd) * scale  # [Q, G, hd]
        outs = []
        s_views = [s.float().view(N, G, hd) for s in states]
        for qi in range(Q):
            scores = torch.stack(
                [(sv * qg[qi].unsqueeze(0)).sum(dim=-1) for sv in s_views],
                dim=0,
            )  # [K, N, G]
            probs = F.softmax(scores, dim=0)
            out = torch.zeros((N, G, hd), dtype=torch.float32, device=p_norm.device)
            for k, sv in enumerate(s_views):
                out = out + probs[k].unsqueeze(-1) * sv
            outs.append(out.view(N, D))
        return tuple(outs)


def sinkhorn_knopp_log(logits: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Log-space Sinkhorn-Knopp (NextTransformer models/residual.py:19-35)."""
    def norm_dim(log_m, dim):
        c = log_m - log_m.amax(dim=dim, keepdim=True).detach()
        return c - c.exp().sum(dim=dim, keepdim=True).log()

    log_m = logits
    for _ in range(iterations):
        log_m = norm_dim(norm_dim(log_m, -2), -1)
    return log_m.exp()


def xsa_exclude(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exclusive Self Attention (Zhai arXiv:2603.09078, NextTransformer methods/xsa/__init__.py).
    attn_out: [N, H, hd], v: [N, KV, hd]. Projects each query head orthogonal to its KV self-value.
    """
    N, H, hd = attn_out.shape
    KV = v.shape[1]
    G = H // KV
    y4 = attn_out.float().view(N, KV, G, hd)
    vn = F.normalize(v.float(), dim=-1, eps=1e-12).unsqueeze(2)
    z4 = y4 - (y4 * vn).sum(dim=-1, keepdim=True) * vn
    return z4.view(N, H, hd).to(attn_out.dtype)


class SimpleHCGroupGates(nn.Module):
    """3D-parameter GroupGates (Zhang et al. arXiv:2611.05984) so MuonH routes gates to Adam."""

    def __init__(self, width: int, streams: int, size: int, init_std: float = 0.01, alpha_init: float = 0.01):
        super().__init__()
        self.streams = streams
        self.size = size
        self.init_std = init_std
        self.alpha_init = alpha_init
        # 3D shape -> MuonH places in unconstrained Adam (never PolarExpress sphered)
        self.proj = nn.Parameter(torch.empty(size, 2 * streams, streams * width))
        self.alpha = nn.Parameter(torch.empty(2, size, 1))
        self.bias = nn.Parameter(torch.empty(2, size, streams))

    @torch.no_grad()
    def reset_parameters(self):
        nn.init.normal_(self.proj, std=self.init_std)
        self.alpha.fill_(self.alpha_init)
        self.bias.zero_()

    def forward(self, streams: torch.Tensor, eps: float):
        # streams: [N, S, D]
        N, S, D = streams.shape
        flat = IM.unweighted_rms_norm_f32(streams.reshape(N, S * D), eps)
        w2d = self.proj.reshape(self.size * 2 * S, S * D)
        logits = F.linear(flat, w2d.float()).view(N, self.size, 2, S)
        pre_l = self.alpha[0].unsqueeze(0) * logits[:, :, 0, :] + self.bias[0].unsqueeze(0)
        post_l = self.alpha[1].unsqueeze(0) * logits[:, :, 1, :] + self.bias[1].unsqueeze(0)
        return torch.sigmoid(pre_l), 2.0 * torch.sigmoid(post_l)


class MHCSublayerMap(nn.Module):
    """3D-parameter ManifoldHyperConnection (Xie et al. arXiv:2512.24880, models/residual.py)."""

    def __init__(self, width: int, streams: int, index: int, gate_init: float = 0.01, iterations: int = 10):
        super().__init__()
        self.streams = streams
        self.index = index
        self.gate_init = gate_init
        self.iterations = iterations
        out_dim = streams * streams + 2 * streams
        # 3D shape -> Adam in MuonH
        self.proj = nn.Parameter(torch.empty(1, out_dim, streams * width))
        self.bias = nn.Parameter(torch.empty(out_dim))
        self.gates = nn.Parameter(torch.empty(3))

    @torch.no_grad()
    def reset_parameters(self):
        n = self.streams
        self.proj.zero_()
        self.bias.zero_()
        self.bias[self.index % n] = 1.0
        self.bias[n : 2 * n] = 1.0
        self.bias[2 * n :] = torch.eye(n, device=self.bias.device).flatten()
        self.gates.fill_(self.gate_init)

    def read(self, streams: torch.Tensor, eps: float):
        N, n, D = streams.shape
        flat = IM.unweighted_rms_norm_f32(streams.reshape(N, n * D), eps)
        logits = F.linear(flat, self.proj.squeeze(0).float())
        pre, post, res = logits.split((n, n, n * n), dim=-1)
        b_pre, b_post, b_res = self.bias.split((n, n, n * n))
        pre = torch.sigmoid(self.gates[0] * pre + b_pre)
        post = 2.0 * torch.sigmoid(self.gates[1] * post + b_post)
        res = sinkhorn_knopp_log((self.gates[2] * res + b_res).view(N, n, n), self.iterations)
        layer_in = torch.einsum("nj,njd->nd", pre, streams)
        mixed = torch.einsum("nij,njd->nid", res, streams)
        return layer_in, mixed, post

    @staticmethod
    def write(mixed: torch.Tensor, out: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        return mixed + post.unsqueeze(-1) * out.unsqueeze(1)


class Stage7NoLoopModel(IM.Inkling2Mini):
    """Unlooped 1-pass Inkling 2 Mini supporting NextTransformer HC, mHC, MH-AttnRes, XSA, Unit-SConv."""

    def __init__(self, c: dict):
        # Pass loop_start=3, loop_end=3 so parent creates 0 MessageGate modules
        c_init = dict(c)
        c_init["loop_start"] = c_init["n_layers_per_attn_res_block"]
        c_init["loop_end"] = c_init["n_layers_per_attn_res_block"]
        c_init["loop_num_passes"] = 1
        super().__init__(c_init)

        self.res_mode = c.get("res_mode", "attnres")  # attnres | simplehc | mhc | hc_attnres
        self.depth_heads = c.get("depth_heads", 1)
        self.xsa_mode = c.get("xsa_mode", "none")  # none | full | all
        self.unit_sconv = bool(c.get("unit_sconv", False))
        self.sconv_scale = 1.0 if self.unit_sconv else (1.0 / math.sqrt(5.0))
        self.hc_streams = c.get("hc_streams", 4)

        D = self.c["hidden"]
        L = self.c["layers"]

        if self.res_mode in ("simplehc", "hc_attnres"):
            grp_sub = 2 * self.c["n_layers_per_attn_res_block"]
            whole, rest = divmod(2 * L, grp_sub)
            sizes = (grp_sub,) * whole + ((rest,) if rest else ())
            self.hc_groups = nn.ModuleList(
                [SimpleHCGroupGates(D, self.hc_streams, sz) for sz in sizes]
            )
        elif self.res_mode == "mhc":
            self.mhc_maps = nn.ModuleList(
                [MHCSublayerMap(D, self.hc_streams, k) for k in range(2 * L)]
            )

    @torch.no_grad()
    def init_weights(self, seed: int = 0):
        super().init_weights(seed)
        self.register_parameter("message_queries", None)
        if self.res_mode in ("simplehc", "mhc"):
            for blk in self.layers:
                blk.register_parameter("attn_res_query", None)
                blk.register_parameter("mlp_res_query", None)
            self.register_parameter("final_input_query", None)
        # Re-seed separate RNG stream for extra modules / unit_sconv zero-init
        if self.unit_sconv:
            for blk in self.layers:
                if blk.is_sliding:
                    blk.k_sconv.zero_()
                    blk.v_sconv.zero_()
                blk.post_attn_sconv.zero_()
                blk.post_mlp_sconv.zero_()
        g = torch.Generator(device="cpu")
        g.manual_seed(seed + 77777)
        if hasattr(self, "hc_groups"):
            for m in self.hc_groups:
                m.proj.normal_(mean=0.0, std=m.init_std, generator=g)
                m.alpha.fill_(m.alpha_init)
                m.bias.zero_()
        if hasattr(self, "mhc_maps"):
            for m in self.mhc_maps:
                m.reset_parameters()

    def _attn_branch(self, blk, qh, kh, vh, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, _ = meta
        N = qh.shape[0]
        H, KV, hd, d_rel = blk.H, blk.KV, blk.hd, blk.d_rel
        sc = self.sconv_scale

        if blk.is_sliding:
            q_in = k_in = v_in = IM.rms_norm_f32(qh, blk.input_layernorm, blk.eps)
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, H, hd)
            q = IM.scaled_l2_clip(q_raw, blk.q_scale.view(H, hd), blk.qk_clip)
            k_raw = F.linear(k_in, blk.k_proj.weight)
            k_conv = sconv_scaled(k_raw, blk.k_sconv, same1, same2, same3, sc).view(N, KV, hd)
            k = IM.l2_clip(k_conv, blk.qk_clip)
            v_raw = F.linear(v_in, blk.v_proj.weight)
            v_conv = sconv_scaled(v_raw, blk.v_sconv, same1, same2, same3, sc).view(N, KV, hd)
            v = IM.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, H, d_rel)
            rel_states = IM.scaled_l2_clip(rel_raw, blk.rel_scale.view(H, d_rel), blk.rel_clip)
        else:
            q_in = IM.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps)
            k_in = IM.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps)
            v_in = IM.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps)
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, H, hd)
            q = IM.scaled_l2_clip(q_raw, blk.q_scale.view(H, hd), blk.qk_clip) * ls
            k_raw = F.linear(k_in, blk.k_proj.weight)
            k_conv = IM.dynamic_sconv(
                k_raw, k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            k = IM.l2_clip(k_conv, blk.qk_clip)
            v_raw = F.linear(v_in, blk.v_proj.weight)
            v_conv = IM.dynamic_sconv(
                v_raw, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            v = IM.unweighted_rms_norm_f32(v_conv, blk.eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, H, d_rel)
            rel_states = IM.scaled_l2_clip(rel_raw, blk.rel_scale.view(H, d_rel), blk.rel_clip) * ls

        attn_out = inkling_attn_batched(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, blk.is_sliding, blk.window, blk.rel_ext, self.c["seq_len"],
        )
        if self.xsa_mode == "all" or (self.xsa_mode == "full" and not blk.is_sliding):
            attn_out = xsa_exclude(attn_out, v)

        gate = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        gated = attn_out.reshape(N, -1) * gate
        return sconv_scaled(F.linear(gated, blk.o_proj.weight), blk.post_attn_sconv, same1, same2, same3, sc)

    def _mlp_branch(self, blk, m_in, meta):
        _, _, _, same1, same2, same3, _ = meta
        sc = self.sconv_scale
        h_mlp = IM.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps)
        g_mlp = F.linear(h_mlp, blk.gate_proj.weight)
        u_mlp = F.linear(h_mlp, blk.up_proj.weight)
        act_mlp = IM.softcap(g_mlp, blk.gate_cap) * torch.sigmoid(g_mlp) * IM.softcap(u_mlp, blk.up_cap)
        return sconv_scaled(F.linear(act_mlp, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3, sc)

    def _ar(self, normed_blocks, partial, query, eps):
        if self.depth_heads == 1:
            return IM._BLOCK_AR(normed_blocks, partial, query, eps)
        return mh_block_attn_res(normed_blocks, partial, query, eps, self.depth_heads)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0):
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = IM.build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        x_emb = self.embed(ids)
        h0 = IM.rms_norm_f32(x_emb, self.embed_norm, eps)

        if self.res_mode == "attnres":
            hidden_states = h0
            normed_blocks = []
            for blk in self.layers:
                if blk.is_sliding:
                    h_in = hidden_states if blk.attn_res_query is None else self._ar(
                        normed_blocks, hidden_states, blk.attn_res_query, blk.eps
                    )
                    qh = kh = vh = h_in
                else:
                    if blk.attn_res_query is None:
                        qh = kh = vh = hidden_states
                    else:
                        qh, kh, vh = self._ar(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
                a_f32 = self._attn_branch(blk, qh, kh, vh, meta)
                if blk.is_block_boundary:
                    normed_br = IM.unweighted_rms_norm_f32(hidden_states, blk.eps)
                    normed_blocks = [*normed_blocks, normed_br]
                    residual = a_f32
                else:
                    residual = hidden_states + a_f32
                m_in = self._ar(normed_blocks, residual, blk.mlp_res_query, blk.eps)
                m_f32 = self._mlp_branch(blk, m_in, meta)
                hidden_states = residual + m_f32

            final_h = self._ar(normed_blocks, hidden_states, self.final_input_query, eps)
            return IM.rms_norm_f32(final_h, self.norm, eps)

        elif self.res_mode == "simplehc":
            S = self.hc_streams
            streams = h0.unsqueeze(1).expand(n_toks, S, -1).contiguous()
            k_sub = 0
            for grp in self.hc_groups:
                pre, post = grp(streams, eps)  # [N, sz, S]
                base = torch.einsum("nks,nsd->nkd", pre, streams)
                outs = []
                for a in range(grp.size):
                    u = base[:, a]
                    if a > 0:
                        corr = (pre[:, a : a + 1, :] * post[:, :a, :]).sum(dim=-1)  # [N, a]
                        for b_idx, out_b in enumerate(outs):
                            u = u + corr[:, b_idx : b_idx + 1] * out_b
                    blk = self.layers[k_sub // 2]
                    out_a = self._attn_branch(blk, u, u, u, meta) if (k_sub % 2 == 0) else self._mlp_branch(blk, u, meta)
                    outs.append(out_a)
                    k_sub += 1
                streams = streams + torch.einsum("nks,nkd->nsd", post, torch.stack(outs, dim=1))
            return IM.rms_norm_f32(streams.sum(dim=1), self.norm, eps)

        elif self.res_mode == "mhc":
            S = self.hc_streams
            streams = h0.unsqueeze(1).expand(n_toks, S, -1).contiguous()
            for k_sub, mhc in enumerate(self.mhc_maps):
                u, mixed, post = mhc.read(streams, eps)
                blk = self.layers[k_sub // 2]
                out_k = self._attn_branch(blk, u, u, u, meta) if (k_sub % 2 == 0) else self._mlp_branch(blk, u, meta)
                streams = mhc.write(mixed, out_k, post)
            return IM.rms_norm_f32(streams.sum(dim=1), self.norm, eps)

        elif self.res_mode == "hc_attnres":
            # Hybrid 4-Stream SimpleHC + Cross-Depth BlockAttnRes
            S = self.hc_streams
            streams = h0.unsqueeze(1).expand(n_toks, S, -1).contiguous()
            normed_blocks = []
            k_sub = 0
            for grp in self.hc_groups:
                # Archive normalized group-entry state into BlockAttnRes history
                normed_br = IM.unweighted_rms_norm_f32(streams.mean(dim=1), eps)
                pre, post = grp(streams, eps)
                base = torch.einsum("nks,nsd->nkd", pre, streams)
                outs = []
                for a in range(grp.size):
                    u = base[:, a]
                    if a > 0:
                        corr = (pre[:, a : a + 1, :] * post[:, :a, :]).sum(dim=-1)
                        for b_idx, out_b in enumerate(outs):
                            u = u + corr[:, b_idx : b_idx + 1] * out_b
                    blk = self.layers[k_sub // 2]
                    if k_sub % 2 == 0:
                        if blk.attn_res_query is None:
                            qh = kh = vh = u
                        elif blk.is_sliding:
                            qh = kh = vh = self._ar(normed_blocks, u, blk.attn_res_query, blk.eps)
                        else:
                            qh, kh, vh = self._ar(normed_blocks, u, blk.attn_res_query, blk.eps)
                        if blk.is_block_boundary:
                            normed_blocks = [*normed_blocks, normed_br]
                        out_a = self._attn_branch(blk, qh, kh, vh, meta)
                    else:
                        m_in = self._ar(normed_blocks, u, blk.mlp_res_query, blk.eps)
                        out_a = self._mlp_branch(blk, m_in, meta)
                    outs.append(out_a)
                    k_sub += 1
                streams = streams + torch.einsum("nks,nkd->nsd", post, torch.stack(outs, dim=1))
            final_h = self._ar(normed_blocks, streams.mean(dim=1), self.final_input_query, eps)
            return IM.rms_norm_f32(final_h, self.norm, eps)

        raise ValueError(f"Unknown res_mode={self.res_mode}")

    def head_weight(self) -> torch.Tensor:
        return self.lm_head.weight


STAGE7_ARMS = [
    ("U0_ctrl_ink1p", dict(res_mode="attnres", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="none", unit_sconv=False)),
    ("U1_simplehc", dict(res_mode="simplehc", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="none", unit_sconv=False)),
    ("U2_mhc", dict(res_mode="mhc", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="none", unit_sconv=False)),
    ("U3_mhattnres_b3", dict(res_mode="attnres", n_layers_per_attn_res_block=3, depth_heads=4, xsa_mode="none", unit_sconv=False)),
    ("U3b_full_ar_b1", dict(res_mode="attnres", n_layers_per_attn_res_block=1, depth_heads=1, xsa_mode="none", unit_sconv=False)),
    ("U4_mhattnres_b1", dict(res_mode="attnres", n_layers_per_attn_res_block=1, depth_heads=4, xsa_mode="none", unit_sconv=False)),
    ("U5_hc_attnres", dict(res_mode="hc_attnres", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="none", unit_sconv=False)),
    ("U6_xsa_full", dict(res_mode="attnres", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="full", unit_sconv=False)),
    ("U7_xsa_all", dict(res_mode="attnres", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="all", unit_sconv=False)),
    ("U8_unit_sconv", dict(res_mode="attnres", n_layers_per_attn_res_block=3, depth_heads=1, xsa_mode="none", unit_sconv=True)),
]


def run_stage7_worker(task, *, after_update=None, rich_draws=4, observe_batch=None):
    arm_name, arm_kw, ds = task
    if isinstance(ds, bytes):
        ds = pickle.loads(ds)
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    seed = ds["seed"]
    torch.manual_seed(seed)

    T = ds["train_ids"].shape[1]
    cfg = dict(
        vocab=ds["vocab"],
        hidden=64,
        inter=192,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=T,
        sliding_window_size=32,
        d_rel=8,
        rel_extent=32,
        sconv_kernel_size=4,
        sconv_init_std=0.02,
        loop_start=3,
        loop_end=3,
        loop_num_passes=1,
        loop_gate_rank=8,
        qk_l2_clip_threshold=8.0,
        rel_l2_clip_threshold=5.66,
        log_scaling_n_floor=32,
        log_scaling_alpha=0.2,
        mlp_gate_softcap=10.0,
        mlp_up_softcap=16.0,
        eps=1e-6,
        checkpoint_loop=False,
        **arm_kw,
    )
    model = Stage7NoLoopModel(cfg)
    model.init_weights(seed)
    opt = MuonH(model)

    steps = 110  # Higher step budget since 1-pass runs ~2x faster than 3-pass
    B = 6
    if not 0 <= rich_draws <= B:
        raise ValueError("rich_draws must be between zero and batch size")
    eos_id = ds["eos_id"]
    rng = np.random.default_rng(seed + 12345)
    rich_idx = ds["rich_idx"].numpy()
    all_idx = ds["all_idx"].numpy()

    step0_loss = None
    for step in range(steps):
        model.train()
        pick_rich = rng.choice(rich_idx, size=rich_draws, replace=len(rich_idx) < rich_draws)
        pick_any = rng.choice(all_idx, size=B - rich_draws, replace=False)
        b_idx = np.concatenate([pick_rich, pick_any])
        ids_2d = ds["train_ids"][b_idx]
        w_2d = ds["train_w"][b_idx]

        if observe_batch is not None:
            observe_batch(b_idx, ids_2d, w_2d)

        cuts = [0]
        for b in range(B):
            base = b * T
            eos_pos = (ids_2d[b, :-1] == eos_id).nonzero(as_tuple=False).flatten().tolist()
            for p in eos_pos:
                cuts.append(base + p + 1)
            cuts.append(base + T)
        cu = torch.tensor(sorted(set(cuts)), dtype=torch.int32)

        opt.adam.zero_grad(set_to_none=False)
        for p in opt.muon:
            p.grad = None
        opt.head.grad = None

        h = model.hidden(ids_2d.flatten(), cu, T).view(B, T, -1)
        W = model.head_weight()
        logits = h[:, :-1, :] @ W.t()
        tgt = ids_2d[:, 1:]
        wt = w_2d[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view(B, T - 1)
        not_eos = (ids_2d[:, :-1] != eos_id).float()
        eff_w = wt * not_eos
        loss = (nll * eff_w).sum() / eff_w.sum().clamp(min=1.0)
        if step == 0:
            step0_loss = float(loss.item())
        loss.backward()

        warm = min(1.0, (step + 1) / 10.0)
        fac = warm * lr_factor(step, steps, decay=0.75)
        opt.step(lr=0.016 * fac, adam_lr=0.007 * fac)
        if after_update is not None:
            after_update(step + 1, model)

    seen_bpb = eval_tool_args_bpb(model, ds["seen_windows"], ds["bos_id"], ds["eos_id"])
    unseen_bpb = eval_tool_args_bpb(model, ds["unseen_windows"], ds["bos_id"], ds["eos_id"])

    model.eval()
    test_ids = ds["unseen_windows"][0][0].unsqueeze(0)
    cu1 = torch.tensor([0, T], dtype=torch.int32)
    with torch.no_grad():
        out1 = model.hidden(test_ids.flatten(), cu1, T) @ model.head_weight().t()
        other_ids = ds["unseen_windows"][1][0].unsqueeze(0)
        _ = model.hidden(other_ids.flatten(), cu1, T)
        out2 = model.hidden(test_ids.flatten(), cu1, T) @ model.head_weight().t()
        stateless_diff = float((out1 - out2).abs().max().item())

        half = T // 2
        alt_ids = test_ids.clone()
        alt_ids[0, half:] = (alt_ids[0, half:] + 13) % (ds["vocab"] - 2)
        out_alt = model.hidden(alt_ids.flatten(), cu1, T) @ model.head_weight().t()
        causal_diff = float((out1[:half] - out_alt[:half]).abs().max().item())

    return {
        "seed": seed,
        "arm": arm_name,
        "step0_loss": step0_loss,
        "seen_bpb": seen_bpb,
        "unseen_bpb": unseen_bpb,
        "mem_gap": unseen_bpb - seen_bpb,
        "stateless_diff": stateless_diff,
        "causal_diff": causal_diff,
        "phys_params": sum(p.numel() for p in model.parameters()),
        "wall_s": time.perf_counter() - t0,
    }


def main():
    t_start = time.perf_counter()
    all_seeds = [101, 202, 303, 404]
    repo_map = load_repo_grouped_sessions(max_repos=96, max_per_repo=3)
    datasets = {sd: build_seed_dataset(repo_map, sd, T=128) for sd in all_seeds}

    # Ordinary pickle uses byte payloads rather than a shared-memory FD per tensor.
    payloads = {s: pickle.dumps(ds, protocol=5) for s, ds in datasets.items()}
    tasks = [(arm_name, arm_kw, payloads[sd]) for sd in all_seeds for arm_name, arm_kw in STAGE7_ARMS]
    workers = min(len(tasks), max(1, int(os.environ.get('STAGE7_WORKERS', '4'))))
    print(f"Launching {len(tasks)} Stage-7 trials with {workers} CPU workers...", flush=True)

    by_arm = {arm_name: {} for arm_name, _ in STAGE7_ARMS}
    ctx = mp.get_context("spawn")
    runs = []
    with ctx.Pool(processes=workers) as pool:
        for r in pool.imap_unordered(run_stage7_worker, tasks):
            with open(os.path.join(os.path.dirname(__file__), "progress.jsonl"), "a") as f:
                print(json.dumps(r), file=f)
            runs.append(r)
            by_arm[r["arm"]][r["seed"]] = r
            print(
                f"  [done {len(runs):2d}/{len(tasks)}] seed={r['seed']} {r['arm']:<18s} "
                f"unseen={r['unseen_bpb']:.4f} seen={r['seen_bpb']:.4f} "
                f"gap={r['mem_gap']:+.4f} step0={r['step0_loss']:.5f} "
                f"stateless={r['stateless_diff']:.1e} causal={r['causal_diff']:.1e} ({r['wall_s']:.1f}s)",
                flush=True,
            )

    ctrl = by_arm["U0_ctrl_ink1p"]
    summary = []
    print("\n=== STAGE-7 4-SEED REPO-DISJOINT SUMMARY (1-PASS INKLING 2 MINI) ===", flush=True)
    print(
        f"{'Arm':<18s} {'UnseenBPB':>10s} {'dUnseen':>9s} {'Wins':>6s} {'SeenBPB':>9s} "
        f"{'dSeen':>9s} {'MemGap':>8s} {'Step0Diff':>10s} {'MaxDiff':>9s}",
        flush=True,
    )
    for arm_name, _ in STAGE7_ARMS:
        arm_d = by_arm[arm_name]
        u_vals = [arm_d[s]["unseen_bpb"] for s in all_seeds]
        s_vals = [arm_d[s]["seen_bpb"] for s in all_seeds]
        du_vals = [arm_d[s]["unseen_bpb"] - ctrl[s]["unseen_bpb"] for s in all_seeds]
        ds_vals = [arm_d[s]["seen_bpb"] - ctrl[s]["seen_bpb"] for s in all_seeds]
        wins = sum(1 for d in du_vals if d < 0.0)
        s0_diff = max(abs(arm_d[s]["step0_loss"] - ctrl[s]["step0_loss"]) for s in all_seeds)
        max_sc_diff = max(max(arm_d[s]["stateless_diff"], arm_d[s]["causal_diff"]) for s in all_seeds)
        row = {
            "arm": arm_name,
            "mean_unseen_bpb": float(np.mean(u_vals)),
            "delta_unseen_bpb": float(np.mean(du_vals)),
            "per_seed_delta_unseen": {str(s): float(arm_d[s]["unseen_bpb"] - ctrl[s]["unseen_bpb"]) for s in all_seeds},
            "unseen_wins": f"{wins}/4",
            "mean_seen_bpb": float(np.mean(s_vals)),
            "delta_seen_bpb": float(np.mean(ds_vals)),
            "mean_mem_gap": float(np.mean([arm_d[s]["mem_gap"] for s in all_seeds])),
            "step0_max_diff": float(s0_diff),
            "max_stateless_or_causal_diff": float(max_sc_diff),
            "phys_params": arm_d[all_seeds[0]]["phys_params"],
        }
        summary.append(row)
        print(
            f"{arm_name:<18s} {row['mean_unseen_bpb']:10.5f} {row['delta_unseen_bpb']:+9.5f} "
            f"{row['unseen_wins']:>6s} {row['mean_seen_bpb']:9.5f} {row['delta_seen_bpb']:+9.5f} "
            f"{row['mean_mem_gap']:+8.5f} {row['step0_max_diff']:10.2e} {row['max_stateless_or_causal_diff']:9.1e}",
            flush=True,
        )

    out_path = os.path.join(os.path.dirname(__file__), "results_stage7_noloop_hc_xsa_4seed.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "total_wall_s": time.perf_counter() - t_start,
                "seeds": all_seeds,
                "summary": summary,
                "runs": runs,
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out_path} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
