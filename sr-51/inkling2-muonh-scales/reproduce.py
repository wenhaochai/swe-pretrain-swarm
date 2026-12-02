"""Inkling 2 Mini x MuonH locked-scale mismatches: 8-arm, two-seed held-TRAIN <tool_args> BPB ablation.

Under speedrun's norm-preserving MuonH (norm_preserving(P, newton_schulz(U), lr)), every 2-D matrix inside
Inkling 2 Mini maintains a strictly frozen Frobenius norm ||P||_F across all training updates, locking three
t=0 initialization scale mismatches from /opt/start/arch/inkling_2_mini/model.py:
  1. Sliding-visit key 1/sqrt(5) attenuation (20/24 visits): k_sconv taps initialize at std=0.02 (Var(conv(k)+k)=1.0016),
     yet static_sconv divides by sqrt(5)=2.236 while ||W_k||_F is frozen, shrinking k_l2 by 2.24x and qk_std to ~0.44
     (less than half of sinks_std ~ 0.98). Replacing l2_clip(k_conv, qk_clip) with unweighted_rms_norm_f32(k_conv, eps)
     (matching v) restores unit key RMS across all 24 visits with 0 extra parameters.
  2. 6.2x RMS (38x variance) MLP-vs-Attention sublayer imbalance inside every 3-layer BlockAttnRes chunk: softmax
     averaging + sink + sigmoid o_gate shrink RMS(a_f32) ~6.2x below RMS(m_f32), so attention contributes ~2.5% vs
     MLP's ~97.5% of intra-block state variance under frozen ||o_proj||_F and ||down_proj||_F.
  3. embed_norm eps=1e-6 collision with std=1/D embedding initialization (Var(embed)=3.715e-6 at D=512 -> 27% eps floor)
     and redundant sphere projection immediately before Block 0's input_layernorm and unweighted_rms_norm_f32.
"""
import os

os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
INKLING_DIR = Path('/opt/start/arch/inkling_2_mini')
sys.path[:0] = [str(INKLING_DIR), '/task']

import model as IM
import train as IT
from nanotb import score, bpb
from nanotb.appl import decode_offsets

MAX_WORKERS = 4  # Strictly respect 4-vCPU container share (cpu_millis=4000)

EXPECTED_BATCH_SHA = {
    0: 'f1d5180ec3fc14be079d47535a3e09177bfc59e3efce85ae6d4edd62914019b0',
    1: '74398c659244efdcf6284e9360847241b53549ea784f1a9b9172bf96973c161a',
}


def sample_pairs(toks, offsets, excluded, vocab, seed, limit=2**22, window=4096):
    """Equal inclusion probability per eligible start, proportional to document length (train-time only)."""
    rng = np.random.default_rng(seed)
    ids = np.array([i for i, (a, b) in enumerate(offsets) if i not in excluded and b - a > 1], dtype=np.int64)
    if not len(ids) or limit <= 0:
        return np.empty(0, dtype=np.int64)
    lens = offsets[ids, 1] - offsets[ids, 0] - 1
    full = int(lens.sum()) <= limit
    if not full:
        ends = np.cumsum(lens)
    out = np.empty(min(limit, int(lens.sum())), dtype=np.int64)
    used = 0
    it = 0
    while used < len(out):
        if full:
            j = it
            it += 1
        else:
            j = np.searchsorted(ends, rng.integers(int(ends[-1])), side='right')
        a = int(offsets[ids[j], 0])
        m = int(lens[j])
        n = m if full else min(window, len(out) - used)
        if full:
            at = np.arange(m, dtype=np.int64)
        else:
            at = (rng.integers(m) + np.arange(n, dtype=np.int64)) % m
        x = toks[a + at].astype(np.int64)
        y = toks[a + at + 1].astype(np.int64)
        if x.min() < 0 or y.min() < 0 or x.max() >= vocab or y.max() >= vocab:
            raise ValueError('token ID outside fitted vocabulary')
        out[used:used + n] = x * vocab + y
        used += n
    return out

INKLING_D64_CFG = dict(
    IM.CONFIG,
    hidden=64,
    inter=84,
    layers=12,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    heads=3,
    kv_heads=1,
    head_dim=16,
    sliding_window_size=64,
    d_rel=8,
    rel_extent=64,
    loop_gate_rank=8,
    seq_len=128,
    checkpoint_loop=False,
)

ARMS = [
    (
        'base_asym23_indep',
        dict(k_rms_norm=False, o_scale=1.0, down_scale=1.0, free_embed_xD=False, sconv_unit_gain=False),
    ),
    (
        'k_rms_norm',
        dict(k_rms_norm=True, o_scale=1.0, down_scale=1.0, free_embed_xD=False, sconv_unit_gain=False),
    ),
    (
        'o_proj_2x',
        dict(k_rms_norm=False, o_scale=2.0, down_scale=1.0, free_embed_xD=False, sconv_unit_gain=False),
    ),
    (
        'down_proj_half',
        dict(k_rms_norm=False, o_scale=1.0, down_scale=0.5, free_embed_xD=False, sconv_unit_gain=False),
    ),
    (
        'sublayer_bal_2x_half',
        dict(k_rms_norm=False, o_scale=2.0, down_scale=0.5, free_embed_xD=False, sconv_unit_gain=False),
    ),
    (
        'free_embed_xD',
        dict(k_rms_norm=False, o_scale=1.0, down_scale=1.0, free_embed_xD=True, sconv_unit_gain=False),
    ),
    (
        'sconv_unit_gain',
        dict(k_rms_norm=False, o_scale=1.0, down_scale=1.0, free_embed_xD=False, sconv_unit_gain=True),
    ),
    (
        'combo_krn_bal_free',
        dict(k_rms_norm=True, o_scale=2.0, down_scale=0.5, free_embed_xD=True, sconv_unit_gain=False),
    ),
]
ARM_DICT = dict(ARMS)


def apply_asym23_head(raw: torch.Tensor, bias: torch.Tensor):
    unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
    logits = 23.0 * unit + bias
    jac = (23.0 / 7.5) * unit * (1.0 - unit)
    return logits, jac


def ce_chunk_asym23(h, W, tgt, w, inv_n, out, bias: torch.Tensor):
    raw = (h @ W.t()).float()
    logits, jac = apply_asym23_head(raw, bias)
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1.0
    p.mul_(jac)
    out.copy_((p * (w * inv_n)[:, None]).to(out.dtype))
    return loss


def static_sconv_scaled(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gain: float,
) -> torch.Tensor:
    xf = x.float()
    wf = w.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * gain).to(x.dtype)


class ScaledBlock(IM.Block):
    def __init__(self, c: dict, layer_idx: int, k_rms_norm: bool, sconv_gain: float):
        super().__init__(c, layer_idx)
        self.use_k_rms_norm = k_rms_norm
        self.sconv_gain = sconv_gain

    def _norm_k(self, k_conv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.use_k_rms_norm:
            return IM.unweighted_rms_norm_f32(k_conv, self.eps).to(dtype)
        return IM.l2_clip(k_conv, self.qk_clip)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        N = hidden_states.shape[0]

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else IM._BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = IM.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = IM.rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = IM.rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = IM.rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)

            q_raw = F.linear(q_in, self.q_proj.weight.to(torch.bfloat16)).view(N, self.H, self.hd)
            q = IM.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip)

            k_raw = F.linear(k_in, self.k_proj.weight.to(torch.bfloat16))
            k_conv = static_sconv_scaled(k_raw, self.k_sconv, same1, same2, same3, self.sconv_gain).view(
                N, self.KV, self.hd
            )
            k = self._norm_k(k_conv, q_in.dtype)

            v_raw = F.linear(v_in, self.v_proj.weight.to(torch.bfloat16))
            v_conv = static_sconv_scaled(v_raw, self.v_sconv, same1, same2, same3, self.sconv_gain).view(
                N, self.KV, self.hd
            )
            v = IM.unweighted_rms_norm_f32(v_conv, self.eps).to(q_in.dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(torch.bfloat16)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(torch.bfloat16)).view(N, self.H, self.d_rel)
            rel_states = IM.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip)
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = IM._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = IM.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = IM.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = IM.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)

            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, self.q_proj.weight.to(torch.bfloat16)).view(N, self.H, self.hd)
            q = (IM.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(
                q_in.dtype
            )

            k_raw = F.linear(k_in, self.k_proj.weight.to(torch.bfloat16))
            k_conv = IM.dynamic_sconv(
                k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            k = self._norm_k(k_conv, q_in.dtype)

            v_raw = F.linear(v_in, self.v_proj.weight.to(torch.bfloat16))
            v_conv = IM.dynamic_sconv(
                v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            v = IM.unweighted_rms_norm_f32(v_conv, self.eps).to(q_in.dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(torch.bfloat16)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(torch.bfloat16)).view(N, self.H, self.d_rel)
            rel_states = (
                IM.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls
            ).to(q_in.dtype)

        if IM._HAS_TRITON and q.is_cuda:
            attn_out = IM._InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = IM.inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        gate_o = torch.sigmoid(F.linear(q_in, self.o_gate_proj.weight.to(torch.bfloat16)).float())
        gated_o = (attn_out.reshape(N, -1).float() * gate_o).to(q_in.dtype)
        proj_o = F.linear(gated_o, self.o_proj.weight.to(torch.bfloat16))
        a_f32 = static_sconv_scaled(proj_o, self.post_attn_sconv, same1, same2, same3, self.sconv_gain).float()

        if self.is_block_boundary:
            normed_br = IM.unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = IM._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])

        h_mlp = IM.rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(torch.bfloat16)
        gate_m = F.linear(h_mlp, self.gate_proj.weight.to(torch.bfloat16)).float()
        up_m = F.linear(h_mlp, self.up_proj.weight.to(torch.bfloat16)).float()
        act_m = (
            IM.softcap(gate_m, self.gate_cap) * torch.sigmoid(gate_m) * IM.softcap(up_m, self.up_cap)
        ).to(torch.bfloat16)
        out_m = F.linear(act_m, self.down_proj.weight.to(torch.bfloat16))
        m_f32 = static_sconv_scaled(out_m, self.post_mlp_sconv, same1, same2, same3, self.sconv_gain).float()

        return (residual + m_f32).to(dtype), normed_br


class ScaledInkling2Mini(IM.Inkling2Mini):
    def __init__(self, c: dict, arm_cfg: dict):
        super().__init__(c)
        self.arm_cfg = dict(arm_cfg)
        sconv_std = self.c.get('sconv_init_std', 0.02)
        if self.arm_cfg['sconv_unit_gain']:
            sconv_gain = 1.0 / math.sqrt(1.0 + 4.0 * (sconv_std ** 2))
        else:
            sconv_gain = 1.0 / math.sqrt(5.0)
        self.sconv_gain = sconv_gain
        self.layers = nn.ModuleList(
            [ScaledBlock(self.c, i, self.arm_cfg['k_rms_norm'], sconv_gain) for i in range(self.c['layers'])]
        )

    @torch.no_grad()
    def init_weights_scaled(self, seed: int):
        super().init_weights(seed)
        D = self.c['hidden']
        # Always apply verified #1 indep_head initialization (seed + 10007) after stock RNG stream finishes
        g_head = torch.Generator(device=self.lm_head.weight.device).manual_seed(seed + 10007)
        z_h = torch.empty_like(self.lm_head.weight)
        nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
        self.lm_head.weight.copy_(z_h / math.sqrt(D))

        o_scale = float(self.arm_cfg['o_scale'])
        down_scale = float(self.arm_cfg['down_scale'])
        for blk in self.layers:
            if o_scale != 1.0:
                blk.o_proj.weight.mul_(o_scale)
            if down_scale != 1.0:
                blk.down_proj.weight.mul_(down_scale)

    def _embed_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        if self.arm_cfg['free_embed_xD']:
            D = float(self.c['hidden'])
            return (self.embed(ids).float() * (D * self.embed_norm.float())).to(torch.bfloat16)
        return IM.rms_norm(self.embed(ids), self.embed_norm, self.c['eps']).to(torch.bfloat16)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        n_passes = self.c['loop_num_passes'] if num_passes is None else int(num_passes)
        eps = self.c['eps']
        doc_start, doc_end, log_scale, same1, same2, same3 = IM.build_doc_meta(
            cu_seqlens, ids.numel(), self.c['log_scaling_n_floor'], self.c['log_scaling_alpha']
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        hidden_states = self._embed_hidden(ids)
        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c['loop_start'], self.c['loop_end']

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = IM.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = IM._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return IM.rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


@torch.no_grad()
def measure_t0_scales(net: ScaledInkling2Mini, probe_ids: torch.Tensor) -> dict:
    n = int(probe_ids.numel())
    cu = torch.tensor([0, n], dtype=torch.int32)
    doc_start, doc_end, log_scale, same1, same2, same3 = IM.build_doc_meta(
        cu, n, net.c['log_scaling_n_floor'], net.c['log_scaling_alpha']
    )
    emb_h = net._embed_hidden(probe_ids)
    emb_rms = float(emb_h.float().pow(2).mean().sqrt().item())

    blk0 = net.layers[0]
    q_in = IM.rms_norm_f32(emb_h, blk0.input_layernorm, blk0.eps).to(emb_h.dtype)
    q_raw = F.linear(q_in, blk0.q_proj.weight.to(torch.bfloat16)).view(n, blk0.H, blk0.hd)
    q = IM.scaled_l2_clip(q_raw, blk0.q_scale.view(blk0.H, blk0.hd), blk0.qk_clip)
    k_raw = F.linear(q_in, blk0.k_proj.weight.to(torch.bfloat16))
    k_conv = static_sconv_scaled(k_raw, blk0.k_sconv, same1, same2, same3, blk0.sconv_gain).view(
        n, blk0.KV, blk0.hd
    )
    k = blk0._norm_k(k_conv, q_in.dtype)
    v_raw = F.linear(q_in, blk0.v_proj.weight.to(torch.bfloat16))
    v_conv = static_sconv_scaled(v_raw, blk0.v_sconv, same1, same2, same3, blk0.sconv_gain).view(
        n, blk0.KV, blk0.hd
    )
    v = IM.unweighted_rms_norm_f32(v_conv, blk0.eps).to(q_in.dtype)
    sinks = F.linear(q_in, blk0.sink_proj.weight.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, blk0.rel_linear.weight.to(torch.bfloat16)).view(n, blk0.H, blk0.d_rel)
    rel_states = IM.scaled_l2_clip(rel_raw, blk0.rel_scale.view(blk0.H, blk0.d_rel), blk0.rel_clip)

    rep = blk0.H // blk0.KV
    qk = torch.einsum('qhd,khd->hqk', q.float(), k.float().repeat_interleave(rep, dim=1)) * (blk0.hd ** -0.5)
    attn_out = IM.inkling_attn_ref(
        q, k, v, rel_states, blk0.rel_proj.weight, sinks, cu, blk0.is_sliding, blk0.window, blk0.rel_ext
    )
    gate_o = torch.sigmoid(F.linear(q_in, blk0.o_gate_proj.weight.to(torch.bfloat16)).float())
    gated_o = (attn_out.reshape(n, -1).float() * gate_o).to(q_in.dtype)
    proj_o = F.linear(gated_o, blk0.o_proj.weight.to(torch.bfloat16))
    a_f32 = static_sconv_scaled(proj_o, blk0.post_attn_sconv, same1, same2, same3, blk0.sconv_gain).float()

    normed_br = IM.unweighted_rms_norm_f32(emb_h, blk0.eps).to(emb_h.dtype)
    m_in = IM._BLOCK_AR([normed_br], a_f32, blk0.mlp_res_query, blk0.eps)
    h_mlp = IM.rms_norm_f32(m_in, blk0.post_attention_layernorm, blk0.eps).to(torch.bfloat16)
    gate_m = F.linear(h_mlp, blk0.gate_proj.weight.to(torch.bfloat16)).float()
    up_m = F.linear(h_mlp, blk0.up_proj.weight.to(torch.bfloat16)).float()
    act_m = (
        IM.softcap(gate_m, blk0.gate_cap) * torch.sigmoid(gate_m) * IM.softcap(up_m, blk0.up_cap)
    ).to(torch.bfloat16)
    out_m = F.linear(act_m, blk0.down_proj.weight.to(torch.bfloat16))
    m_f32 = static_sconv_scaled(out_m, blk0.post_mlp_sconv, same1, same2, same3, blk0.sconv_gain).float()

    a_rms = float(a_f32.pow(2).mean().sqrt().item())
    m_rms = float(m_f32.pow(2).mean().sqrt().item())
    return dict(
        t0_emb_out_rms=emb_rms,
        t0_slide_k_l2=float(k.float().norm(dim=-1).mean().item()),
        t0_slide_qk_std=float(qk.std().item()),
        t0_slide_sinks_std=float(sinks.std().item()),
        t0_slide_a_rms=a_rms,
        t0_slide_m_rms=m_rms,
        t0_m_over_a_rms=float(m_rms / max(a_rms, 1e-12)),
    )


def verify():
    c_tiny = dict(
        INKLING_D64_CFG,
        vocab=96,
        hidden=32,
        inter=48,
        heads=2,
        kv_heads=1,
        head_dim=16,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=16,
        loop_gate_rank=4,
        seq_len=32,
    )
    # 1. Exact bit-for-bit equivalence of base_asym23_indep with stock Inkling2Mini + indep_head
    ref = IM.Inkling2Mini(c_tiny)
    ref.init_weights(11)
    with torch.no_grad():
        g_head = torch.Generator(device=ref.lm_head.weight.device).manual_seed(11 + 10007)
        z_h = torch.empty_like(ref.lm_head.weight)
        nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
        ref.lm_head.weight.copy_(z_h / math.sqrt(c_tiny['hidden']))

    base = ScaledInkling2Mini(c_tiny, ARM_DICT['base_asym23_indep'])
    base.init_weights_scaled(11)

    for (k1, p1), (k2, p2) in zip(ref.named_parameters(), base.named_parameters()):
        assert k1 == k2 and torch.equal(p1, p2), k1

    ids = torch.randint(0, 96, (32,))
    cu = torch.tensor([0, 17, 32], dtype=torch.int32)
    h_ref = ref.hidden(ids, cu, 17)
    h_base = base.hidden(ids, cu, 17)
    assert torch.equal(h_ref, h_base), (h_ref.float() - h_base.float()).abs().max().item()

    loss_ref = (h_ref.float() @ ref.lm_head.weight.t()).pow(2).mean()
    loss_base = (h_base.float() @ base.lm_head.weight.t()).pow(2).mean()
    loss_ref.backward()
    loss_base.backward()
    for (k1, p1), (k2, p2) in zip(ref.named_parameters(), base.named_parameters()):
        assert torch.equal(p1.grad, p2.grad), (k1, (p1.grad - p2.grad).abs().max().item())

    # 2. Verify every arm builds cleanly with identical parameter counts and expected t=0 scale shifts
    exp_counts = ref.param_counts()
    probe = torch.randint(0, 96, (24,))
    s_base = measure_t0_scales(base.eval(), probe)
    for name, acfg in ARMS:
        m = ScaledInkling2Mini(c_tiny, acfg)
        m.init_weights_scaled(11)
        assert m.param_counts() == exp_counts, name
        st = measure_t0_scales(m.eval(), probe)
        if acfg['k_rms_norm']:
            assert abs(st['t0_slide_k_l2'] - math.sqrt(c_tiny['head_dim'])) < 0.05, (name, st)
            assert st['t0_slide_k_l2'] > 2.0 * s_base['t0_slide_k_l2'], (name, st, s_base)
        if acfg['o_scale'] == 2.0 and acfg['down_scale'] == 0.5 and not acfg['k_rms_norm']:
            assert st['t0_m_over_a_rms'] < 0.35 * s_base['t0_m_over_a_rms'], (name, st, s_base)


def _train_arm_worker(task):
    seed, arm_name, arm_cfg, starts, bias_np, probe_np, repo_windows = task
    torch.set_num_threads(1)
    root = Path('/data/train')
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    bias = torch.from_numpy(bias_np).float()

    IT._ce_chunk_c = lambda h, W, tgt, w, inv_n, out: ce_chunk_asym23(h, W, tgt, w, inv_n, out, bias)

    net = ScaledInkling2Mini(INKLING_D64_CFG, arm_cfg)
    net.init_weights_scaled(seed)
    t0_scales = measure_t0_scales(net.eval(), torch.from_numpy(probe_np))
    net.train()

    init_head_fro = float(net.lm_head.weight.float().norm().item())
    init_o0_fro = float(net.layers[0].o_proj.weight.float().norm().item())
    init_d0_fro = float(net.layers[0].down_proj.weight.float().norm().item())

    opt = IT.MuonH(net)
    gw = torch.zeros_like(net.lm_head.weight)
    weights = torch.ones(128, dtype=torch.float32)
    weights[-1] = 0.0
    cu = torch.tensor([0, 128], dtype=torch.int32)
    sha = hashlib.sha256()
    losses = []
    t0 = time.monotonic()

    for step, start in enumerate(starts):
        row = np.asarray(src[start:start + 128], dtype=np.int64)
        assert IM.EOS_ID not in row[:-1]
        sha.update(row.tobytes())
        x = torch.from_numpy(row)
        h = net.hidden(x, cu, 128)
        loss = IT.ChunkedCE.apply(h, net.lm_head.weight, torch.roll(x, -1), weights, 32, gw)
        loss.backward()
        net.lm_head.weight.grad = gw
        factor = IT.lr_factor(step, len(starts))
        opt.step(0.01 * factor, 0.004 * factor)
        net.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0:
            print(f's={seed} {arm_name} step={step + 1} loss16={np.mean(losses[-16:]):.4f}', flush=True)

    assert np.isfinite(losses).all()
    final_head_fro = float(net.lm_head.weight.float().norm().item())
    final_o0_fro = float(net.layers[0].o_proj.weight.float().norm().item())
    final_d0_fro = float(net.layers[0].down_proj.weight.float().norm().item())
    assert abs(final_head_fro - init_head_fro) / init_head_fro < 1e-4
    assert abs(final_o0_fro - init_o0_fro) / init_o0_fro < 1e-4
    assert abs(final_d0_fro - init_d0_fro) / init_d0_fro < 1e-4
    train_s = time.monotonic() - t0

    net.eval()
    t_eval = time.monotonic()
    W_bf16_t = net.lm_head.weight.bfloat16().t().contiguous()
    repo_scaled_bits = []
    with torch.inference_mode():
        for nb, npos, sel_len, cat_x_np, cu_np, max_n, j_all_np, y_all_np in repo_windows:
            x = torch.from_numpy(cat_x_np)
            cu_w = torch.from_numpy(cu_np)
            j = torch.from_numpy(j_all_np)
            y = torch.from_numpy(y_all_np)
            h = net.hidden(x, cu_w, max_n)
            raw = (h[j] @ W_bf16_t).float()
            lg, _ = apply_asym23_head(raw, bias)
            s_bits = float(bpb._bits_of(lg, y).sum())
            seen = int(y.numel())
            assert seen == sel_len
            repo_scaled_bits.append(s_bits * npos / seen)
    eval_s = time.monotonic() - t_eval
    print(f's={seed} {arm_name} eval_done train_s={train_s:.1f} eval_s={eval_s:.1f}', flush=True)

    stats = dict(
        batch_sha256=sha.hexdigest(),
        seconds=train_s,
        eval_seconds=eval_s,
        first16=float(np.mean(losses[:16])),
        last16=float(np.mean(losses[-16:])),
        init_o0_fro=init_o0_fro,
        final_o0_fro=final_o0_fro,
        init_d0_fro=init_d0_fro,
        final_d0_fro=final_d0_fro,
        **t0_scales,
    )
    return arm_name, repo_scaled_bits, stats


def main():
    verify()
    if len(sys.argv) == 2 and sys.argv[1] == '--verify-only':
        print('VERIFY_OK', flush=True)
        return

    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(exist_ok=True)
    torch.set_num_threads(MAX_WORKERS)

    off = np.load(fixture / 'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train')
    alloff = np.load(root / 'offsets.npy', allow_pickle=False)
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    tf = fixture / 'tokenizer/tokenizer.json'
    tok = Tokenizer.from_file(str(tf))
    assert tok.get_vocab_size() <= INKLING_D64_CFG['vocab']

    offlens = np.maximum(0, off[:, 1] - off[:, 0] - 127)
    ends = offlens.cumsum()
    codec = SimpleNamespace(detokenize=lambda ids: tok.decode(ids, skip_special_tokens=False))
    docs = []
    rng_eval = np.random.default_rng(527)
    for idx in np.load(panel / 'eval_ids.npy', allow_pickle=False):
        lo, hi = alloff[idx]
        assert not np.any(off[:, 0] == lo) and src[hi - 1] == IM.EOS_ID
        text = codec.detokenize(src[lo:hi - 1].tolist())
        ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text and IM.EOS_ID not in ids
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        offsets = decode_offsets(codec, ids, text)
        assert offsets is not None
        pos = np.flatnonzero(score.model_output_mask(text, offsets, spans))
        assert len(pos) > 0 and pos[0] > 0
        docs.append((
            ids,
            score.span_bytes(text, spans),
            len(pos),
            np.sort(rng_eval.choice(pos, min(len(pos), 32), replace=False)),
        ))

    probe_np = np.asarray(docs[0][0][:64], dtype=np.int64)
    repo_windows = []
    for ids, nb, npos, sel in docs:
        xs, js, ys = [], [], []
        cu_list = [0]
        max_n = 0
        offset = 0
        for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
            at = sel[(sel >= max(s, lo + 1)) & (sel < hi)]
            if not len(at):
                continue
            x_np = np.asarray(ids[lo:at[-1]], dtype=np.int64)
            j_np = np.asarray(at - lo - 1 + offset, dtype=np.int64)
            y_np = np.asarray([ids[i] for i in at], dtype=np.int64)
            xs.append(x_np)
            js.append(j_np)
            ys.append(y_np)
            offset += len(x_np)
            cu_list.append(offset)
            max_n = max(max_n, len(x_np))
        cat_x_np = np.concatenate(xs)
        cu_np = np.asarray(cu_list, dtype=np.int32)
        j_all_np = np.concatenate(js)
        y_all_np = np.concatenate(ys)
        assert len(y_all_np) == len(sel)
        repo_windows.append((nb, npos, len(sel), cat_x_np, cu_np, max_n, j_all_np, y_all_np))

    order = [name for name, _ in ARMS]
    param_info = ScaledInkling2Mini(INKLING_D64_CFG, ARM_DICT['base_asym23_indep']).param_counts()
    ctx = mp.get_context('spawn')

    for seed in (0, 1):
        if (out / f'{seed}.json').exists():
            print(f'skip existing {seed}.json', flush=True)
            continue
        rng = np.random.default_rng(seed + 481)
        g = rng.integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right')
        starts = (off[ix, 0] + g - (ends[ix] - offlens[ix])).tolist()

        pairs = sample_pairs(src, off, set(), INKLING_D64_CFG['vocab'], seed + 8301)
        counts = np.bincount(pairs % INKLING_D64_CFG['vocab'], minlength=INKLING_D64_CFG['vocab'])
        bias_np = np.log1p(counts).astype(np.float32)
        bias_np -= bias_np.mean()

        expected_sha = EXPECTED_BATCH_SHA[seed]
        tasks = [(seed, name, cfg, starts, bias_np, probe_np, repo_windows) for name, cfg in ARMS]
        arm_bits, fit_stats = {}, {}
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
            for arm_name, repo_scaled_bits, st in ex.map(_train_arm_worker, tasks):
                assert st['batch_sha256'] == expected_sha, (arm_name, st['batch_sha256'], expected_sha)
                arm_bits[arm_name] = repo_scaled_bits
                fit_stats[arm_name] = st

        per = []
        for r_idx, repo_item in enumerate(repo_windows):
            nb = repo_item[0]
            per.append([nb, *[arm_bits[name][r_idx] for name, _ in ARMS]])

        p = np.array(per, dtype=np.float64)
        tot = p.sum(0)
        vals = tot[1:] / tot[0]
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for cname, a, b in [
            ('k_rms_norm_vs_base', 1, 2),
            ('o_proj_2x_vs_base', 1, 3),
            ('down_proj_half_vs_base', 1, 4),
            ('sublayer_bal_vs_base', 1, 5),
            ('free_embed_xD_vs_base', 1, 6),
            ('sconv_unit_gain_vs_base', 1, 7),
            ('combo_vs_base', 1, 8),
            ('combo_vs_k_rms_norm', 2, 8),
            ('combo_vs_sublayer_bal', 5, 8),
            ('k_rms_norm_vs_sconv_unit_gain', 7, 2),
        ]:
            d = (boot[:, b] - boot[:, a]) / boot[:, 0]
            contrasts[cname] = dict(
                delta=float(vals[b - 1] - vals[a - 1]),
                interval=np.quantile(d, [0.025, 0.975]).tolist(),
                wins=int((p[:, b] < p[:, a]).sum()),
            )

        res = dict(
            seed=seed,
            steps=len(starts),
            input_positions=len(starts) * 128,
            config={k: v for k, v in INKLING_D64_CFG.items() if isinstance(v, (int, float, bool, str))},
            param_counts=param_info,
            order=order,
            arms=ARM_DICT,
            bpb=vals.tolist(),
            contrasts=contrasts,
            fit=fit_stats,
            per_repo_bytes_bits=per,
        )
        (out / f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n')
        print(seed, vals.tolist(), contrasts, flush=True)


if __name__ == '__main__':
    main()
