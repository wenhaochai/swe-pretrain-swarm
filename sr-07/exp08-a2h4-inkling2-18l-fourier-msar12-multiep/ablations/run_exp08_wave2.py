"""Group A (`sr-07`): Wave-2 Paired 2-Seed (`101, 202`) Stacking & Schedule-Fix Ablation for `exp08`.

Zero `/data/dev` reads (`0` dev access). Reuses `/tmp/sr07_exp07_data.pt` (`144` train sessions vs `36`
strictly repo-disjoint `/data/train` validation sessions across `33` unseen repositories).

Tests:
  - `W0_ctrl_wsd22`: Exact `G0_exp07_ctrl` (`block=3, off=3, ar_reset=True`) with fixed `wsd_decay=0.22`
    (`stable_end=0.78`, vs `exp07`'s inverted `wsd_decay=0.78 -> stable_end=0.22` bug).
  - `W1_postfull_noreset`: `W0_ctrl_wsd22` + post-Full-32K depth boundaries `(0, 4, 10, 16)` (`MSAR-12` at
    `(0, 4, 10)` so `NB = 7 <= 7`, `KP = 8`) + `ar_reset_boundary=False` (unbroken residual highway + 2L coda).
  - `W2_block6_off5_noreset`: `W0_ctrl_wsd22` + `G1_block6_off5` (`boundaries=(0, 6, 12), Full@[5, 11, 17]`,
    `NB = 6 <= 7`) + `ar_reset_boundary=False`.
  - `W3_superstack_eq75`: `W1_postfull_noreset` + `DCT-II projected_rel_proj` (`G5a`) + `BoundaryLexMixV`
    (`layers=(3,6,9,12,15,17)`) + `G3_mlpx0_anchor(0.25)` + `G4_hydra_ngram0` (`NgramDepthSource` at `L0`
    boundary so `NB = 7 <= 7`, `KP = 8`), evaluated at equal `75` steps (`+0%` step advantage).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

for p in ("/task", "/workspace/exp07", "/workspace/exp08_ablations"):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_kernels as CK
import inkling_msar12 as MSAR12
import lexical as LEX
import model as M
import optim_zero1 as OZ
import run_exp08_ablation as W1
import train as T


class Wave2Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 3)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_offset)

        b_layers = c.get("boundary_layers", None)
        if b_layers is not None:
            self.is_block_boundary = (layer_idx in tuple(b_layers))
        else:
            self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)

        msar_layers = c.get("msar_layers", None)
        if msar_layers is not None:
            self.use_boundary_msar = bool(c.get("use_boundary_msar", True)) and (layer_idx in tuple(msar_layers))
        else:
            self.use_boundary_msar = bool(c.get("use_boundary_msar", True)) and self.is_block_boundary

        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel, self.I = H, KV, hd, d_rel, I
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        self.use_mlp_x0 = bool(c.get("use_mlp_x0", False))
        self.use_dct_rel = bool(c.get("use_dct_rel", False))
        self.dct_near = int(c.get("dct_near", 6))
        self.dct_nfreq = int(c.get("dct_nfreq", 8))

        lex_layers = tuple(c.get("lexmix_layers", ()))
        self.use_lexmix = (layer_idx in lex_layers)

        if layer_idx > 0:
            self.attn_res_query = nn.Parameter(torch.zeros(D) if self.is_sliding else torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))
        if self.use_mlp_x0:
            self.mlp_x0_w = nn.Parameter(torch.full((1,), float(c.get("mlp_x0_init", 0.25))))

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
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)

        if self.use_lexmix:
            gd = max(1, min(D, int(c.get("lexmix_gate_dim", 16))))
            self.w_ve = nn.Linear(D, KV * hd, bias=False)
            self.lexmix_gate_w = nn.Parameter(torch.zeros(1, KV, gd))
            self.lexmix_gate_b = nn.Parameter(torch.full((KV,), float(c.get("lexmix_gate_bias", -1.5))))
        else:
            self.w_ve = None
            self.register_parameter("lexmix_gate_w", None)
            self.register_parameter("lexmix_gate_b", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, x0_anchor: torch.Tensor, l0_override_br, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, attn_docs = meta
        dtype = hidden_states.dtype
        N = hidden_states.shape[0]

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            q = M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.static_sconv(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            if self.use_lexmix:
                ve_l = F.linear(x0_anchor, self.w_ve.weight.to(dtype)).view(N, self.KV, self.hd)
                gd = self.lexmix_gate_w.shape[-1]
                g3 = torch.sigmoid(
                    F.linear(v_in[:, :gd], self.lexmix_gate_w[0].to(dtype)).float() + self.lexmix_gate_b.float()
                ).unsqueeze(-1)
                v_raw = (
                    (2.0 * (1.0 - g3)) * v_raw.view(N, self.KV, self.hd).float() + (2.0 * g3) * ve_l.float()
                ).to(dtype).reshape(N, self.KV * self.hd)
            v_conv = M.static_sconv(v_raw, self.v_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.qk_clip if False else self.rel_clip)
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, self.k_input_layernorm if False else self.v_input_layernorm, self.eps).to(dtype)
            ls = log_scale[:, None, None]

            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            q = (M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.dynamic_sconv(
                k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            if self.use_lexmix:
                ve_l = F.linear(x0_anchor, self.w_ve.weight.to(dtype)).view(N, self.KV, self.hd)
                gd = self.lexmix_gate_w.shape[-1]
                g3 = torch.sigmoid(
                    F.linear(v_in[:, :gd], self.lexmix_gate_w[0].to(dtype)).float() + self.lexmix_gate_b.float()
                ).unsqueeze(-1)
                v_raw = (
                    (2.0 * (1.0 - g3)) * v_raw.view(N, self.KV, self.hd).float() + (2.0 * g3) * ve_l.float()
                ).to(dtype).reshape(N, self.KV * self.hd)
            v_conv = M.dynamic_sconv(
                v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = (M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)

        rel_w = (
            W1.projected_rel_proj(self.rel_proj.weight, self.rel_ext, self.window, self.is_sliding, self.dct_near, self.dct_nfreq)
            if self.use_dct_rel
            else self.rel_proj.weight
        )
        attn_out = W1.fast_attn_ref(q, k, v, rel_states, rel_w, sinks, attn_docs, self.is_sliding)
        block_residual = hidden_states
        gate_o = torch.sigmoid(F.linear(q_in, self.o_gate_proj.weight.to(dtype)).float())
        proj_o = F.linear((attn_out.reshape(N, -1).float() * gate_o).to(dtype), self.o_proj.weight.to(dtype))
        a_f32 = M.static_sconv(proj_o, self.post_attn_sconv, same1, same2, same3).float()
        if self.use_sublayer_scale:
            a_f32 = a_f32 * self.post_attn_scale.float()

        if self.is_block_boundary:
            br_src = l0_override_br if (self.layer_idx == 0 and l0_override_br is not None) else block_residual
            normed_br = M.unweighted_rms_norm_f32(br_src, self.eps).to(dtype)
            if self.use_boundary_msar:
                u_msar = MSAR12.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = M.unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            else:
                normed_br_msar = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            normed_br_msar = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = M._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if self.use_mlp_x0:
            m_in = m_in.float() + self.mlp_x0_w.float() * x0_anchor.float()
        h_m = M.rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
        gate = F.linear(h_m, self.gate_proj.weight.to(dtype)).float()
        up = F.linear(h_m, self.up_proj.weight.to(dtype)).float()
        act = (M.softcap(gate, self.gate_cap) * torch.sigmoid(gate) * M.softcap(up, self.up_cap)).to(dtype)
        m_f32 = M.static_sconv(F.linear(act, self.down_proj.weight.to(dtype)), self.post_mlp_sconv, same1, same2, same3).float()
        if self.use_sublayer_scale:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar


class Wave2Model(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(M.CONFIG)
        self.c.update(c)
        D = self.c["hidden"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_hydra_ngram0 = bool(self.c.get("use_hydra_ngram0", False))
        if self.use_hydra_ngram0:
            self.ngram0 = W1.NgramDepthSource(D, buckets=int(self.c.get("ngram_buckets", 2048)))
        self.layers = nn.ModuleList([Wave2Block(self.c, i) for i in range(self.c["layers"])])
        self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=True)
        self.lm_head.bias.requires_grad_(False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self._ws_dirty = True

    def effective_bias(self):
        return self.lm_head.bias

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / float(D))
        self.lm_head.weight.copy_(z_emb / math.sqrt(D))
        self.lm_head.bias.zero_()
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()

        for blk in self.layers:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear) and name != "w_ve":
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.use_mlp_x0:
                blk.mlp_x0_w.fill_(float(self.c.get("mlp_x0_init", 0.25)))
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
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(float(self.c.get("attn_out_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_out_scale_init", 0.5)))
            if blk.use_boundary_msar:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)

        # Initialize optional `w_ve` and `ngram0` LAST so core weights share identical RNG stream!
        for blk in self.layers:
            if blk.w_ve is not None:
                blk.w_ve.weight.copy_(tn(blk.w_ve.weight.shape) / math.sqrt(blk.w_ve.weight.shape[1]))
                blk.lexmix_gate_w.zero_()
                blk.lexmix_gate_b.fill_(float(self.c.get("lexmix_gate_bias", -1.5)))
        if self.use_hydra_ngram0:
            self.ngram0.ngram_table.copy_(tn(self.ngram0.ngram_table.shape) / math.sqrt(2.0 * self.ngram0.d_ng))
            self.ngram0.ngram_table[0].zero_()
            self.ngram0.ngram_proj.zero_()

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        eps = self.c["eps"]
        n_toks = ids.numel()
        if n_toks == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=torch.float32, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_docs = W1.build_attn_cache(cu_seqlens, self.c["sliding_window_size"], self.c["rel_extent"])
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, attn_docs)
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        hidden_states = M.rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        x0_anchor = hidden_states
        l0_override_br = self.ngram0(ids, x0_anchor, same1, same2) if self.use_hydra_ngram0 else None

        normed_blocks: list = []
        for blk in self.layers:
            hidden_states, nbr, nbr_msar = blk(hidden_states, normed_blocks, x0_anchor, l0_override_br, meta)
            if nbr is not None:
                if nbr_msar is not None:
                    normed_blocks = [*normed_blocks, nbr, nbr_msar]
                else:
                    normed_blocks = [*normed_blocks, nbr]
        self._last_nb = len(normed_blocks)
        final_h = M._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return M.rms_norm_f32(final_h, self.norm, eps).to(out_dt)


BASE_W2 = dict(
    hb_mode="unif",
    use_boundary_msar=True,
    sublayer_scale=True,
    layers=18,
    loop_start=3,
    loop_end=15,
    n_layers_per_attn_res_block=3,
    full_attn_offset=3,
    ar_reset_boundary=True,
    wsd_decay=0.22,
    steps_override=75,
)

ARMS_W2 = [
    ("W0_ctrl_wsd22", dict(BASE_W2)),
    (
        "W1_postfull_noreset",
        dict(
            BASE_W2,
            boundary_layers=(0, 4, 10, 16),
            msar_layers=(0, 4, 10),
            ar_reset_boundary=False,
        ),
    ),
    (
        "W2_block6_off5_noreset",
        dict(
            BASE_W2,
            n_layers_per_attn_res_block=6,
            full_attn_offset=5,
            ar_reset_boundary=False,
        ),
    ),
    (
        "W3_superstack_eq75",
        dict(
            BASE_W2,
            boundary_layers=(0, 4, 10, 16),
            msar_layers=(0, 4, 10),
            ar_reset_boundary=False,
            use_dct_rel=True,
            dct_near=6,
            dct_nfreq=8,
            lexmix_layers=(3, 6, 9, 12, 15, 17),
            use_mlp_x0=True,
            mlp_x0_init=0.25,
            use_hydra_ngram0=True,
            ngram_buckets=2048,
        ),
    ),
]


def run_worker(arm_idx: int, seed: int, out_path: str):
    torch.set_num_threads(1)
    data = torch.load(W1.DATA_PATH, map_location="cpu", weights_only=False)
    rb_data = torch.load(W1.RB_CACHE_PATH, map_location="cpu", weights_only=False)
    arm_name, extra_cfg = ARMS_W2[arm_idx]
    t0 = time.perf_counter()

    V = int(data["V"])
    eval_seq_len = int(data["seq_len"])
    train_seq_len = 128
    batch_size = 2
    steps = int(extra_cfg.get("steps_override", 75))
    wsd_decay = float(extra_cfg.get("wsd_decay", 0.22))

    cfg = dict(
        M.CONFIG,
        vocab=V,
        bos_id=int(data["bos_id"]),
        eos_id=int(data["eos_id"]),
        seq_len=eval_seq_len,
        hidden=64,
        inter=192,
        layers=18,
        loop_start=3,
        loop_end=15,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        full_attn_offset=3,
        loop_gate_rank=8,
        heads=2,
        kv_heads=1,
        head_dim=32,
        d_rel=8,
        qk_l2_clip_threshold=2.0 * math.sqrt(32.0),
        sliding_window_size=96,
        rel_extent=96,
        checkpoint_loop=False,
        emb_drop=0.0,
    )
    cfg.update(extra_cfg)
    torch.manual_seed(seed)
    model = Wave2Model(cfg)
    model.init_weights(seed)

    surf_rows = data["surf_rows"].long()
    model.surface_rows = surf_rows.clone()
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    hb_mode = extra_cfg.get("hb_mode", "unif")
    if hb_mode == "rb05":
        model.lm_head.bias.data.copy_(rb_data["args_lse0_rb05"].float())
    else:
        model.lm_head.bias.data.copy_(data["args_lse0"].float())

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20,
        wd_emb=0.02, head_bias_wd=0.0, head_bias_lr_scale=0.0,
    )
    if cfg.get("use_hydra_ngram0"):
        ng_ids = {id(p) for n, p in model.named_parameters() if "ngram0" in n}
        reg_non2d = [p for p in opt.non_2d if id(p) not in ng_ids]
        ng_non2d = [p for p in opt.non_2d if id(p) in ng_ids]
        opt._adam_groups_spec = [{"params": [opt.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.02}]
        if reg_non2d:
            opt._adam_groups_spec.append({"params": reg_non2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0})
        if ng_non2d:
            opt._adam_groups_spec.append({"params": ng_non2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.01})
        opt._init_adam()

    mtp_mod = T.ToolCallMTPAdapter(cfg["hidden"], eps=cfg["eps"])
    mtp_mod.init_weights(seed)
    mtp_opt = torch.optim.AdamW(mtp_mod.parameters(), lr=0.0021, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)

    N_tok = batch_size * train_seq_len
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=N_tok, vocab=V, hidden=cfg["hidden"], device=torch.device("cpu"), world=1,
        surf_rows=model.head_surface_rows,
    )
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=256, vocab=V, hidden=cfg["hidden"], device=torch.device("cpu"), world=1, alloc_wgrad=False)
    mtp_zero_amask = torch.zeros(256, dtype=torch.float32)

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.42], dtype=torch.float32)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32)
    phi_lut = torch.from_numpy(data["phi_arr"]).long()
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool)

    batches = W1.make_batches(data["toks"], data["cats"], data["offs"], train_seq_len, batch_size, steps, seed, cfg["eos_id"])
    bpb_step0, _ = W1.eval_bpb(model, data["val_wins_36"][:6], data["val_arg_bytes_36"] * (6.0 / len(data["val_wins_36"])), cfg["eos_id"])

    peak_lr = 0.02 * 0.70
    peak_adam_lr = 0.008 * 0.70
    pema_start = 0.78
    pema_gamma = 1.94

    t_train0 = time.perf_counter()
    for step_idx, (ids, cu, mx, tgt, cat_tgt, valid) in enumerate(batches, start=1):
        t_frac = (step_idx - 0.5) / float(steps)
        lr_cur, _, mom_cd = T.clock_wsd_schedule(
            step=step_idx, t_frac=t_frac, peak_lr=peak_lr, warmup_steps=8,
            wsd_decay=wsd_decay, min_lr_frac=0.015, anneal_start=0.68, anneal_min=0.15, mom_cooldown=True,
        )
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        opt.zero_grads()
        mtp_opt.zero_grad(set_to_none=True)

        vf = valid.float()
        w_tot = w_lut[cat_tgt] * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).float() * vf
        w_sum = w_tot.sum()
        conj_tgt = torch.where(valid & conj_cat_lut[cat_tgt], phi_lut[tgt], -1)
        beta_conj = 0.10 * max(0.0, 1.0 - max(0.0, t_frac - 0.22) / 0.50) if t_frac < 0.72 else 0.0

        h = model.hidden(ids, cu, mx)
        if step_idx == 1 and arm_name != "W0_ctrl_wsd22":
            assert model._last_nb <= 7, f"Expected NB <= 7 (KP=8 on SM90) in {arm_name}, got {model._last_nb}"
        eb = model.effective_bias()
        stats = [torch.zeros(()), torch.zeros(())]
        loss = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask, w_sum, None, 1.0, ce_ws, opt.g_head_sh, [], stats,
            conj_tgt, beta_conj, True, eb,
        )
        if t_frac < 0.72:
            lam_sc = 1.0 if t_frac <= 0.22 else max(0.0, 1.0 - (t_frac - 0.22) / 0.50)
            W_det = opt.head_act.detach()
            emb_det = (
                LEX.embed(tgt, model.embed.weight.detach(), model.surface_rows)
                if model.surface_rows is not None
                else model.embed.weight.detach()[tgt]
            )
            c_m2 = mtp_cat_lut[cat_tgt[1:]] * valid[:-1].float() * valid[1:].float() * (ids[1:] != cfg["eos_id"]).float()
            idx2 = torch.nonzero(c_m2 > 0.0, as_tuple=False).squeeze(-1)[:256]
            if idx2.numel() > 0:
                m2 = idx2.numel()
                w2 = c_m2.index_select(0, idx2)
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, idx2))
                l2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2, mtp_zero_amask[:m2],
                    w2.sum(), None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                loss = loss + (0.12 * lam_sc) * l2

        loss.backward()
        if step_idx == 1:
            none_grads = [n for n, p in model.named_parameters() if p is not model.lm_head.weight and p.requires_grad and p.grad is None]
            assert not none_grads, f"Dead/unused parameters in {arm_name}: {none_grads}"
        opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, [], mom_cd_frac=mom_cd, batch_mult=1.0)
        for pg in mtp_opt.param_groups:
            pg["lr"] = 0.0021 * (lr_cur / max(1e-12, peak_lr))
        torch.nn.utils.clip_grad_norm_(mtp_mod.parameters(), 1.0)
        mtp_opt.step()

        t_end = step_idx / float(steps)
        if t_end >= 0.84 and (step_idx % 3 == 0 or step_idx == steps):
            opt.swa_update()
        if t_end >= pema_start and (step_idx % 2 == 0 or step_idx == steps):
            t_pema = max(1e-4, min(0.9999, (t_end - pema_start) / max(1e-4, 1.0 - pema_start)))
            opt.pema_update(t_pema, gamma=pema_gamma)

    train_dt = time.perf_counter() - t_train0
    opt.sync_fp32_to_model()
    bpb_raw, sess_raw = W1.eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="swa", alpha=1.0, live_adam_backup=None)
    bpb_swa, sess_swa = W1.eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="pema", alpha=1.0, live_adam_backup=bak)
    bpb_pema, sess_pema = W1.eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])
    seen_pema, _ = W1.eval_bpb(model, data["seen_wins_18"], data["seen_arg_bytes_18"], cfg["eos_id"])

    wrapper = M._M(model.eval(), None, "cpu", eval_seq_len)
    x1 = batches[0][0].view(batch_size, train_seq_len)[:2, :96].clone()
    x1[:, 40] = cfg["eos_id"]
    x2 = x1.clone()
    x2[:, 64:] = (x2[:, 64:] + 7) % (V - 20)
    x3 = x1.clone()
    x3[:, :40] = (x3[:, :40] + 11) % (V - 20)
    lg1 = wrapper.logits(x1)
    lg2 = wrapper.logits(x2)
    lg3 = wrapper.logits(x3)
    lg1_rep = wrapper.logits(x1)
    causal_diff = float((lg1[:, :64] - lg2[:, :64]).abs().max().item())
    eos_diff = float((lg1[:, 41:] - lg3[:, 41:]).abs().max().item())
    stateless_diff = float((lg1 - lg1_rep).abs().max().item())
    assert causal_diff <= 1e-5, f"Causal violation in {arm_name}: {causal_diff}"
    assert eos_diff <= 1e-5, f"<eos> boundary leak in {arm_name}: {eos_diff}"
    assert stateless_diff == 0.0, f"Stateless violation in {arm_name}: {stateless_diff}"

    best_bpb = min(bpb_raw, bpb_swa, bpb_pema)
    res = dict(
        arm=arm_name,
        seed=seed,
        steps=steps,
        nb=int(model._last_nb),
        params=sum(p.numel() for p in model.parameters()),
        bpb_step0=round(bpb_step0, 5),
        bpb_raw=round(bpb_raw, 5),
        bpb_swa=round(bpb_swa, 5),
        bpb_pema=round(bpb_pema, 5),
        bpb_best=round(best_bpb, 5),
        seen_pema=round(seen_pema, 5),
        mem_gap=round(bpb_pema - seen_pema, 5),
        ms_per_step=round(1000.0 * train_dt / float(steps), 2),
        causal_diff=causal_diff,
        eos_diff=eos_diff,
        stateless_diff=stateless_diff,
        wall_s=round(time.perf_counter() - t0, 2),
        sess_pema=[round(x, 4) for x in sess_pema],
    )
    print(
        f"[done] {arm_name:22s} s={seed} | nb={res['nb']} raw={res['bpb_raw']:.5f} "
        f"swa={res['bpb_swa']:.5f} pema={res['bpb_pema']:.5f} best={res['bpb_best']:.5f} ({res['wall_s']:.1f}s)",
        flush=True,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-idx", type=int, default=-1)
    ap.add_argument("--worker-seed", type=int, default=101)
    ap.add_argument("--worker-out", type=str, default="")
    args = ap.parse_args()

    if args.worker_idx >= 0:
        run_worker(args.worker_idx, args.worker_seed, args.worker_out)
        return

    W1.build_reposqrt_cache()
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    pending = []
    for idx, (arm_name, _) in enumerate(ARMS_W2):
        for seed in (101, 202):
            out_f = f"/tmp/sr07_exp08w2_{arm_name}_{seed}.json"
            if os.path.isfile(out_f):
                with open(out_f, "r", encoding="utf-8") as f:
                    results.append(json.load(f))
            else:
                pending.append((idx, arm_name, seed, out_f))

    procs = []
    for idx, arm_name, seed, out_f in pending:
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--worker-idx", str(idx), "--worker-seed", str(seed), "--worker-out", out_f,
        ]
        procs.append((arm_name, seed, out_f, subprocess.Popen(cmd, env=env)))
    for arm_name, seed, out_f, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Worker failed: {arm_name} seed={seed} rc={rc}")
        with open(out_f, "r", encoding="utf-8") as f:
            results.append(json.load(f))

    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r

    # Also load Wave-1 G0_exp07_ctrl (`wsd_decay=0.78`) for direct schedule bugfix delta!
    g0_101 = json.load(open("/tmp/sr07_exp08_G0_exp07_ctrl_101.json"))
    g0_202 = json.load(open("/tmp/sr07_exp08_G0_exp07_ctrl_202.json"))
    w0 = by_arm["W0_ctrl_wsd22"]

    print("\n=== EXP08 WAVE-2 2-SEED UNSEEN-REPO <tool_args> BPB ABLATION ===", flush=True)
    summary = []
    for arm_name, _ in ARMS_W2:
        r101, r202 = by_arm[arm_name][101], by_arm[arm_name][202]
        m_pema = 0.5 * (r101["bpb_pema"] + r202["bpb_pema"])
        m_swa = 0.5 * (r101["bpb_swa"] + r202["bpb_swa"])
        m_raw = 0.5 * (r101["bpb_raw"] + r202["bpb_raw"])
        d_g0_pema = [r101["bpb_pema"] - g0_101["bpb_pema"], r202["bpb_pema"] - g0_202["bpb_pema"]]
        d_w0_pema = [r101["bpb_pema"] - w0[101]["bpb_pema"], r202["bpb_pema"] - w0[202]["bpb_pema"]]
        wins_g0 = sum(1 for d in d_g0_pema if d < -1e-6)
        wins_w0 = sum(1 for d in d_w0_pema if d < -1e-6)
        sess_deltas_w0 = [
            0.5 * ((a1 + a2) - (b1 + b2))
            for a1, a2, b1, b2 in zip(r101["sess_pema"], r202["sess_pema"], w0[101]["sess_pema"], w0[202]["sess_pema"])
        ]
        sess_wins_w0 = sum(1 for sd in sess_deltas_w0 if sd < -1e-6)
        row = dict(
            arm=arm_name,
            steps=r101["steps"],
            nb=r101["nb"],
            params=r101["params"],
            s101_pema=r101["bpb_pema"],
            s202_pema=r202["bpb_pema"],
            mean_pema=round(m_pema, 5),
            mean_swa=round(m_swa, 5),
            mean_raw=round(m_raw, 5),
            d_vs_g0_pema=round(float(np.mean(d_g0_pema)), 5),
            d_vs_w0_pema=round(float(np.mean(d_w0_pema)), 5),
            d_w0_seeds=[round(x, 5) for x in d_w0_pema],
            wins_vs_g0=f"{wins_g0}/2",
            wins_vs_w0=f"{wins_w0}/2",
            sess_wins_vs_w0=f"{sess_wins_w0}/36",
        )
        summary.append(row)
        print(
            f"{arm_name:22s} | nb={row['nb']} PEMA={row['mean_pema']:.5f} RAW={row['mean_raw']:.5f} SWA={row['mean_swa']:.5f} "
            f"| dG0={row['d_vs_g0_pema']:+.5f} ({wins_g0}/2) | dW0={row['d_vs_w0_pema']:+.5f} ({wins_w0}/2, sess {sess_wins_w0}/36)",
            flush=True,
        )

    out_json = "/workspace/exp08_ablations/ablation_exp08_wave2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": results, "wall_s": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"Saved -> {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
