#!/usr/bin/env python3
"""Batch-3 Controlled 2-Seed (1337, 2027) Factorial (`D1..D6`) on Unseen `/data/train` Repos (`0` `/data/dev` reads).

Tests two orthogonal questions directly on top of Batch-2 `#1` winner `C4_smear_dualsurf_tapmi` (`3.07719` mean BPB,
`-0.07911` vs `A8_smear_only`, `-0.12083` vs `A0_inkling2_ctrl`, `2/2` seeds):

  1. MuonH Frobenius-Sphere Scale Locks at Equal Steps (`96` steps, `6L p=3` = `10` looped visits):
     - D1_c4_subscale:        C4 + SublayerScale(2.0, 0.5) (post_attn_scale=2.0, post_mlp_scale=0.5)
     - D2_c4_krms:            C4 + k_rms_norm (unweighted_rms_norm_f32(k_conv) on sliding K)
     - D3_c4_subscale_krms:   C4 + SublayerScale(2.0, 0.5) + k_rms_norm (2x2 interaction)

  2. 13:30 UTC Owner Directive (`Inkling 2 Mini` WITHOUT the loop: `loop_num_passes = 1` vs `loop_num_passes = 3`):
     - D4_unloop6_fast_eqtime:  6L p=1 (`loop_start=0, loop_end=0`, 6 untied visits = `12L p=1` fast analog), 184 steps (1.92x) + C4 + SublayerScale(2.0, 0.5)
     - D5_unloop10_deep_eqtime: 10L p=1 (`loop_start=0, loop_end=0`, 10 untied visits = equal-visit `24L p=1` analog, L4 & L9 global), 112 steps (1.17x) + C4 + SublayerScale(2.0, 0.5)
     - D6_unloop12_deep_eq96:   12L p=1 (`loop_start=0, loop_end=0`, 2x physical layers `5:1` L5 & L11 global, `block=3` -> 4 blocks), 96 steps (1.00x conservative) + C4 + SublayerScale(2.0, 0.5)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import collections
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

sys.path.insert(0, "/workspace/scripts")
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/exp04")

import ablate_holo_inkling as A
import ablate_inkling2_exp07 as E7
import ablate_inkling2_exp07_b2 as E7B2
import ablate_inkling2_lexve as AB
import lexical as LEX

M69 = AB.M69


class Inkling2Exp07B3Model(E7.Inkling2Exp07Ablation):
    def __init__(
        self,
        cfg: dict,
        srows: torch.Tensor,
        b_prior: torch.Tensor,
        use_subscale: bool = False,
        attn_scale_init: float = 2.0,
        mlp_scale_init: float = 0.5,
        use_k_rms: bool = False,
        full_every: int = 6,
        **kw,
    ):
        cfg_local = dict(cfg)
        if int(cfg_local.get("loop_num_passes", 3)) <= 1:
            bsz = int(cfg_local["n_layers_per_attn_res_block"])
            L_loc = int(cfg_local["layers"])
            cfg_local["loop_start"] = bsz
            cfg_local["loop_end"] = max(bsz, ((L_loc - 1) // bsz) * bsz)
        super().__init__(cfg_local, srows, b_prior, **kw)
        if int(cfg_local.get("loop_num_passes", 3)) <= 1:
            for blk in self.core.layers:
                blk.is_loop_layer = False
                for gname in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                    if hasattr(blk, gname):
                        delattr(blk, gname)
            self.core.message_queries = nn.Parameter(torch.zeros(0), requires_grad=False)
        self.use_subscale = bool(use_subscale)
        self.attn_scale_init = float(attn_scale_init)
        self.mlp_scale_init = float(mlp_scale_init)
        self.use_k_rms = bool(use_k_rms)
        self.full_every = int(full_every)

        # If full_every != 6 (e.g. 5 on 10L equal-visit proxy), rebuild blocks with matching global spacing
        if self.full_every != 6:
            c = self.core.c
            D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
            sconv = c["sconv_kernel_size"]
            for li, blk in enumerate(self.core.layers):
                want_sl = ((li + 1) % self.full_every != 0)
                if want_sl != blk.is_sliding:
                    blk.is_sliding = want_sl
                    if li > 0:
                        blk.attn_res_query = nn.Parameter(torch.zeros(D) if want_sl else torch.zeros(3, 1, D))
                    if want_sl:
                        for attr in ("q_input_layernorm", "k_input_layernorm", "v_input_layernorm", "k_sconv_static", "v_sconv_static", "k_sconv_proj", "v_sconv_proj"):
                            if hasattr(blk, attr):
                                delattr(blk, attr)
                        blk.input_layernorm = nn.Parameter(torch.ones(D))
                        blk.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                        blk.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                    else:
                        for attr in ("input_layernorm", "k_sconv", "v_sconv"):
                            if hasattr(blk, attr):
                                delattr(blk, attr)
                        blk.q_input_layernorm = nn.Parameter(torch.ones(D))
                        blk.k_input_layernorm = nn.Parameter(torch.ones(D))
                        blk.v_input_layernorm = nn.Parameter(torch.ones(D))
                        blk.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                        blk.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
                        blk.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
                        blk.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)

        D = self.core.c["hidden"]
        L = self.core.c["layers"]
        if self.use_subscale:
            self.post_attn_scales = nn.ParameterList([nn.Parameter(torch.full((D,), self.attn_scale_init)) for _ in range(L)])
            self.post_mlp_scales = nn.ParameterList([nn.Parameter(torch.full((D,), self.mlp_scale_init)) for _ in range(L)])
        else:
            self.post_attn_scales = nn.ParameterList()
            self.post_mlp_scales = nn.ParameterList()

    @torch.no_grad()
    def init_weights(self, seed: int):
        super().init_weights(seed)
        if self.use_subscale:
            for pas, pms in zip(self.post_attn_scales, self.post_mlp_scales):
                pas.fill_(self.attn_scale_init)
                pms.fill_(self.mlp_scale_init)

    def _visit_block(self, blk, hidden_states: torch.Tensor, x0_anchor: torch.Tensor, normed_blocks: list, messages, bmeta, b_idx: int):
        B, T, log_scale, s1, s2, s3, gather_idx, out_of_rel, slide_inv, full_inv, _ = bmeta
        N = B * T
        block_residual = hidden_states
        eps = blk.eps
        li = blk.layer_idx

        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M69._block_attn_res_impl(
                normed_blocks, hidden_states, blk.attn_res_query, eps
            )
            if messages is None:
                q_in = k_in = v_in = M69.rms_norm_f32(h_in, blk.input_layernorm, eps)
            else:
                qm, km, vm, _ = messages
                q_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.q_msg_gate, h_in, qm), blk.input_layernorm, eps)
                k_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.k_msg_gate, h_in, km), blk.input_layernorm, eps)
                v_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.v_msg_gate, h_in, vm), blk.input_layernorm, eps)

            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M69.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
            k_conv = AB.static_sconv_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
            if self.use_k_rms:
                k = M69.unweighted_rms_norm_f32(k_conv, eps)
            else:
                k = M69.l2_clip(k_conv, blk.qk_clip)
            v_conv = AB.static_sconv_fp32(F.linear(v_in, blk.v_proj.weight), blk.v_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
            v = M69.unweighted_rms_norm_f32(v_conv, eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M69.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M69._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.q_msg_gate, qh, qm)
                kh = AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.k_msg_gate, kh, km)
                vh = AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.v_msg_gate, vh, vm)
            q_in = M69.rms_norm_f32(qh, blk.q_input_layernorm, eps)
            k_in = M69.rms_norm_f32(kh, blk.k_input_layernorm, eps)
            v_in = M69.rms_norm_f32(vh, blk.v_input_layernorm, eps)

            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M69.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip) * ls
            k_conv = AB.dynamic_sconv_fp32(
                F.linear(k_in, blk.k_proj.weight), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, s1, s2, s3, blk.KV
            ).view(N, blk.KV, blk.hd)
            k = M69.l2_clip(k_conv, blk.qk_clip)
            v_conv = AB.dynamic_sconv_fp32(
                F.linear(v_in, blk.v_proj.weight), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, s1, s2, s3, blk.KV
            ).view(N, blk.KV, blk.hd)
            v = M69.unweighted_rms_norm_f32(v_conv, eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M69.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip) * ls

        attn_out = AB.inkling_attn_batched_fp32(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            B, T, blk.is_sliding, gather_idx, out_of_rel, slide_inv, full_inv,
        )
        gate = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        a_f32 = AB.static_sconv_fp32(F.linear(attn_out.reshape(N, -1) * gate, blk.o_proj.weight), blk.post_attn_sconv, s1, s2, s3)
        if self.use_subscale:
            a_f32 = a_f32 * self.post_attn_scales[li]

        if blk.is_block_boundary:
            normed_br = M69.unweighted_rms_norm_f32(block_residual, eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual + a_f32

        m_in = M69._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, eps)
        if messages is not None:
            m_in = AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.mlp_msg_gate, m_in, messages[3])
        h_mlp = M69.rms_norm_f32(m_in, blk.post_attention_layernorm, eps)
        gate_m = F.linear(h_mlp, blk.gate_proj.weight)
        up_m = F.linear(h_mlp, blk.up_proj.weight)
        act = M69.softcap(gate_m, blk.gate_cap) * torch.sigmoid(gate_m) * M69.softcap(up_m, blk.up_cap)
        m_f32 = AB.static_sconv_fp32(F.linear(act, blk.down_proj.weight), blk.post_mlp_sconv, s1, s2, s3)
        if self.use_subscale:
            m_f32 = m_f32 * self.post_mlp_scales[li]
        return residual + m_f32, normed_br


def run_b3_worker(job):
    torch.set_num_threads(1)
    name, arm_kw, cfg, seed, data_cache_path, aux_ta_path, steps, batch_size = job
    d = torch.load(data_cache_path, weights_only=False)
    aux = torch.load(aux_ta_path, weights_only=False)
    T_seq = int(cfg["seq_len"])
    tr_x_raw, tr_y_raw, tr_m_raw, tr_b_raw = d["tr_data"]
    va_x_raw, va_y_raw, va_m_raw, va_b_raw = d["va_data"]
    tr_data = (
        tr_x_raw[:, :T_seq].contiguous(),
        tr_y_raw[:, :T_seq].contiguous(),
        tr_m_raw[:, :T_seq].contiguous(),
        tr_b_raw[:, :T_seq].contiguous(),
    )
    va_data = (
        va_x_raw[:, :T_seq].contiguous(),
        va_y_raw[:, :T_seq].contiguous(),
        va_m_raw[:, :T_seq].contiguous(),
        va_b_raw[:, :T_seq].contiguous(),
    )
    eos_id = int(d["eos_id"])

    torch.manual_seed(seed)
    model = Inkling2Exp07B3Model(cfg, aux["srows"], aux["b_prior"], **arm_kw)
    model.init_weights(seed)

    muon_params = [p for blk in model.core.layers for _, p in blk.named_parameters() if p.ndim == 2]
    muon_ids = {id(p) for p in muon_params}
    head_p = model.core.lm_head.weight
    adam_params = [p for p in model.parameters() if id(p) not in muon_ids and id(p) != id(head_p) and p.numel() > 0]

    total_p = sum(p.numel() for p in model.parameters())
    trunk_non_emb = total_p - model.core.embed.weight.numel() - head_p.numel()

    peak_muon_lr = 0.020
    peak_adam_lr = 0.008
    opt_adam = torch.optim.AdamW(adam_params, lr=peak_adam_lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    muon_moms = [torch.zeros_like(p, dtype=torch.float32) for p in muon_params]
    muon_v2 = [
        torch.zeros((p.shape[0], 1) if p.shape[0] >= p.shape[1] else (1, p.shape[1]), dtype=torch.float32)
        for p in muon_params
    ]
    h_mu = torch.zeros_like(head_p, dtype=torch.float32)
    h_nu = torch.zeros_like(head_p, dtype=torch.float32)
    cum_b1 = 1.0
    cum_b2 = 1.0

    gamma = 16.0
    late_start = max(1, int(round(0.75 * steps)))
    pema_sd = None

    tr_x, tr_y, tr_m, _ = tr_data
    rng = np.random.default_rng(seed + 1009)
    n_tr = len(tr_x)
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        t_frac = step / float(steps)
        warm = min(1.0, step / 15.0)
        if t_frac <= 0.22:
            wsd, cd = 1.0, 0.0
        else:
            cd = (t_frac - 0.22) / 0.78
            wsd = max(0.015, 1.0 - (1.0 - 0.015) * cd)
        sched = min(warm, wsd)

        idx = rng.integers(0, n_tr, size=batch_size)
        xb, yb, mb = tr_x[idx], tr_y[idx], tr_m[idx]

        opt_adam.zero_grad(set_to_none=True)
        head_p.grad = None
        for p in muon_params:
            p.grad = None

        logits = model(xb, eos_id)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="none").view_as(yb)
        af = 1.0 if t_frac <= 0.68 else (1.0 - 0.85 * ((t_frac - 0.68) / 0.32))
        w = torch.where(mb, 1.0, 0.25 * af)
        loss = (nll * w).sum() / w.sum()
        loss.backward()

        lr_m = peak_muon_lr * sched
        lr_a = peak_adam_lr * sched
        for grp in opt_adam.param_groups:
            grp["lr"] = lr_a
        opt_adam.step()

        with torch.no_grad():
            gh = head_p.grad.float()
            cum_b1 *= 0.90
            cum_b2 *= 0.95
            h_mu.lerp_(gh, 0.10)
            h_nu.mul_(0.95).addcmul_(gh, gh, value=0.05)
            u_h = (h_mu / (1.0 - cum_b1)) / ((h_nu / (1.0 - cum_b2)).sqrt() + 1e-16)
            head_p.copy_(AB.sphere_step(head_p, u_h, lr_m))

            warm_m = min(1.0, step / 25.0)
            mom = (0.85 + 0.10 * warm_m) - 0.09 * cd
            for p, m_buf, v2_buf in zip(muon_params, muon_moms, muon_v2):
                if p.grad is None:
                    continue
                gf = p.grad.float()
                m_buf.lerp_(gf, 1.0 - mom)
                g_in = gf.lerp(m_buf, mom)
                o = AB.polar_express_5(g_in)
                red_dim = -1 if p.shape[0] >= p.shape[1] else -2
                v_mean = o.square().mean(dim=red_dim, keepdim=True)
                v2_buf.lerp_(v_mean, 1.0 - 0.95)
                bc2 = 1.0 - (0.95 ** step)
                step_scale = (v2_buf / bc2).clamp_min(1e-20).rsqrt()
                u_m = o * step_scale
                aspect = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.copy_(AB.sphere_step(p, u_m, lr_m * aspect))

            if step == late_start:
                pema_sd = {k_sd: v_sd.detach().float().clone() for k_sd, v_sd in model.state_dict().items()}
            elif step > late_start and pema_sd is not None:
                k_late = float(step - late_start + 1)
                beta_ema = (1.0 - 1.0 / max(2.0, k_late)) ** (gamma + 1.0)
                for k_sd, v_sd in model.state_dict().items():
                    pema_sd[k_sd].mul_(beta_ema).add_(v_sd.detach().float(), alpha=1.0 - beta_ema)

    dt = time.perf_counter() - t0
    raw_bpb, raw_nll = A.eval_unseen_agentic_bpb(model, va_data, eos_id)

    sphere_names = {
        f"core.layers.{li}.{pn}"
        for li, blk in enumerate(model.core.layers)
        for pn, p in blk.named_parameters()
        if p.ndim == 2
    }
    sphere_names.add("core.lm_head.weight")

    raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        sph_sd = {}
        for k_sd, v_sd in raw_sd.items():
            if pema_sd is not None and k_sd in pema_sd:
                avg_t = pema_sd[k_sd]
                if k_sd in sphere_names:
                    r_ref = v_sd.float().norm().clamp_min(1e-12)
                    avg_t = avg_t * (r_ref / avg_t.norm().clamp_min(1e-12))
                sph_sd[k_sd] = avg_t.to(v_sd.dtype)
            else:
                sph_sd[k_sd] = v_sd
        model.load_state_dict(sph_sd, strict=True)
    pema_bpb, pema_nll = A.eval_unseen_agentic_bpb(model, va_data, eos_id)

    print(
        f"  [seed={seed}] {name:<26s} | steps={steps:3d} trunk={trunk_non_emb/1e6:.3f}M | raw_bpb={raw_bpb:.5f} | "
        f"sph_pema16={pema_bpb:.5f} ({pema_bpb-raw_bpb:+.5f}) | all_nll={raw_nll:.4f} | {dt:.1f}s",
        flush=True,
    )
    return name, seed, {
        "steps": steps,
        "trunk_non_emb": trunk_non_emb,
        "raw_bpb": raw_bpb,
        "pema_bpb": pema_bpb,
        "raw_nll": raw_nll,
        "pema_nll": pema_nll,
        "wall_s": dt,
    }


def run_selftest(aux_ta_path: str, data_cache_path: str):
    d = torch.load(data_cache_path, weights_only=False)
    aux = torch.load(aux_ta_path, weights_only=False)
    V, eos_id = int(d["V"]), int(d["eos_id"])
    cfg = dict(
        vocab=V, seq_len=128, hidden=64, inter=192, layers=6,
        heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=128,
        sliding_window_size=64, sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=2, loop_start=2, loop_end=4,
        loop_num_passes=3, loop_gate_rank=8, checkpoint_loop=False,
        qk_l2_clip_threshold=8.0, rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        log_scaling_n_floor=64.0, log_scaling_alpha=0.25,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, eps=1e-6, eos_id=eos_id,
    )
    xb = d["tr_data"][0][:2, :128]
    m_c4 = E7.Inkling2Exp07Ablation(cfg, aux["srows"], aux["b_prior"], use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True)
    m_c4.init_weights(1337)
    m_b3 = Inkling2Exp07B3Model(
        cfg, aux["srows"], aux["b_prior"],
        use_subscale=True, attn_scale_init=1.0, mlp_scale_init=1.0, use_k_rms=False,
        use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True,
    )
    m_b3.init_weights(1337)
    diff = float((m_c4(xb, eos_id) - m_b3(xb, eos_id)).abs().max().item())
    assert diff == 0.0, f"C4 parity mismatch: {diff}"

    # Verify loop_num_passes == 1 has ZERO None gradients on non-empty params (`01:35 UTC` rule)
    cfg_u = dict(cfg, layers=10, loop_num_passes=1, n_layers_per_attn_res_block=2)
    m_u = Inkling2Exp07B3Model(
        cfg_u, aux["srows"], aux["b_prior"],
        use_subscale=True, attn_scale_init=2.0, mlp_scale_init=0.5, full_every=5,
        use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True,
    )
    m_u.init_weights(1337)
    out = m_u(xb, eos_id)
    out.sum().backward()
    none_grads = [n for n, p in m_u.named_parameters() if p.numel() > 0 and p.grad is None]
    assert not none_grads, f"None grads in p=1: {none_grads}"
    print(f"[selftest_b3] PASS | C4_parity_diff={diff:.2e} | p1_none_grads={len(none_grads)}", flush=True)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest_only", action="store_true")
    args = ap.parse_args()

    data_cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    aux_ta_path = "/tmp/ablate_exp07_aux_ta.pt"
    if not os.path.isfile(aux_ta_path):
        aux = E7.prepare_aux_meta("/tmp/ablate_inkling2_exp07_aux.pt", data_cache_path)
        ta = E7B2.prepare_ta_prior("/tmp/ablate_inkling2_exp07_tapmi.pt", data_cache_path)
        torch.save({"srows": aux["srows"], "b_prior": ta["b_prior_ta"]}, aux_ta_path)

    run_selftest(aux_ta_path, data_cache_path)
    if args.selftest_only:
        return

    d = torch.load(data_cache_path, weights_only=False)
    V, eos_id = int(d["V"]), int(d["eos_id"])
    base_cfg = dict(
        vocab=V, seq_len=128, hidden=64, inter=192, layers=6,
        heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=128,
        sliding_window_size=64, sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=2, loop_start=2, loop_end=4,
        loop_num_passes=3, loop_gate_rank=8, checkpoint_loop=False,
        qk_l2_clip_threshold=8.0, rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        log_scaling_n_floor=64.0, log_scaling_alpha=0.25,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, eps=1e-6, eos_id=eos_id,
    )
    c4_kw = dict(use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True, head_mode="linear", use_blexmixv=False)

    cfg_u6 = dict(base_cfg, layers=6, loop_num_passes=1, n_layers_per_attn_res_block=2)
    cfg_u10 = dict(base_cfg, layers=10, loop_num_passes=1, n_layers_per_attn_res_block=2)
    cfg_u12 = dict(base_cfg, layers=12, loop_num_passes=1, n_layers_per_attn_res_block=3)

    arm_specs = [
        ("D1_c4_subscale",          base_cfg, 96,  dict(**c4_kw, use_subscale=True,  use_k_rms=False, full_every=6)),
        ("D2_c4_krms",              base_cfg, 96,  dict(**c4_kw, use_subscale=False, use_k_rms=True,  full_every=6)),
        ("D3_c4_subscale_krms",     base_cfg, 96,  dict(**c4_kw, use_subscale=True,  use_k_rms=True,  full_every=6)),
        ("D4_unloop6_fast_eqtime",  cfg_u6,   184, dict(**c4_kw, use_subscale=True,  use_k_rms=False, full_every=6)),
        ("D5_unloop10_deep_eqtime", cfg_u10,  112, dict(**c4_kw, use_subscale=True,  use_k_rms=False, full_every=5)),
        ("D6_unloop12_deep_eq96",   cfg_u12,  96,  dict(**c4_kw, use_subscale=True,  use_k_rms=False, full_every=6)),
    ]

    with open("/workspace/scripts/ablate_inkling2_exp07_results.json") as f:
        summary = json.load(f)
    a0_details = summary["A0_inkling2_ctrl"]["details"]
    a8_details = summary["A8_smear_only"]["details"]
    c4_details = summary["C4_smear_dualsurf_tapmi"]["details"]
    a0_mean = 0.5 * (a0_details["1337"]["raw_bpb"] + a0_details["2027"]["raw_bpb"])
    a8_mean = 0.5 * (a8_details["1337"]["raw_bpb"] + a8_details["2027"]["raw_bpb"])
    c4_mean = 0.5 * (c4_details["1337"]["raw_bpb"] + c4_details["2027"]["raw_bpb"])

    jobs = []
    for seed in (1337, 2027):
        for name, cfg_i, steps_i, kw_i in arm_specs:
            jobs.append((name, dict(kw_i), dict(cfg_i), seed, data_cache_path, aux_ta_path, steps_i, 4))

    print(f"[ablate_exp07_b3] launching {len(jobs)} jobs via 2-worker pool (6 arms x 2 seeds)...", flush=True)
    t0 = time.perf_counter()
    results = collections.defaultdict(dict)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(run_b3_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            name, seed, res = fut.result()
            results[name][str(seed)] = res

    print(f"\n=== EXP07 BATCH 1+2+3 FULL 19-ARM x 2-SEED SUMMARY ({time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    for name, _, _, _ in arm_specs:
        s1 = results[name]["1337"]
        s2 = results[name]["2027"]
        m_raw = 0.5 * (s1["raw_bpb"] + s2["raw_bpb"])
        m_pema = 0.5 * (s1["pema_bpb"] + s2["pema_bpb"])
        m_nll = 0.5 * (s1["raw_nll"] + s2["raw_nll"])
        wins_vs_c4 = int(s1["raw_bpb"] < c4_details["1337"]["raw_bpb"]) + int(s2["raw_bpb"] < c4_details["2027"]["raw_bpb"])
        summary[name] = {
            "raw_seeds": [s1["raw_bpb"], s2["raw_bpb"]],
            "pema_seeds": [s1["pema_bpb"], s2["pema_bpb"]],
            "mean_raw_bpb": m_raw,
            "delta_vs_C4": m_raw - c4_mean,
            "delta_vs_A8_smear": m_raw - a8_mean,
            "delta_vs_A0_ctrl": m_raw - a0_mean,
            "mean_pema_bpb": m_pema,
            "mean_raw_nll": m_nll,
            "wins_vs_C4": wins_vs_c4,
            "details": results[name],
        }

    ranked = sorted(
        [(k, v["details"]["1337"]["raw_bpb"], v["details"]["2027"]["raw_bpb"], v["mean_raw_bpb"]) for k, v in summary.items()],
        key=lambda x: x[3],
    )
    for rk_i, (k, s1_v, s2_v, m_v) in enumerate(ranked, 1):
        w_c4 = int(s1_v < c4_details["1337"]["raw_bpb"]) + int(s2_v < c4_details["2027"]["raw_bpb"])
        nll_v = 0.5 * (summary[k]["details"]["1337"]["raw_nll"] + summary[k]["details"]["2027"]["raw_nll"])
        print(
            f"  #{rk_i:2d} {k:<28s} | s1={s1_v:.5f} s2={s2_v:.5f} | mean={m_v:.5f} "
            f"(ΔC4={m_v - c4_mean:+.5f}, ΔA8={m_v - a8_mean:+.5f}, ΔA0={m_v - a0_mean:+.5f}) [{w_c4}/2 vs C4] | nll={nll_v:.4f}",
            flush=True,
        )

    out_path = "/workspace/scripts/ablate_inkling2_exp07_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
