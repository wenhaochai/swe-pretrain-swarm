#!/usr/bin/env python3
"""Batch-4 Controlled 2-Seed (1337, 2027) Tiebreaker (`E1..E4`) on Unseen `/data/train` Repos (`0` `/data/dev` reads).

Completes our 23-arm x 2-seed (`46` runs) unseen-repo factorial on `Inkling 2 Mini`:
  - E1_unloop12_c4_eq96:   12L p=1 (`5:1`, `block=3`, 4 blocks),  96 steps, pure C4 (`use_subscale=False`) — 1-factor vs C4 (3.07719) & D6 (3.07298)
  - E2_unloop12_c4_eqtime: 12L p=1 (`5:1`, `block=3`, 4 blocks), 115 steps (1.20x unckpt `N_loc=32768` vs split-ckpt p=3), pure C4 (`use_subscale=False`)
  - E3_unloop9_c4_eqtime:   9L p=1 (`5:1`, `block=3`, 3 blocks), 144 steps (1.50x `18L p=1` analog), pure C4 (`use_subscale=False`)
  - E4_loop6_c4_canond:     6L p=3 (`5:1`, `block=2`, 10 visits), 96 steps, pure C4 + Canon-D (`lr_scale=3.0, wd=0.0`)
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
import ablate_inkling2_exp07_b3 as E7B3
import ablate_inkling2_lexve as AB

M69 = AB.M69


def canon_d_fp32(x: torch.Tensor, w: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
    w0, w1, w2 = w[0, 0], w[1, 0], w[2, 0]
    acc = x
    if x.shape[0] > 1:
        acc = acc + w2 * F.pad(x[:-1] * s1, (0, 0, 1, 0))
    if x.shape[0] > 2:
        acc = acc + w1 * F.pad(x[:-2] * s2, (0, 0, 2, 0))
    if x.shape[0] > 3:
        acc = acc + w0 * F.pad(x[:-3] * s3, (0, 0, 3, 0))
    return acc


class Inkling2Exp07B4Model(E7B3.Inkling2Exp07B3Model):
    def __init__(self, cfg: dict, srows: torch.Tensor, b_prior: torch.Tensor, use_canon_d: bool = False, **kw):
        super().__init__(cfg, srows, b_prior, **kw)
        self.use_canon_d = bool(use_canon_d)
        L = self.core.c["layers"]
        I = self.core.c["inter"]
        if self.use_canon_d:
            self.canon_d_gate = nn.ParameterList([nn.Parameter(torch.zeros(3, 1, I)) for _ in range(L)])
            self.canon_d_up = nn.ParameterList([nn.Parameter(torch.zeros(3, 1, I)) for _ in range(L)])
        else:
            self.canon_d_gate = nn.ParameterList()
            self.canon_d_up = nn.ParameterList()

    @torch.no_grad()
    def init_weights(self, seed: int):
        super().init_weights(seed)
        if self.use_canon_d:
            for cg, cu in zip(self.canon_d_gate, self.canon_d_up):
                cg.zero_()
                cu.zero_()

    def _visit_block(self, blk, hidden_states: torch.Tensor, x0_anchor: torch.Tensor, normed_blocks: list, messages, bmeta, b_idx: int):
        if not self.use_canon_d:
            return super()._visit_block(blk, hidden_states, x0_anchor, normed_blocks, messages, bmeta, b_idx)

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
        gate_m = canon_d_fp32(F.linear(h_mlp, blk.gate_proj.weight), self.canon_d_gate[li], s1, s2, s3)
        up_m = canon_d_fp32(F.linear(h_mlp, blk.up_proj.weight), self.canon_d_up[li], s1, s2, s3)
        act = M69.softcap(gate_m, blk.gate_cap) * torch.sigmoid(gate_m) * M69.softcap(up_m, blk.up_cap)
        m_f32 = AB.static_sconv_fp32(F.linear(act, blk.down_proj.weight), blk.post_mlp_sconv, s1, s2, s3)
        return residual + m_f32, normed_br


def run_b4_worker(job):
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
    model = Inkling2Exp07B4Model(cfg, aux["srows"], aux["b_prior"], **arm_kw)
    model.init_weights(seed)

    muon_params = [p for blk in model.core.layers for _, p in blk.named_parameters() if p.ndim == 2]
    muon_ids = {id(p) for p in muon_params}
    head_p = model.core.lm_head.weight
    canon_ids = {id(p) for p in list(model.canon_d_gate) + list(model.canon_d_up)}
    canon_params = [p for p in model.parameters() if id(p) in canon_ids]
    adam_base_params = [
        p for p in model.parameters()
        if id(p) not in muon_ids and id(p) != id(head_p) and id(p) not in canon_ids and p.numel() > 0
    ]

    total_p = sum(p.numel() for p in model.parameters())
    trunk_non_emb = total_p - model.core.embed.weight.numel() - head_p.numel()

    peak_muon_lr = 0.020
    peak_adam_lr = 0.008
    param_groups = [{"params": adam_base_params, "lr": peak_adam_lr, "weight_decay": 0.01, "lr_mult": 1.0}]
    if canon_params:
        param_groups.append({"params": canon_params, "lr": peak_adam_lr * 3.0, "weight_decay": 0.0, "lr_mult": 3.0})
    opt_adam = torch.optim.AdamW(param_groups, lr=peak_adam_lr, betas=(0.9, 0.95), eps=1e-8)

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
            grp["lr"] = lr_a * float(grp.get("lr_mult", 1.0))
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
    xb = d["tr_data"][0][:2, :128].clone()
    m_c4 = E7.Inkling2Exp07Ablation(cfg, aux["srows"], aux["b_prior"], use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True)
    m_c4.init_weights(1337)
    m_cd = Inkling2Exp07B4Model(
        cfg, aux["srows"], aux["b_prior"],
        use_canon_d=True, use_subscale=False, use_k_rms=False,
        use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True,
    )
    m_cd.init_weights(1337)
    diff = float((m_c4(xb, eos_id) - m_cd(xb, eos_id)).abs().max().item())
    assert diff == 0.0, f"Canon-D zero-init parity mismatch: {diff}"

    # Verify <eos> isolation of canon_d_fp32
    xb_eos = xb.clone()
    xb_eos[0, 63] = eos_id
    out_orig = m_cd(xb_eos, eos_id)[:, 64:].detach()
    xb_pert = xb_eos.clone()
    xb_pert[0, :63] = (xb_pert[0, :63] + 17) % (V - 5)
    with torch.no_grad():
        for cg, cu in zip(m_cd.canon_d_gate, m_cd.canon_d_up):
            cg.fill_(0.25)
            cu.fill_(-0.15)
    out_a = m_cd(xb_eos, eos_id)[0, 64:]
    out_b = m_cd(xb_pert, eos_id)[0, 64:]
    eos_diff = float((out_a - out_b).abs().max().item())
    assert eos_diff <= 1e-6, f"Canon-D <eos> leak: {eos_diff}"
    print(f"[selftest_b4] PASS | CanonD_step0_diff={diff:.2e} | CanonD_eos_diff={eos_diff:.2e}", flush=True)


def main():
    data_cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    aux_ta_path = "/tmp/ablate_exp07_aux_ta.pt"
    run_selftest(aux_ta_path, data_cache_path)
    if "--selftest_only" in sys.argv:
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

    c4_base = dict(
        use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True,
        head_mode="linear", use_blexmixv=False, use_subscale=False, use_k_rms=False,
    )
    cfg_unloop12 = {**base_cfg, "layers": 12, "n_layers_per_attn_res_block": 3, "loop_num_passes": 1}
    cfg_unloop9 = {**base_cfg, "layers": 9, "n_layers_per_attn_res_block": 3, "loop_num_passes": 1}

    arms = [
        ("E1_unloop12_c4_eq96",   {**c4_base, "use_canon_d": False, "full_every": 6}, cfg_unloop12,  96),
        ("E2_unloop12_c4_eqtime", {**c4_base, "use_canon_d": False, "full_every": 6}, cfg_unloop12, 115),
        ("E3_unloop9_c4_eqtime",  {**c4_base, "use_canon_d": False, "full_every": 6}, cfg_unloop9,  144),
        ("E4_loop6_c4_canond",    {**c4_base, "use_canon_d": True,  "full_every": 6}, base_cfg,      96),
    ]
    seeds = [1337, 2027]
    batch_size = 4
    jobs = [
        (name, dict(kw), dict(cfg), sd, data_cache_path, aux_ta_path, st, batch_size)
        for sd in seeds
        for (name, kw, cfg, st) in arms
    ]

    res_path = "/workspace/scripts/ablate_inkling2_exp07_results.json"
    with open(res_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    a0_details = summary["A0_inkling2_ctrl"]["details"]
    a8_details = summary["A8_smear_only"]["details"]
    c4_details = summary["C4_smear_dualsurf_tapmi"]["details"]
    a0_mean = 0.5 * (a0_details["1337"]["raw_bpb"] + a0_details["2027"]["raw_bpb"])
    a8_mean = 0.5 * (a8_details["1337"]["raw_bpb"] + a8_details["2027"]["raw_bpb"])
    c4_mean = 0.5 * (c4_details["1337"]["raw_bpb"] + c4_details["2027"]["raw_bpb"])

    print(f"[ablate_exp07_b4] launching {len(jobs)} jobs via 2-worker pool ({len(arms)} arms x {len(seeds)} seeds)...", flush=True)
    t_all = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = collections.defaultdict(dict)

    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(run_b4_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            name, sd, r = fut.result()
            results[name][str(sd)] = r

    dt_all = time.perf_counter() - t_all
    for name, _, _, _ in arms:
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
    print(f"\n=== EXP07 BATCH 1+2+3+4 FULL {len(ranked)}-ARM x 2-SEED SUMMARY ({dt_all:.1f}s wall) ===", flush=True)
    for rk_i, (k, s1_v, s2_v, m_v) in enumerate(ranked, 1):
        w_c4 = int(s1_v < c4_details["1337"]["raw_bpb"]) + int(s2_v < c4_details["2027"]["raw_bpb"])
        nll_v = 0.5 * (summary[k]["details"]["1337"]["raw_nll"] + summary[k]["details"]["2027"]["raw_nll"])
        print(
            f"  #{rk_i:2d} {k:<28s} | s1={s1_v:.5f} s2={s2_v:.5f} | mean={m_v:.5f} "
            f"(ΔC4={m_v - c4_mean:+.5f}, ΔA8={m_v - a8_mean:+.5f}, ΔA0={m_v - a0_mean:+.5f}) [{w_c4}/2 vs C4] | nll={nll_v:.4f}",
            flush=True,
        )

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {res_path}", flush=True)


if __name__ == "__main__":
    main()
