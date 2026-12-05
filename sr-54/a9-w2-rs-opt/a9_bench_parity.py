"""Unified Area A9 (`Part A v3` `sr-54` + `Part B v6` `@sr-27` + `Part C v2.1` `@sr-36`) 8xH100
verification, 3-arm 4-shape paired step benchmark, and 200-step `seed=0` loss-parity harness.

Executed before `clock.init()` on 8xH100 (non-smoke lane), leaving HBM and model state clean before
the clocked 200-step `130M` `seed=0` run (`part_abc`) and official judge Dev scoring under `inference_mode`:
  1. SM90 hardware `0.0`-diff kernel checks (`verify_bucket_pack_cuda` + `verify_sr27_cuda`) and
     8-rank `fp32` unit & 3-way `rank_state_dict()` / `load_rank_state_dict()` cross-resume parity
     across `base`, `part_a`, and `part_abc`.
  2. Paired 3-arm (`base`, `part_a`, `part_abc`) back-to-back (`train_ot_ink.py` regime, `qk_l2_clip=16.0`)
     8xH100 ladder benchmarks (`median ms/step` after 20 warmup steps, `max over ranks`, plus decomposed
     `fwd_ce_ms`, `bwd_ms`, `opt_ms`, and `peak_mem_gb`) across all 4 official ladder shapes:
       - `130m_ladder`: `(12,  512,  576,  8/2,  64; B=16, micro=2, ckpt=0)` — 50 steps (20 warmup + 30 timed)
       - `300m`:        `(12,  768, 2688, 12/4,  64; B=16, micro=2, ckpt=0)` — 45 steps (20 warmup + 25 timed)
       - `520m`:        `(24, 1024, 3328, 16/4,  64; B=32, micro=1, ckpt=0)` — 40 steps (20 warmup + 20 timed)
       - `1.2b`:        `(18, 2048, 5696, 16/4, 128; B=32, micro=1, ckpt=1)` — 36 steps (20 warmup + 16 timed, `gd_g1h128`)
  3. `130m` `(12, 512, 576, 8/2, 64; B=16, micro=2, ckpt=0)` 200-step `seed=0` per-step synchronized
     (`nanotb.clock` regime) `base` and `part_a` runs (20 warmup + 180 timed steps each), paired directly
     against the clocked 200-step `seed=0` main run (`part_abc`).
"""
from __future__ import annotations

import atexit
import copy
import gc
import json
import math
import os
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _pt_grad_ckpt

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr27_comm_ag
import sr54_comm_rs

_SUMMARY_LINES: list[str] = []

ARM_FLAGS: dict[str, dict[str, bool]] = {
    "base": {"rs_overlap": False, "ag_overlap": False, "zero1_adam": False, "dual_pg": False, "w2_fused_scatter": False},
    "part_a": {"rs_overlap": True, "ag_overlap": False, "zero1_adam": False, "dual_pg": False, "w2_fused_scatter": True},
    "part_abc_w1": {"rs_overlap": True, "ag_overlap": True, "zero1_adam": True, "dual_pg": True, "w2_fused_scatter": False},
    "part_abc": {"rs_overlap": True, "ag_overlap": True, "zero1_adam": True, "dual_pg": True, "w2_fused_scatter": True},
}


def emit_a9(tag: str, payload: dict, rank: int = 0) -> None:
    if rank != 0:
        return
    line = f"[a9:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    for ln in _SUMMARY_LINES:
        print("[a9 summary] " + ln, flush=True)


atexit.register(_atexit_summary)


# ==============================================================================
# 1. 8-Rank FP32 Unit & 3-Way State-Dict Cross-Resume Verification
# ==============================================================================
def _make_unit_cfg(layers: int = 6, loop_passes: int = 1, ckpt: bool = False) -> dict:
    return dict(
        M.CONFIG,
        vocab=256,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=layers,
        hidden=64,
        inter=128,
        heads=4,
        kv_heads=2,
        head_dim=16,
        qk_l2_clip_threshold=8.0,
        seq_len=64,
        sliding_window_size=32,
        d_rel=16,
        rel_extent=32,
        sconv_kernel_size=4,
        loop_start=3 if loop_passes > 1 else min(3, layers - 1),
        loop_end=layers,
        loop_num_passes=loop_passes,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=ckpt,
        full_attn_every=3,
        full_attn_offset=2,
        use_split_band=False,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


def _fp32_dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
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
    return (y + xf) * (1.0 / 3.0)


def _fp32_msg_gate(gm: M.MessageGate, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=gm.eps)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=gm.eps)
    g = F.linear(torch.cat([nh, nm], dim=-1), gm.down_proj.weight.float())
    fg = torch.tanh(F.linear(g, gm.forget_gate_proj.weight.float()))
    mg = torch.tanh(F.linear(g, gm.message_gate_proj.weight.float()))
    return (1.0 - fg) * hf + mg * mf


def _fp32_message_attn_res_all(
    prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    p_norm = M.unweighted_rms_norm_f32(prev_hidden.float(), eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k : k + 1] * states[k].float().unsqueeze(1)
    return out.permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _MLP_POST(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure IEEE-754 FP32 MLP + short-conv matching `model._MLP_POST` (`wg` at `args[2]` for `sr27_comm_ag` hook)."""
    h = M.rms_norm_f32(mlp_in_f32.float(), ln_w, eps)
    gate = F.linear(h, wg.float())
    up = F.linear(h, wu.float())
    act = M.softcap(gate, gate_cap) * torch.sigmoid(gate) * M.softcap(up, up_cap)
    out = F.linear(act, wd.float())
    res = M._static_sconv_ref(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


class _Fp32UnitBlock(M.Block):
    """Exact IEEE-754 FP32 `M.Block` subclass (never casts to BF16 or calls `inkling_attn_fused` on CUDA)."""

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        _doc_start, _doc_end, log_scale, same1, same2, same3, cu_seqlens, _bounds_sl, _far_or_fl = meta
        hs = hidden_states.float()
        block_residual = hs
        N = hs.shape[0]

        if self.is_sliding:
            h_in = hs if self.attn_res_query is None else M._block_attn_res_impl(
                normed_blocks, hs, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps)
            else:
                qm, km, vm, _mm = messages
                q_in = M.rms_norm_f32(_fp32_msg_gate(self.q_msg_gate, h_in, qm), self.input_layernorm, self.eps)
                k_in = M.rms_norm_f32(_fp32_msg_gate(self.k_msg_gate, h_in, km), self.input_layernorm, self.eps)
                v_in = M.rms_norm_f32(_fp32_msg_gate(self.v_msg_gate, h_in, vm), self.input_layernorm, self.eps)

            q_raw = F.linear(q_in, self.q_proj.weight.float()).view(N, self.H, self.hd)
            q = M.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip).float()
            k_raw = F.linear(k_in, self.k_proj.weight.float())
            k_conv = M._static_sconv_ref(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip).float()
            v_raw = F.linear(v_in, self.v_proj.weight.float())
            v_conv = M._static_sconv_ref(v_raw, self.v_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps)
            sinks = F.linear(q_in, self.sink_proj.weight.float())
            rel_raw = F.linear(q_in, self.rel_linear.weight.float()).view(N, self.H, self.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float()
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hs
            else:
                qh, kh, vh = M._block_attn_res_impl(normed_blocks, hs, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _mm = messages
                qh = _fp32_msg_gate(self.q_msg_gate, qh, qm)
                kh = _fp32_msg_gate(self.k_msg_gate, kh, km)
                vh = _fp32_msg_gate(self.v_msg_gate, vh, vm)
            q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps)
            k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps)
            v_in = M.rms_norm_f32(vh, self.v_input_layernorm, self.eps)

            ls = log_scale.float()[:, None, None]
            q_raw = F.linear(q_in, self.q_proj.weight.float()).view(N, self.H, self.hd)
            q = M.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls
            k_raw = F.linear(k_in, self.k_proj.weight.float())
            k_conv = _fp32_dynamic_sconv(
                k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip).float()
            v_raw = F.linear(v_in, self.v_proj.weight.float())
            v_conv = _fp32_dynamic_sconv(
                v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps)
            sinks = F.linear(q_in, self.sink_proj.weight.float())
            rel_raw = F.linear(q_in, self.rel_linear.weight.float()).view(N, self.H, self.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls

        attn_out = M.inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight.float(), sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        ).float()
        gate_o = torch.sigmoid(F.linear(q_in, self.o_gate_proj.weight.float()))
        proj_o = F.linear(attn_out.reshape(N, -1) * gate_o, self.o_proj.weight.float())
        a_f32 = M._static_sconv_ref(proj_o, self.post_attn_sconv, same1, same2, same3).float()
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()

        if self.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(block_residual, self.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual + a_f32

        m_in = M._block_attn_res_impl(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = _fp32_msg_gate(self.mlp_msg_gate, m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale,
        )
        return residual + m_f32, normed_br


class _Fp32UnitInklingModel(M.Inkling2Mini):
    """Exact parameter-identical `Inkling2Mini` subclass whose `hidden()` executes strictly in IEEE-754 FP32."""

    def __init__(self, c=M.CONFIG):
        super().__init__(c)
        self.layers = nn.ModuleList([_Fp32UnitBlock(self.c, i) for i in range(self.c["layers"])])

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, None, None)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows).float()
        else:
            x_emb = self.embed(ids).float()
        hidden_states = M.rms_norm_f32(x_emb, self.embed_norm, eps)
        if self.smear_proj is not None:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.float().unsqueeze(0)) + self.smear_bias.float()
            )
            if hidden_states.shape[0] > 1:
                prev_h = F.pad(hidden_states[:-1] * same1, (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states)
            hidden_states = (1.0 - g_sm) * hidden_states + g_sm * prev_h

        normed_blocks: list = []
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        if n_passes == 1:
            for blk in self.layers:
                if use_ckpt:
                    new_h, nbr = _pt_grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = _pt_grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = _fp32_message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = _pt_grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, self.final_input_query, eps)
        return M.rms_norm_f32(final_h, self.norm, eps)


def _make_unit_surface_rows(vocab: int, device: torch.device) -> torch.Tensor:
    pieces = [b""] * 4 + [f" tok_{i % 37}_{i // 37}".encode("ascii") for i in range(vocab - 4)]
    return LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3)).to(device=device, dtype=torch.long)


def _extract_full_adam_params(mod: M.Inkling2Mini) -> list[torch.Tensor]:
    out = [mod.embed.weight.detach().float().clone()]
    for p in mod.parameters():
        if p.ndim != 2:
            out.append(p.detach().float().clone())
    return out


def _run_nccl_unit_steps(
    cfg: dict,
    device: torch.device,
    rank: int,
    world: int,
    arm_name: str,
    steps: int = 4,
    n_micro: int = 2,
    resume_from: tuple | None = None,
    start_step: int = 0,
):
    flags = ARM_FLAGS[arm_name]
    is_cuda = (device.type == "cuda")
    is_gloo = (world > 1 and dist.is_initialized() and dist.get_backend() == "gloo")

    torch.manual_seed(777)
    if is_cuda:
        torch.cuda.manual_seed(777)
    mod = _Fp32UnitInklingModel(cfg).to(device)
    mod.init_weights(seed=0)
    # Run trunk & head in pure IEEE-754 FP32 so forward/backward/PolarExpress arithmetic is exact
    mod.float()
    s_rows = _make_unit_surface_rows(cfg["vocab"], device)
    mod.surface_rows = s_rows.clone()
    mod.head_surface_rows = s_rows.clone()
    LEX.zero_non_owner_(mod.embed.weight.data, mod.surface_rows)
    LEX.zero_non_owner_(mod.lm_head.weight.data, mod.head_surface_rows)

    opt = OZ.ShardedInklingMuonH(
        mod,
        rank=rank,
        world=world,
        act_dtype=torch.float32,
        horizon_b2=True,
        mom_warm_steps=10,
        emb_wd=0.04,
        muon_wd=0.01,
        head_wd=0.01,
        head_row_eq=0.15,
        rs_layers_per_bucket=2,
        **flags,
    )
    if resume_from is not None:
        mod_sd, rank_sd, shared_sd = resume_from
        mod.load_state_dict({k: v.to(device) for k, v in mod_sd.items()}, strict=True)
        opt.load_rank_state_dict(rank_sd, shared_sd)

    V = cfg["vocab"]
    T = 32
    stats_hist = []

    for s in range(start_step, steps):
        opt.zero_grads()
        aux_buf = torch.zeros(17, dtype=torch.float32, device=device)
        gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32, device=device)
        gW_tmp = torch.empty((V, cfg["hidden"] // 2), dtype=torch.float32, device=device)
        head_works = []

        for m_i in range(n_micro):
            g_gen = torch.Generator(device="cpu").manual_seed(10000 + s * 100 + rank * 10 + m_i)
            ids = torch.randint(4, V, (2, T), generator=g_gen, dtype=torch.long).to(device)
            ids[0, 15] = cfg["eos_id"]
            tgt = torch.roll(ids, -1, dims=1).reshape(-1)
            cu, mx = M.doc_boundaries(ids, eos_id=cfg["eos_id"])

            h = mod.hidden(ids.reshape(-1), cu, mx).float()
            h_req = h.detach().requires_grad_(True)
            W_req = opt.head_act.detach().float().requires_grad_(True)
            logits = h_req @ W_req.t()
            loss_m = F.cross_entropy(logits, tgt) / float(n_micro)
            loss_m.backward()
            gW_m = W_req.grad.clone()
            LEX.scatter_surface_grad_(gW_m, mod.head_surface_rows, gW_tmp)
            gW_acc[:V].add_(gW_m)

            if m_i == n_micro - 1:
                if world > 1:
                    if is_gloo:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        head_works.append(
                            dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )
                opt.begin_backward_comm()
            h.backward(h_req.grad.to(h.dtype))
            aux_buf.add_(
                torch.arange(1, 18, dtype=torch.float32, device=device) * float((rank + 1) * (m_i + 1) * (s + 1))
            )

        st = opt.step(
            lr=0.003,
            adam_lr=0.001,
            gW_full_or_pad=gW_acc,
            head_works_list=head_works,
            mom_cd_frac=0.1 * s,
            batch_mult=1.0,
            fball_radius_scale=0.95,
            aux_ar_buf=(aux_buf if world > 1 else None),
        )
        opt._ag_engine.finish_all()
        if opt.zero1_adam is not None:
            opt.zero1_adam.wait_all_gather()
        stats_hist.append(
            (
                float(st["gnorm_head"].item()),
                float(st["gnorm_muon"].item()),
                float(st["gnorm_emb"].item()),
                float(st["gnorm_adam"].item()),
                aux_buf.clone(),
                {k: opt.to_stock_shard(v, k).clone() for k, v in opt.g_sh_buf.items()},
            )
        )
    return mod, opt, stats_hist


def _compare_unit_arms(
    mode_name: str,
    rank: int,
    mod_b: M.Inkling2Mini,
    opt_b: OZ.ShardedInklingMuonH,
    hist_b: list,
    mod_x: M.Inkling2Mini,
    opt_x: OZ.ShardedInklingMuonH,
    hist_x: list,
) -> tuple[float, float, float, float]:
    max_g = 0.0
    max_p = 0.0
    max_norm = 0.0
    max_adam = 0.0

    for s_idx, (hb, hx) in enumerate(zip(hist_b, hist_x)):
        for m_i in range(4):
            nd = abs(hb[m_i] - hx[m_i])
            rel_nd = nd / max(1.0, abs(hb[m_i]))
            max_norm = max(max_norm, rel_nd)
            tol_n = 1e-5 if s_idx == 0 else 5e-4
            assert rel_nd <= tol_n, f"[{mode_name} r{rank} s{s_idx}] norm[{m_i}] diff={nd} (rel={rel_nd})"
        if opt_b.world > 1:
            assert torch.allclose(hb[4], hx[4], atol=1e-5, rtol=1e-5)
        for k in hb[5]:
            gd = float((hb[5][k] - hx[5][k]).abs().max().item())
            max_g = max(max_g, gd)
            tol_g = 1e-6 if s_idx == 0 else 2e-4
            assert gd <= tol_g, f"[{mode_name} r{rank} s{s_idx}] g_sh_buf[{k}] diff={gd}"

    for k in opt_b.P_sh:
        pb_s = opt_b.to_stock_shard(opt_b.P_sh[k], k)
        px_s = opt_x.to_stock_shard(opt_x.P_sh[k], k)
        pd = float((pb_s - px_s).abs().max().item())
        max_p = max(max_p, pd)
        assert pd <= 2e-4, f"[{mode_name} r{rank}] P_sh[{k}] diff={pd}"

    hd = float((opt_b.head_act[: opt_b.head_vocab] - opt_x.head_act[: opt_x.head_vocab]).abs().max().item())
    max_p = max(max_p, hd)
    assert hd <= 2e-4, f"[{mode_name} r{rank}] head_act diff={hd}"

    for pb, px in zip(_extract_full_adam_params(mod_b), _extract_full_adam_params(mod_x)):
        ad = float((pb - px).abs().max().item())
        max_adam = max(max_adam, ad)
        assert ad <= 2e-4, f"[{mode_name} r{rank}] adam param diff={ad}"

    return max_g, max_p, max_norm, max_adam


def run_nccl_fp32_unit_tests(device: torch.device, rank: int, world: int) -> dict:
    t0 = time.perf_counter()
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_fp32_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        if device.type == "cuda" or os.environ.get("TRITON_INTERPRET", "0") == "1":
            r0_err = [None]
            if rank == 0:
                try:
                    sr54_comm_rs.verify_bucket_pack_cuda(device)
                    sr27_comm_ag.verify_sr27_cuda(device)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    r0_err = [f"{type(exc).__name__}: {exc}"]
            if world > 1 and dist.is_initialized():
                dist.broadcast_object_list(r0_err, src=0)
            if r0_err[0] is not None:
                raise RuntimeError(f"[unit_nccl_fp32 rank0 kernel verify failed] {r0_err[0]}")

        max_a_g = max_a_p = max_a_norm = 0.0
        max_abc_g = max_abc_p = max_abc_norm = max_abc_adam = 0.0
        max_res_diff = 0.0

        for mode_name, cfg, n_u_steps in (
            ("unlooped", _make_unit_cfg(layers=6, loop_passes=1, ckpt=False), 3),
            ("split_ckpt", _make_unit_cfg(layers=6, loop_passes=1, ckpt=True), 1),
            ("looped_2pass", _make_unit_cfg(layers=6, loop_passes=2, ckpt=False), 1),
        ):
            mod_b, opt_b, hist_b = _run_nccl_unit_steps(
                cfg, device, rank, world, arm_name="base", steps=n_u_steps, n_micro=2
            )
            mod_a, opt_a, hist_a = _run_nccl_unit_steps(
                cfg, device, rank, world, arm_name="part_a", steps=n_u_steps, n_micro=2
            )
            mod_abc, opt_abc, hist_abc = _run_nccl_unit_steps(
                cfg, device, rank, world, arm_name="part_abc", steps=n_u_steps, n_micro=2
            )

            ga, pa, na, _ = _compare_unit_arms(f"{mode_name}:part_a", rank, mod_b, opt_b, hist_b, mod_a, opt_a, hist_a)
            max_a_g = max(max_a_g, ga)
            max_a_p = max(max_a_p, pa)
            max_a_norm = max(max_a_norm, na)

            gc_d, pc_d, nc_d, ac_d = _compare_unit_arms(
                f"{mode_name}:part_abc", rank, mod_b, opt_b, hist_b, mod_abc, opt_abc, hist_abc
            )
            max_abc_g = max(max_abc_g, gc_d)
            max_abc_p = max(max_abc_p, pc_d)
            max_abc_norm = max(max_abc_norm, nc_d)
            max_abc_adam = max(max_abc_adam, ac_d)

            # `rank_state_dict()` is collective when `zero1_adam` is active; verify identical schema across all 3 arms
            sd_b = opt_b.rank_state_dict()
            sd_a = opt_a.rank_state_dict()
            sd_abc = opt_abc.rank_state_dict()
            assert set(sd_b.keys()) == set(sd_a.keys()) == set(sd_abc.keys())

            if mode_name == "unlooped":
                # 3-way cross-resume: `part_abc` @ step 1 -> `base` & `part_abc`, and `base` @ step 1 -> `part_abc`
                mod_s2_abc, opt_s2_abc, _ = _run_nccl_unit_steps(
                    cfg, device, rank, world, arm_name="part_abc", steps=1, n_micro=2
                )
                msd2_abc = {k: v.detach().cpu().clone() for k, v in mod_s2_abc.state_dict().items()}
                rsd2_abc = opt_s2_abc.rank_state_dict()
                obj_abc = [rsd2_abc if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(obj_abc, src=0)
                shared2_abc = obj_abc[0]
                opt_s2_abc.close()

                mod_s2_b, opt_s2_b, _ = _run_nccl_unit_steps(
                    cfg, device, rank, world, arm_name="base", steps=1, n_micro=2
                )
                msd2_b = {k: v.detach().cpu().clone() for k, v in mod_s2_b.state_dict().items()}
                rsd2_b = opt_s2_b.rank_state_dict()
                obj_b = [rsd2_b if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(obj_b, src=0)
                shared2_b = obj_b[0]
                opt_s2_b.close()

                mod_res_abc_to_b, opt_res_abc_to_b, _ = _run_nccl_unit_steps(
                    cfg, device, rank, world, arm_name="base", steps=3, n_micro=2,
                    resume_from=copy.deepcopy((msd2_abc, rsd2_abc, shared2_abc)), start_step=1,
                )
                mod_res_abc_to_abc, opt_res_abc_to_abc, _ = _run_nccl_unit_steps(
                    cfg, device, rank, world, arm_name="part_abc", steps=3, n_micro=2,
                    resume_from=copy.deepcopy((msd2_abc, rsd2_abc, shared2_abc)), start_step=1,
                )
                mod_res_b_to_abc, opt_res_b_to_abc, _ = _run_nccl_unit_steps(
                    cfg, device, rank, world, arm_name="part_abc", steps=3, n_micro=2,
                    resume_from=copy.deepcopy((msd2_b, rsd2_b, shared2_b)), start_step=1,
                )

                for k in opt_b.P_sh:
                    pb_s = opt_b.to_stock_shard(opt_b.P_sh[k], k)
                    pr_b_to_abc_s = opt_res_b_to_abc.to_stock_shard(opt_res_b_to_abc.P_sh[k], k)
                    max_res_diff = max(
                        max_res_diff,
                        float((opt_b.P_sh[k] - opt_res_abc_to_b.P_sh[k]).abs().max().item()),
                        float((opt_abc.P_sh[k] - opt_res_abc_to_abc.P_sh[k]).abs().max().item()),
                        float((pb_s - pr_b_to_abc_s).abs().max().item()),
                    )
                for pb, pr1, pr2 in zip(
                    _extract_full_adam_params(mod_b),
                    _extract_full_adam_params(mod_res_abc_to_b),
                    _extract_full_adam_params(mod_res_b_to_abc),
                ):
                    max_res_diff = max(
                        max_res_diff,
                        float((pb - pr1).abs().max().item()),
                        float((pb - pr2).abs().max().item()),
                    )
                for pa_full, pr_abc in zip(
                    _extract_full_adam_params(mod_abc),
                    _extract_full_adam_params(mod_res_abc_to_abc),
                ):
                    max_res_diff = max(max_res_diff, float((pa_full - pr_abc).abs().max().item()))
                assert max_res_diff <= 2e-4, f"3-way cross-resume mismatch: {max_res_diff}"

                opt_res_abc_to_b.close()
                opt_res_abc_to_abc.close()
                opt_res_b_to_abc.close()
                del mod_s2_abc, opt_s2_abc, mod_s2_b, opt_s2_b
                del mod_res_abc_to_b, opt_res_abc_to_b, mod_res_abc_to_abc, opt_res_abc_to_abc, mod_res_b_to_abc, opt_res_b_to_abc

            opt_b.close()
            opt_a.close()
            opt_abc.close()
            del mod_b, opt_b, mod_a, opt_a, mod_abc, opt_abc, hist_b, hist_a, hist_abc

        stats_t = torch.tensor(
            [max_a_g, max_a_p, max_a_norm, max_abc_g, max_abc_p, max_abc_norm, max_abc_adam, max_res_diff],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(stats_t, op=dist.ReduceOp.MAX)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        res = {
            "ok": True,
            "part_a_max_g_sh_diff": float(stats_t[0].item()),
            "part_a_max_P_sh_diff": float(stats_t[1].item()),
            "part_a_max_gnorm_diff": float(stats_t[2].item()),
            "part_abc_max_g_sh_diff": float(stats_t[3].item()),
            "part_abc_max_P_sh_diff": float(stats_t[4].item()),
            "part_abc_max_gnorm_diff": float(stats_t[5].item()),
            "part_abc_max_adam_diff": float(stats_t[6].item()),
            "max_3way_resume_diff": float(stats_t[7].item()),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        emit_a9("unit_nccl_fp32", res, rank=rank)
        return res
    finally:
        torch.set_float32_matmul_precision(prev_fp32_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


# ==============================================================================
# 2. Paired 3-Arm 8xH100 Ladder Benchmark & Trajectory Parity Runner
# ==============================================================================
LADDER_BENCH_SPECS = (
    # `(name, L, D, I, H, KV, hd, B, micro, ckpt, warmup_steps, total_bench_steps)`
    ("130m_ladder", 12,  512,  576,  8, 2,  64, 16, 2, 0, 20, 50),
    ("300m",        12,  768, 2688, 12, 4,  64, 16, 2, 0, 20, 45),
    ("520m",        24, 1024, 3328, 16, 4,  64, 32, 1, 0, 20, 40),
    ("1.2b",        18, 2048, 5696, 16, 4, 128, 32, 1, 1, 20, 36),
)


def prepare_shape_kernels(
    device: torch.device,
    rank: int,
    world: int,
    shape_name: str,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    N_micro: int,
) -> str:
    """Reset Dynamo per shape so `base`, `part_a`, and `part_abc` share identical compiled trunk & optim helpers."""
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    size_key = "1_2b" if shape_name == "1.2b" else ("130m" if shape_name.startswith("130m") else shape_name)
    ks = M.configure_kernel_set("auto", size=size_key)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (ks == "gd_joint_opt")
    if ks == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(hidden), int(kv_heads) * int(head_dim)})
        obj = [{c: "triton" for c in cs_list}, []]
        if rank == 0:
            try:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj = [ch, ln]
            except Exception as exc:
                obj = [
                    {c: "triton" for c in cs_list},
                    [f"[sconv_bwd] select_bwd_impl fallback -> triton ({type(exc).__name__}: {exc})"],
                ]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
    else:
        inkling_static_sconv.BWD_IMPL.clear()
    M.compile_blocks()
    OZ.compile_optim_helpers()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return ks


def summarize_timed_arrays(
    step_ms_list: list[float],
    fwd_ms_list: list[float],
    bwd_ms_list: list[float],
    opt_ms_list: list[float],
    loss_gpu: torch.Tensor,
    device: torch.device,
    world: int,
) -> dict:
    """Reduce per-step timings across ranks with `MAX` (Rule 12c) and per-step losses with `AVG` + rank-0."""
    n_t = len(step_ms_list)
    local_mat = torch.tensor(
        [step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list], dtype=torch.float64, device=device
    )
    max_mat = local_mat.clone()
    if world > 1:
        dist.all_reduce(max_mat, op=dist.ReduceOp.MAX)

    step_max = max_mat[0].cpu().tolist()
    fwd_max = max_mat[1].cpu().tolist()
    bwd_max = max_mat[2].cpu().tolist()
    opt_max = max_mat[3].cpu().tolist()
    step_r0 = local_mat[0].cpu().tolist()

    loss_r0 = loss_gpu.detach().float().cpu().tolist()
    loss_glob_t = loss_gpu.detach().double().clone()
    if world > 1:
        dist.all_reduce(loss_glob_t, op=dist.ReduceOp.AVG)
    loss_glob = loss_glob_t.cpu().tolist()

    mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)

    s_sorted = sorted(step_max)
    p10_idx = max(0, int(0.10 * (n_t - 1)))
    p90_idx = min(n_t - 1, int(0.90 * (n_t - 1)))
    return {
        "n_timed": n_t,
        "median_ms": round(float(statistics.median(step_max)), 3),
        "mean_ms": round(float(statistics.mean(step_max)), 3),
        "p10_ms": round(float(s_sorted[p10_idx]), 3),
        "p90_ms": round(float(s_sorted[p90_idx]), 3),
        "r0_median_ms": round(float(statistics.median(step_r0)), 3),
        "fwd_ce_median_ms": round(float(statistics.median(fwd_max)), 3),
        "bwd_median_ms": round(float(statistics.median(bwd_max)), 3),
        "opt_median_ms": round(float(statistics.median(opt_max)), 3),
        "peak_mem_gb": round(float(mem_t[0].item()), 3),
        "loss_r0": loss_r0,
        "loss_glob": loss_glob,
    }


def run_shape_arm(
    *,
    shape_name: str,
    arm_name: str,
    layers: int,
    hidden: int,
    inter: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    B: int,
    micro: int,
    act_ckpt: int,
    n_warmup: int,
    n_steps: int,
    seed: int,
    lr_mult: float,
    T: int,
    ctok: M.CopyTikTok,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    stream,
    device: torch.device,
    rank: int,
    world: int,
    train_mod,
    sync_each_step: bool = False,
) -> dict:
    flags = ARM_FLAGS[arm_name]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    loop_start = min(3, max(0, layers - 1))
    # Official `qk_l2_clip = 16.0` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1.2b` `gd_g1h128`)
    qk_clip = 16.0

    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=eos_id,
        eot_id=eot_id,
        layers=int(layers),
        hidden=int(hidden),
        inter=int(inter),
        heads=int(heads),
        kv_heads=int(kv_heads),
        head_dim=int(head_dim),
        qk_l2_clip_threshold=float(qk_clip),
        seq_len=int(T),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=int(layers),
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )

    total_steps = max(1, stream.n // B)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
        **flags,
    )
    if getattr(opt, "_ag_engine", None) is not None:
        opt._ag_engine.step_has_sync_barrier = bool(sync_each_step)
    opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(3072 // n_micro, N_micro))
    mtp_mod = train_mod.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm

    def _make_mtp_opt():
        return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(16384, N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    n_timed = max(1, n_steps - n_warmup)
    ev_step_marks = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed + 1)]
    ev_fwd_arr = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed)]
    ev_bwd_arr = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed)]
    ev_opt_arr = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed)]
    ev_end_arr = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed)]

    def _run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, ev_idx: int = -1):
        if ev_idx >= 0:
            ev_fwd_arr[ev_idx].record()
        t_frac, lr_cur, af_cur, mom_cd_cur = train_mod.step_wsd_schedule(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_mod.compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
        micro_inputs = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.to(torch.float32)

            ids_1d = ids_2d.reshape(-1)
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()
            w_m = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
            w_tot_sum = w_tot_sum + w_m.sum()

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_m = torch.where(use_conj, raw_phi, -1)
            else:
                conj_m = None

            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap_micro, N_loc - 1)
                    jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                    _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_tot_sum = w2_tot_sum + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap_micro, N_loc - 2)
                    jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                    _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_tot_sum = w3_tot_sum + w3_sel.sum()
            micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
        w_pg = getattr(opt, "pg_ctrl", None)
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=w_pg, async_op=True) if world > 1 else None

        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            if p.grad is not fv:
                p.grad = fv
        head_works.clear()
        if gW_acc is not None:
            gW_acc.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
        args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
        args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
        W_det = None
        emb_det = None
        if mtp_active:
            emb_det = model.embed.weight.detach()
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = (m_i == n_micro - 1)
            h = model.hidden(ids_1d, cu, mx)
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)
            if mtp_active and W_det is None:
                # Sample `head_act` AFTER `model.hidden()` so `Part B` `_ev_head_ready` event is already joined!
                W_det = opt.head_act.detach()

            if n_micro == 1:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                if is_last:
                    head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
            args_nll_sum = args_nll_sum + args_stats_out[0]
            args_cnt_sum = args_cnt_sum + args_stats_out[1]
            loss_step = loss_step + loss_m.detach()

            tot_m = loss_m
            if mtp_active:
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt_1d.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt_1d.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3

            if ev_idx >= 0 and n_micro == 1:
                ev_bwd_arr[ev_idx].record()
            if is_last:
                opt.begin_backward_comm()
            tot_m.backward()

        if ev_idx >= 0:
            ev_opt_arr[ev_idx].record()

        mtp_work = None
        aux_ar_buf = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            if getattr(opt, "use_rs_overlap", False) or getattr(opt, "use_dual_pg", False):
                aux_ar_buf = mtp_flat_buf
            else:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            aux_ar_buf=aux_ar_buf,
        )
        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_norm = mtp_flat_buf.norm()
                mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                for grp in mtp_opt.param_groups:
                    grp["lr"] = mtp_lr
                mtp_opt.step()
        if ev_idx >= 0:
            ev_end_arr[ev_idx].record()
        return loss_step, args_nll_sum, args_cnt_sum

    try:
        # Untimed compile warmup (`zero_lr=True`), restoring exact `seed` weights in-place (`-38.4 GiB` RAM at `1.2B`)
        warm_loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        b_ids, b_cats = warm_loader.next(device)
        warm_loader.stop()
        _run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, ev_idx=-1)
        del b_ids, b_cats
        torch.cuda.synchronize()
        model.init_weights(seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        # Exact `train.py` per-rank RNG seed
        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        torch.cuda.manual_seed(133700 + seed * 100 + rank)

        loader = train_mod.InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        model.train()
        flag = torch.ones(1, dtype=torch.int32, device=device)
        loss_gpu = torch.zeros(n_steps, dtype=torch.float32, device=device)
        step_ms_list: list[float] = []
        fwd_ms_list: list[float] = []
        bwd_ms_list: list[float] = []
        opt_ms_list: list[float] = []
        losses_log_buf: list[torch.Tensor] = []

        try:
            if sync_each_step:
                # Per-step synchronized regime (`nanotb.clock.start()` + `nanotb.clock.stop()` on `130m` 200-step run)
                for s in range(1, n_steps + 1):
                    ids_bl, cats_bl = loader.next(device)
                    t_idx = (s - n_warmup - 1) if (s > n_warmup) else -1
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    loss_s, args_nll_sum_s, args_cnt_sum_s = _run_step(
                        ids_bl, cats_bl, step_1idx=s, zero_lr=False, ev_idx=t_idx
                    )
                    torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if world > 1:
                        dist.broadcast(flag, src=0)
                        _ = bool(flag.item())

                    loss_gpu[s - 1] = loss_s
                    losses_log_buf.append(loss_s)
                    if s % 50 == 0 or s <= 3 or s == n_steps:
                        _ = torch.stack(losses_log_buf).float().mean().item()
                        if rank == 0:
                            _ = float((args_nll_sum_s / args_cnt_sum_s.clamp(min=1.0)).item())
                        losses_log_buf.clear()

                    if t_idx >= 0:
                        step_ms_list.append(dt_ms)
                        opt_t = float(ev_opt_arr[t_idx].elapsed_time(ev_end_arr[t_idx]))
                        if n_micro == 1:
                            fwd_t = float(ev_fwd_arr[t_idx].elapsed_time(ev_bwd_arr[t_idx]))
                            bwd_t = float(ev_bwd_arr[t_idx].elapsed_time(ev_opt_arr[t_idx]))
                        else:
                            fwd_t = 0.0
                            bwd_t = float(ev_fwd_arr[t_idx].elapsed_time(ev_opt_arr[t_idx]))
                        fwd_ms_list.append(fwd_t)
                        bwd_ms_list.append(bwd_t)
                        opt_ms_list.append(opt_t)

                    if s % 10 == 0 and s < n_steps and world > 1:
                        dist.broadcast(flag, src=0)
                        _ = bool(flag.item())
            else:
                # Unsynchronized back-to-back ladder regime (`train_ot_ink.py` on `130M` / `300M` / `520M` / `1.2B`):
                # pre-allocated `CUDAEvent` boundaries preserve full cross-step `b0` AllGather & unpack overlap!
                if world > 1:
                    dist.barrier()
                torch.cuda.synchronize(device)
                for s in range(1, n_steps + 1):
                    if s == n_warmup + 1:
                        torch.cuda.reset_peak_memory_stats(device)
                        ev_step_marks[0].record()
                    t_idx = (s - n_warmup - 1) if (s > n_warmup) else -1
                    ids_bl, cats_bl = loader.next(device)
                    loss_s, _a_nll, _a_cnt = _run_step(
                        ids_bl, cats_bl, step_1idx=s, zero_lr=False, ev_idx=t_idx
                    )
                    if t_idx >= 0:
                        ev_step_marks[t_idx + 1].record()
                    loss_gpu[s - 1] = loss_s
                torch.cuda.synchronize(device)
                for t_idx in range(n_timed):
                    step_ms_list.append(float(ev_step_marks[t_idx].elapsed_time(ev_step_marks[t_idx + 1])))
                    opt_t = float(ev_opt_arr[t_idx].elapsed_time(ev_end_arr[t_idx]))
                    if n_micro == 1:
                        fwd_t = float(ev_fwd_arr[t_idx].elapsed_time(ev_bwd_arr[t_idx]))
                        bwd_t = float(ev_bwd_arr[t_idx].elapsed_time(ev_opt_arr[t_idx]))
                    else:
                        fwd_t = 0.0
                        bwd_t = float(ev_fwd_arr[t_idx].elapsed_time(ev_opt_arr[t_idx]))
                    fwd_ms_list.append(fwd_t)
                    bwd_ms_list.append(bwd_t)
                    opt_ms_list.append(opt_t)
        finally:
            loader.stop()

        res = summarize_timed_arrays(step_ms_list, fwd_ms_list, bwd_ms_list, opt_ms_list, loss_gpu, device, world)
        res["shape"] = shape_name
        res["arm"] = arm_name
        res["rs_overlap"] = bool(opt.use_rs_overlap)
        res["rs_bucket_balance"] = bool(opt.use_rs_bucket_balance)
        res["ag_overlap"] = bool(opt.use_ag_overlap)
        res["zero1_adam"] = bool(opt.zero1_adam is not None)
        res["dual_pg"] = bool(opt.use_dual_pg)
        res["w2_fused_scatter"] = bool(opt.use_w2_fused_scatter)
        res["num_buckets"] = int(opt._rs_mgr.num_buckets) if opt._rs_mgr is not None else 0
        res["layers_per_bucket"] = int(opt._rs_mgr.layers_per_bucket) if opt._rs_mgr is not None else 0
        res["rs_slab_gib"] = (
            round(float(opt._rs_mgr.total_slab_bytes) / float(2 ** 30), 4) if opt._rs_mgr is not None else 0.0
        )
        res["rs_slab_ratio"] = (
            round(float(opt._rs_mgr.total_slab_bytes) / float(max(1, opt._rs_mgr.stock_rs_bytes)), 4)
            if opt._rs_mgr is not None
            else 0.0
        )
    finally:
        opt.close()

    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, loss_gpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return res


def compare_pair(shape_name: str, base_res: dict, opt_res: dict, arm_label: str = "opt") -> dict:
    lg_b = base_res["loss_glob"]
    lg_o = opt_res["loss_glob"]
    lr0_b = base_res["loss_r0"]
    lr0_o = opt_res["loss_r0"]
    n = min(len(lg_b), len(lg_o))
    diffs_g = [abs(lg_o[i] - lg_b[i]) for i in range(n)]
    diffs_r0 = [abs(lr0_o[i] - lr0_b[i]) for i in range(n)]
    before_ms = base_res["median_ms"]
    after_ms = opt_res["median_ms"]
    saved_ms = round(before_ms - after_ms, 3)
    speedup = round(before_ms / max(1e-6, after_ms), 4)
    return {
        "shape": shape_name,
        "arm": arm_label,
        "steps_compared": n,
        "timed_steps": opt_res["n_timed"],
        "before_ms": before_ms,
        "after_ms": after_ms,
        "saved_ms": saved_ms,
        "speedup_x": speedup,
        "before_mean_ms": base_res["mean_ms"],
        "after_mean_ms": opt_res["mean_ms"],
        "before_r0_median_ms": base_res["r0_median_ms"],
        "after_r0_median_ms": opt_res["r0_median_ms"],
        "before_fwd_ce_ms": base_res["fwd_ce_median_ms"],
        "after_fwd_ce_ms": opt_res["fwd_ce_median_ms"],
        "before_bwd_ms": base_res["bwd_median_ms"],
        "after_bwd_ms": opt_res["bwd_median_ms"],
        "before_opt_ms": base_res["opt_median_ms"],
        "after_opt_ms": opt_res["opt_median_ms"],
        "before_mem_gb": base_res["peak_mem_gb"],
        "after_mem_gb": opt_res["peak_mem_gb"],
        "num_buckets": opt_res["num_buckets"],
        "layers_per_bucket": opt_res["layers_per_bucket"],
        "rs_slab_gib": opt_res["rs_slab_gib"],
        "rs_slab_ratio": opt_res["rs_slab_ratio"],
        "step1_loss_base": round(lg_b[0], 6),
        "step1_loss_opt": round(lg_o[0], 6),
        "step1_dloss": round(diffs_g[0], 8),
        "max_dloss": round(max(diffs_g), 6),
        "final_dloss": round(diffs_g[-1], 6),
        "step1_dloss_r0": round(diffs_r0[0], 8),
        "max_dloss_r0": round(max(diffs_r0), 6),
        "final_dloss_r0": round(diffs_r0[-1], 6),
    }


def run_pre_clock_suite(
    *,
    args,
    ctok: M.CopyTikTok,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    stream,
    device: torch.device,
    rank: int,
    world: int,
    train_mod,
) -> dict:
    suite_t0 = time.perf_counter()
    unit_res = run_nccl_fp32_unit_tests(device, rank, world)

    T = int(args.seq_len)
    part_a_reports: dict[str, dict] = {}
    part_abc_reports: dict[str, dict] = {}
    w2_abba_reports: dict[str, dict] = {}

    for name, L, D, I, H, KV, hd, B_s, mic_s, ckpt_s, n_warm, n_tot in LADDER_BENCH_SPECS:
        t_sh = time.perf_counter()
        prepare_shape_kernels(device, rank, world, name, D, KV, hd, N_micro=mic_s * T)
        base_r = run_shape_arm(
            shape_name=name, arm_name="base", layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
        )
        w1_r0 = run_shape_arm(
            shape_name=name, arm_name="part_abc_w1", layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
        )
        w2_r0 = run_shape_arm(
            shape_name=name, arm_name="part_abc", layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
            B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot,
            seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
            canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
        )
        if name in ("520m", "1.2b"):
            # Drift-cancelled ABBA (`w1_0 -> w2_0 -> w2_1 -> w1_1`) on `520m` & `1.2b`
            w2_r1 = run_shape_arm(
                shape_name=name, arm_name="part_abc", layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
                B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot,
                seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
                canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
            )
            w1_r1 = run_shape_arm(
                shape_name=name, arm_name="part_abc_w1", layers=L, hidden=D, inter=I, heads=H, kv_heads=KV, head_dim=hd,
                B=B_s, micro=mic_s, act_ckpt=ckpt_s, n_warmup=n_warm, n_steps=n_tot,
                seed=int(args.seed), lr_mult=float(args.lr_mult), T=T, ctok=ctok, phi_arr=phi_arr,
                canon_lut=canon_lut, stream=stream, device=device, rank=rank, world=world, train_mod=train_mod,
            )
            w1_med = round(0.5 * (w1_r0["median_ms"] + w1_r1["median_ms"]), 3)
            w2_med = round(0.5 * (w2_r0["median_ms"] + w2_r1["median_ms"]), 3)
            w1_opt = round(0.5 * (w1_r0["opt_median_ms"] + w1_r1["opt_median_ms"]), 3)
            w2_opt = round(0.5 * (w2_r0["opt_median_ms"] + w2_r1["opt_median_ms"]), 3)
            c_w1_rr = compare_pair(name, w1_r0, w1_r1, arm_label="w1_rerun")
            c_w2_rr = compare_pair(name, w2_r0, w2_r1, arm_label="w2_rerun")
            c_w2_vs_w1 = compare_pair(name, w1_r0, w2_r0, arm_label="w2_vs_w1")
            abba_rec = {
                "shape": name,
                "w1_ms_pair": [w1_r0["median_ms"], w1_r1["median_ms"]],
                "w2_ms_pair": [w2_r0["median_ms"], w2_r1["median_ms"]],
                "w1_abba_ms": w1_med,
                "w2_abba_ms": w2_med,
                "saved_step_ms": round(w1_med - w2_med, 3),
                "speedup_vs_w1_x": round(w1_med / max(1e-6, w2_med), 4),
                "w1_opt_abba_ms": w1_opt,
                "w2_opt_abba_ms": w2_opt,
                "saved_opt_ms": round(w1_opt - w2_opt, 3),
                "w1_rerun_max_dloss": c_w1_rr["max_dloss"],
                "w2_rerun_max_dloss": c_w2_rr["max_dloss"],
                "w2_vs_w1_step1_dloss": c_w2_vs_w1["step1_dloss"],
                "w2_vs_w1_max_dloss": c_w2_vs_w1["max_dloss"],
            }
            w2_abba_reports[name] = abba_rec
            emit_a9(f"w2_vs_w1_abba_{name}", abba_rec, rank=rank)

        comp_w1 = compare_pair(name, base_r, w1_r0, arm_label="part_abc_w1")
        comp_abc = compare_pair(name, base_r, w2_r0, arm_label="part_abc")
        comp_abc["part_a_ms"] = w1_r0["median_ms"]
        comp_abc["saved_vs_part_a_ms"] = round(w1_r0["median_ms"] - w2_r0["median_ms"], 3)
        comp_abc["speedup_vs_part_a_x"] = round(w1_r0["median_ms"] / max(1e-6, w2_r0["median_ms"]), 4)
        comp_abc["w1_opt_ms"] = w1_r0["opt_median_ms"]
        comp_abc["w2_opt_ms"] = w2_r0["opt_median_ms"]
        comp_abc["saved_opt_vs_w1_ms"] = round(w1_r0["opt_median_ms"] - w2_r0["opt_median_ms"], 3)
        wall_sh = round(time.perf_counter() - t_sh, 2)
        comp_w1["wall_s"] = wall_sh
        comp_abc["wall_s"] = wall_sh
        part_a_reports[name] = comp_w1
        part_abc_reports[name] = comp_abc
        emit_a9(f"part_abc_w1_{name}", comp_w1, rank=rank)
        emit_a9(f"part_abc_{name}", comp_abc, rank=rank)

    # Prepare `130m` compiled kernels once so all three 200-step `130m` arms (`base` pre-clock, `part_abc_w1` pre-clock,
    # and `part_abc` Wave-2 clocked main run) execute with identical compiled Inductor & `_GL_STATE` binaries.
    prepare_shape_kernels(
        device, rank, world, "130m", int(args.hidden), int(args.kv_heads), int(args.head_dim), N_micro=int(args.micro) * T
    )
    base_130m = run_shape_arm(
        shape_name="130m",
        arm_name="base",
        layers=int(args.layers),
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        B=int(args.batch),
        micro=int(args.micro),
        act_ckpt=int(args.act_ckpt),
        n_warmup=20,
        n_steps=200,
        seed=int(args.seed),
        lr_mult=float(args.lr_mult),
        T=T,
        ctok=ctok,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        stream=stream,
        device=device,
        rank=rank,
        world=world,
        train_mod=train_mod,
        sync_each_step=True,
    )
    part_a_130m = run_shape_arm(
        shape_name="130m",
        arm_name="part_abc_w1",
        layers=int(args.layers),
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        B=int(args.batch),
        micro=int(args.micro),
        act_ckpt=int(args.act_ckpt),
        n_warmup=20,
        n_steps=200,
        seed=int(args.seed),
        lr_mult=float(args.lr_mult),
        T=T,
        ctok=ctok,
        phi_arr=phi_arr,
        canon_lut=canon_lut,
        stream=stream,
        device=device,
        rank=rank,
        world=world,
        train_mod=train_mod,
        sync_each_step=True,
    )
    comp_a_130m = compare_pair("130m", base_130m, part_a_130m, arm_label="part_abc_w1")
    part_a_reports["130m"] = comp_a_130m
    emit_a9("part_abc_w1_130m", comp_a_130m, rank=rank)

    return {
        "unit_nccl_fp32": unit_res,
        "part_a_pairs": part_a_reports,
        "part_abc_pairs": part_abc_reports,
        "w2_abba_pairs": w2_abba_reports,
        "base_130m": base_130m,
        "part_a_130m": part_a_130m,
        "pre_clock_wall_s": round(time.perf_counter() - suite_t0, 2),
    }
