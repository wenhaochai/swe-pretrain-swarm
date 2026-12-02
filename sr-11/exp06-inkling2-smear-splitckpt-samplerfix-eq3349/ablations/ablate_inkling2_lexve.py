"""Parallel 16-Worker (8 Arms x 2 Seeds) Repo-Disjoint `/data/train` Ablation on Faithful Looped `Inkling 2 Mini` (`0` `/data/dev` access).

Faithfully executes `sr-69/exp05@e8e07e48` (`auto/293` Inkling 2 Mini: 12 physical layers -> 24 visits =
3 prelude + 3x6 looped core with MessageGate & message_attn_res_all + 3 coda, 5:1 SWA:Full, RelLag bias,
<eos>-isolated static/dynamic sconv, BlockAttnRes, QK/Rel L2 clip, attention sinks, softcap SwiGLU) and tests
strictly isolated factors across 2 seeds (`1337`, `2027`) in parallel across 64 CPU cores:

  - A0_inkling2_ctrl:        Faithful `sr-69/exp05` Inkling 2 Mini baseline
  - A1_oproj0125:            A0 + `0.125x` `o_proj` sublayer init (`auto/294` test under BlockAttnRes)
  - A2_phys_lexve4:          A0 + 4 Physical-Block Post-VNorm Gated Lexical VE tables (shared across loop passes)
  - A3_pass_lexve5:          A0 + 5 Pass-Untied Post-VNorm Gated Lexical VE tables (Prelude / Pass1 / Pass2 / Pass3 / Coda)
  - A4_pass_lexve5_smear:    A3 + `<eos>`-isolated Entry Bigram `SmearGate` after `embed_norm`
  - A5_pass_lexve5_smear_dv: A4 + Head-Wise Gated Diagonal Self-Value Bypass (`DiagSelfV`) before `o_gate_proj`
  - A6_pass_lexve5_roweq:    A3 + Row-Equalized `lm_head` `RowEq-AdamH(4.5)` (vs Global-Frobenius `AdamH`)
  - A7_pass_lexve5_sm_roweq: A4 + Row-Equalized `lm_head` `RowEq-AdamH(4.5)`

Also evaluates late EDM2 Sphere-PowerEMA (`gamma=16.0`) on every arm and seed.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import collections
import concurrent.futures as cf
import importlib.util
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

sys.path.insert(0, "/workspace")
import ablate_holo_inkling as A

_spec = importlib.util.spec_from_file_location("sr69_model", "/tmp/sr69_exp05_model.py")
M69 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M69)

POLAR_COEFS = [
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
]
_INV_SQRT5 = 5.0 ** -0.5


@torch.no_grad()
def polar_express_5(G: torch.Tensor) -> torch.Tensor:
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFS:
        S = X @ X.T
        B = b * S + c * (S @ S)
        X = a * X + B @ X
    return X.T if transposed else X


@torch.no_grad()
def sphere_step(w: torch.Tensor, u: torch.Tensor, lr: float) -> torch.Tensor:
    wf = w.float()
    uf = u.float()
    r = wf.norm().clamp(min=1e-12)
    un = uf.norm().clamp(min=1e-12)
    step = wf - lr * (r / un) * uf
    return (step * (r / step.norm().clamp(min=1e-12))).to(w.dtype)


def build_batch_meta_fp32(ids_2d: torch.Tensor, eos_id: int, window: int, rel_ext: int, n_floor: float, alpha: float):
    B, T = ids_2d.shape
    N = B * T
    cu, _ = M69.doc_boundaries(ids_2d, eos_id=eos_id)
    doc_start, doc_end, log_scale, same1, same2, same3 = M69.build_doc_meta(cu, N, n_floor, alpha)

    row_base = (torch.arange(B, dtype=torch.int32) * T)[:, None]
    ds_bt = doc_start.view(B, T) - row_base
    idx_t = torch.arange(T, dtype=torch.int32)
    dist = idx_t[:, None] - idx_t[None, :]
    gather_idx = dist.clamp(0, rel_ext - 1)
    out_of_rel = (dist < 0) | (dist >= rel_ext)

    full_invalid = (dist[None, :, :] < 0) | (idx_t[None, None, :] < ds_bt[:, :, None])
    slide_invalid = full_invalid | (dist[None, :, :] >= window)
    return (
        B, T, log_scale, same1.float(), same2.float(), same3.float(),
        gather_idx, out_of_rel, slide_invalid, full_invalid, cu,
    )


def inkling_attn_batched_fp32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states: torch.Tensor, rel_proj_w: torch.Tensor,
    sinks: torch.Tensor, B: int, T: int, is_sliding: bool,
    gather_idx: torch.Tensor, out_of_rel: torch.Tensor, slide_invalid: torch.Tensor, full_invalid: torch.Tensor,
) -> torch.Tensor:
    _, H, hd = q.shape
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5

    qb = q.view(B, T, H, hd).permute(0, 2, 1, 3)
    kb = k.repeat_interleave(rep, dim=1).view(B, T, H, hd).permute(0, 2, 3, 1)
    vb = v.repeat_interleave(rep, dim=1).view(B, T, H, hd).permute(0, 2, 1, 3)

    scores = torch.matmul(qb, kb) * scale
    rel_logits = F.linear(rel_states, rel_proj_w).view(B, T, H, -1).permute(0, 2, 1, 3)
    g_idx = gather_idx.view(1, 1, T, T).expand(B, H, T, T)
    pos_bias = rel_logits.gather(-1, g_idx).masked_fill(out_of_rel.view(1, 1, T, T), 0.0)
    scores = scores + pos_bias

    inv = slide_invalid if is_sliding else full_invalid
    scores = scores.masked_fill(inv.unsqueeze(1), float("-inf"))
    s_col = sinks.view(B, T, H).permute(0, 2, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, vb)
    return out.permute(0, 2, 1, 3).reshape(B * T, H, hd)


def static_sconv_fp32(x: torch.Tensor, w: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
    w0, w1, w2, w3 = w[0, 0], w[1, 0], w[2, 0], w[3, 0]
    acc = (w3 + 1.0) * x
    if x.shape[0] > 1:
        acc = acc + w2 * F.pad(x[:-1] * s1, (0, 0, 1, 0))
    if x.shape[0] > 2:
        acc = acc + w1 * F.pad(x[:-2] * s2, (0, 0, 2, 0))
    if x.shape[0] > 3:
        acc = acc + w0 * F.pad(x[:-3] * s3, (0, 0, 3, 0))
    return acc * _INV_SQRT5


def dynamic_sconv_fp32(
    x: torch.Tensor, h_in: torch.Tensor, w_static: torch.Tensor, w_proj: torch.Tensor,
    s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor, kv: int,
) -> torch.Tensor:
    N, C = x.shape
    hd = C // kv
    dyn = F.linear(h_in, w_proj).view(N, kv, 4)
    ws = w_static[:, 0, :].view(4, kv, hd)
    xv = x.view(N, kv, hd)
    acc = (ws[3] + dyn[:, :, 3:4] + 1.0) * xv
    if N > 1:
        acc = acc + (ws[2] + dyn[:, :, 2:3]) * F.pad(xv[:-1] * s1[:, :, None], (0, 0, 0, 0, 1, 0))
    if N > 2:
        acc = acc + (ws[1] + dyn[:, :, 1:2]) * F.pad(xv[:-2] * s2[:, :, None], (0, 0, 0, 0, 2, 0))
    if N > 3:
        acc = acc + (ws[0] + dyn[:, :, 0:1]) * F.pad(xv[:-3] * s3[:, :, None], (0, 0, 0, 0, 3, 0))
    return (acc * (1.0 / 3.0)).reshape(N, C)


class Inkling2FastCPUAblation(nn.Module):
    def __init__(
        self, cfg: dict, oproj_scale: float = 1.0, ve_mode: str = "none",
        use_smear: bool = False, use_diag_v: bool = False,
    ):
        super().__init__()
        self.core = M69.Inkling2Mini(cfg)
        self.oproj_scale = float(oproj_scale)
        self.ve_mode = str(ve_mode)
        self.use_smear = bool(use_smear)
        self.use_diag_v = bool(use_diag_v)

        c = self.core.c
        D, H, KV, hd, V = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
        L = c["layers"]
        loop_s, loop_e, n_passes = c["loop_start"], c["loop_end"], c["loop_num_passes"]
        n_visits = loop_s + n_passes * (loop_e - loop_s) + (L - loop_e)

        bsz_ar = c["n_layers_per_attn_res_block"]
        if self.ve_mode == "phys4":
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(L // bsz_ar)])
            self.ve_gates = nn.ParameterList([nn.Parameter(torch.zeros(KV, D)) for _ in range(L)])
        elif self.ve_mode == "pass5":
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(2 + n_passes)])
            self.ve_gates = nn.ParameterList([nn.Parameter(torch.zeros(KV, D)) for _ in range(n_visits)])
        else:
            self.ve_embeds = nn.ModuleList()
            self.ve_gates = nn.ParameterList()

        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(1, D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        if self.use_diag_v:
            self.diag_v_gates = nn.Parameter(torch.full((n_visits, H), -4.0))

    @torch.no_grad()
    def init_weights(self, seed: int):
        self.core.init_weights(seed)
        if abs(self.oproj_scale - 1.0) > 1e-6:
            for blk in self.core.layers:
                blk.o_proj.weight.mul_(self.oproj_scale)
        if len(self.ve_embeds) > 0:
            g = torch.Generator(device="cpu").manual_seed(seed + 777)
            for emb in self.ve_embeds:
                nn.init.trunc_normal_(emb.weight, 0.0, 0.01, -0.03, 0.03, generator=g)
            for gp in self.ve_gates:
                gp.zero_()
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        if self.use_diag_v:
            self.diag_v_gates.fill_(-4.0)

    @staticmethod
    def _msg_gate_fp32(mg_mod, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        nh = F.rms_norm(h, (h.shape[-1],), eps=mg_mod.eps)
        nm = F.rms_norm(m, (m.shape[-1],), eps=mg_mod.eps)
        D = h.shape[-1]
        wd = mg_mod.down_proj.weight
        g = F.linear(nh, wd[:, :D]) + F.linear(nm, wd[:, D:])
        fg = torch.tanh(F.linear(g, mg_mod.forget_gate_proj.weight))
        mg = torch.tanh(F.linear(g, mg_mod.message_gate_proj.weight))
        return (1.0 - fg) * h + mg * m

    def _visit_block(
        self, blk, hidden_states: torch.Tensor, normed_blocks: list, messages, bmeta,
        ve_tok: torch.Tensor | None, ve_gate_w: torch.Tensor | None, diag_v_logit: torch.Tensor | None,
    ):
        B, T, log_scale, s1, s2, s3, gather_idx, out_of_rel, slide_inv, full_inv, _ = bmeta
        N = B * T
        block_residual = hidden_states
        eps = blk.eps

        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M69._block_attn_res_impl(
                normed_blocks, hidden_states, blk.attn_res_query, eps
            )
            if messages is None:
                q_in = k_in = v_in = M69.rms_norm_f32(h_in, blk.input_layernorm, eps)
            else:
                qm, km, vm, _ = messages
                q_in = M69.rms_norm_f32(self._msg_gate_fp32(blk.q_msg_gate, h_in, qm), blk.input_layernorm, eps)
                k_in = M69.rms_norm_f32(self._msg_gate_fp32(blk.k_msg_gate, h_in, km), blk.input_layernorm, eps)
                v_in = M69.rms_norm_f32(self._msg_gate_fp32(blk.v_msg_gate, h_in, vm), blk.input_layernorm, eps)

            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M69.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
            k_conv = static_sconv_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
            k = M69.l2_clip(k_conv, blk.qk_clip)
            v_conv = static_sconv_fp32(F.linear(v_in, blk.v_proj.weight), blk.v_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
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
                qh = self._msg_gate_fp32(blk.q_msg_gate, qh, qm)
                kh = self._msg_gate_fp32(blk.k_msg_gate, kh, km)
                vh = self._msg_gate_fp32(blk.v_msg_gate, vh, vm)
            q_in = M69.rms_norm_f32(qh, blk.q_input_layernorm, eps)
            k_in = M69.rms_norm_f32(kh, blk.k_input_layernorm, eps)
            v_in = M69.rms_norm_f32(vh, blk.v_input_layernorm, eps)

            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M69.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip) * ls
            k_conv = dynamic_sconv_fp32(
                F.linear(k_in, blk.k_proj.weight), k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, s1, s2, s3, blk.KV
            ).view(N, blk.KV, blk.hd)
            k = M69.l2_clip(k_conv, blk.qk_clip)
            v_conv = dynamic_sconv_fp32(
                F.linear(v_in, blk.v_proj.weight), v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, s1, s2, s3, blk.KV
            ).view(N, blk.KV, blk.hd)
            v = M69.unweighted_rms_norm_f32(v_conv, eps)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M69.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip) * ls

        if ve_tok is not None and ve_gate_w is not None:
            g_ve = 2.0 * torch.sigmoid(F.linear(v_in, ve_gate_w)).unsqueeze(-1)
            v = v + g_ve * ve_tok

        attn_out = inkling_attn_batched_fp32(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            B, T, blk.is_sliding, gather_idx, out_of_rel, slide_inv, full_inv,
        )

        if diag_v_logit is not None:
            v_rep = v.repeat_interleave(blk.H // blk.KV, dim=1)
            beta = torch.sigmoid(diag_v_logit).view(1, blk.H, 1)
            attn_out = attn_out + beta * v_rep

        gate = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        a_f32 = static_sconv_fp32(F.linear(attn_out.reshape(N, -1) * gate, blk.o_proj.weight), blk.post_attn_sconv, s1, s2, s3)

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
            m_in = self._msg_gate_fp32(blk.mlp_msg_gate, m_in, messages[3])
        h_mlp = M69.rms_norm_f32(m_in, blk.post_attention_layernorm, eps)
        gate_m = F.linear(h_mlp, blk.gate_proj.weight)
        up_m = F.linear(h_mlp, blk.up_proj.weight)
        act = M69.softcap(gate_m, blk.gate_cap) * torch.sigmoid(gate_m) * M69.softcap(up_m, blk.up_cap)
        m_f32 = static_sconv_fp32(F.linear(act, blk.down_proj.weight), blk.post_mlp_sconv, s1, s2, s3)
        return residual + m_f32, normed_br

    def forward(self, ids_2d: torch.Tensor, eos_id: int) -> torch.Tensor:
        B, T = ids_2d.shape
        c = self.core.c
        eps = c["eps"]
        KV, hd, D = c["kv_heads"], c["head_dim"], c["hidden"]
        bmeta = build_batch_meta_fp32(
            ids_2d, eos_id, c["sliding_window_size"], c["rel_extent"],
            c["log_scaling_n_floor"], c["log_scaling_alpha"],
        )
        s1 = bmeta[3]
        ids = ids_2d.reshape(-1)
        N = B * T

        x_emb = self.core.embed(ids)
        hidden_states = M69.rms_norm_f32(x_emb, self.core.embed_norm, eps)
        if self.use_smear and N > 1:
            g_sm = 0.20 * torch.sigmoid(F.linear(hidden_states, self.smear_proj) + self.smear_bias)
            prev = F.pad(hidden_states[:-1] * s1, (0, 0, 1, 0))
            hidden_states = (1.0 - g_sm) * hidden_states + g_sm * prev

        ve_bank_toks = [emb(ids).view(N, KV, hd) for emb in self.ve_embeds]
        normed_blocks: list = []
        loop_s, loop_e, n_passes = c["loop_start"], c["loop_end"], c["loop_num_passes"]
        visit_idx = 0

        bsz_ar = c["n_layers_per_attn_res_block"]
        for li, blk in enumerate(self.core.layers[:loop_s]):
            ve_t = ve_g = None
            if li > 0 and self.ve_mode == "phys4":
                ve_t, ve_g = ve_bank_toks[li // bsz_ar], self.ve_gates[li]
            elif li > 0 and self.ve_mode == "pass5":
                ve_t, ve_g = ve_bank_toks[0], self.ve_gates[visit_idx]
            dv = self.diag_v_gates[visit_idx] if self.use_diag_v else None
            hidden_states, nbr = self._visit_block(blk, hidden_states, normed_blocks, None, bmeta, ve_t, ve_g, dv)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for off, blk in enumerate(self.core.layers[loop_s:loop_e]):
            li = loop_s + off
            ve_t = ve_g = None
            if self.ve_mode == "phys4":
                ve_t, ve_g = ve_bank_toks[li // bsz_ar], self.ve_gates[li]
            elif self.ve_mode == "pass5":
                ve_t, ve_g = ve_bank_toks[1], self.ve_gates[visit_idx]
            dv = self.diag_v_gates[visit_idx] if self.use_diag_v else None
            hidden_states, nbr = self._visit_block(blk, hidden_states, normed_blocks, None, bmeta, ve_t, ve_g, dv)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            p_norm = M69.unweighted_rms_norm_f32(prev_hidden, eps)
            states = [*prev_blocks, p_norm]
            L_loop, Q_num, _ = self.core.message_queries.shape
            qf = self.core.message_queries.reshape(L_loop * Q_num, D) * (D ** -0.5)
            scores = torch.stack([F.linear(s, qf) for s in states], dim=-1)
            probs = F.softmax(scores, dim=-1)
            out_m = probs[:, :, 0:1] * states[0].unsqueeze(1)
            for k_i in range(1, len(states)):
                out_m = out_m + probs[:, :, k_i:k_i + 1] * states[k_i].unsqueeze(1)
            all_msgs = out_m.permute(1, 0, 2).reshape(L_loop, Q_num, N, D)

            for off, blk in enumerate(self.core.layers[loop_s:loop_e]):
                li = loop_s + off
                msgs_i = all_msgs[off].unbind(0)
                ve_t = ve_g = None
                if self.ve_mode == "phys4":
                    ve_t, ve_g = ve_bank_toks[li // bsz_ar], self.ve_gates[li]
                elif self.ve_mode == "pass5":
                    ve_t, ve_g = ve_bank_toks[1 + p_idx], self.ve_gates[visit_idx]
                dv = self.diag_v_gates[visit_idx] if self.use_diag_v else None
                hidden_states, nbr = self._visit_block(blk, hidden_states, normed_blocks, msgs_i, bmeta, ve_t, ve_g, dv)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                visit_idx += 1

        for off, blk in enumerate(self.core.layers[loop_e:]):
            li = loop_e + off
            ve_t = ve_g = None
            if self.ve_mode == "phys4":
                ve_t, ve_g = ve_bank_toks[li // bsz_ar], self.ve_gates[li]
            elif self.ve_mode == "pass5":
                ve_t, ve_g = ve_bank_toks[-1], self.ve_gates[visit_idx]
            dv = self.diag_v_gates[visit_idx] if self.use_diag_v else None
            hidden_states, nbr = self._visit_block(blk, hidden_states, normed_blocks, None, bmeta, ve_t, ve_g, dv)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        final_h = M69._block_attn_res_impl(normed_blocks, hidden_states, self.core.final_input_query, eps)
        h_out = M69.rms_norm_f32(final_h, self.core.norm, eps)
        return F.linear(h_out, self.core.lm_head.weight).view(B, T, -1)


def run_worker(job):
    torch.set_num_threads(1)
    name, arm_kw, base_cfg, seed, cache_path, steps, batch_size = job
    d = torch.load(cache_path, weights_only=False)
    T_seq = int(base_cfg["seq_len"])
    tr_x_raw, tr_y_raw, tr_m_raw, tr_b_raw = d["tr_data"]
    va_x_raw, va_y_raw, va_m_raw, va_b_raw = d["va_data"]
    tr_data = (tr_x_raw[:, :T_seq].contiguous(), tr_y_raw[:, :T_seq].contiguous(), tr_m_raw[:, :T_seq].contiguous(), tr_b_raw[:, :T_seq].contiguous())
    va_data = (va_x_raw[:, :T_seq].contiguous(), va_y_raw[:, :T_seq].contiguous(), va_m_raw[:, :T_seq].contiguous(), va_b_raw[:, :T_seq].contiguous())
    eos_id = d["eos_id"]

    row_eq_alpha = float(arm_kw.pop("row_eq_alpha", 0.0))
    torch.manual_seed(seed)
    model = Inkling2FastCPUAblation(base_cfg, **arm_kw)
    model.init_weights(seed)

    muon_params = [p for blk in model.core.layers for _, p in blk.named_parameters() if p.ndim == 2]
    muon_ids = {id(p) for p in muon_params}
    head_p = model.core.lm_head.weight
    h_row_r0 = float(head_p.detach().float().norm(dim=1).mean().item())
    adam_params = [p for p in model.parameters() if id(p) not in muon_ids and id(p) != id(head_p)]

    total_p = sum(p.numel() for p in model.parameters())
    ve_p = sum(p.numel() for p in model.ve_embeds.parameters())
    trunk_non_emb = total_p - model.core.embed.weight.numel() - head_p.numel() - ve_p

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
            if row_eq_alpha > 0.0:
                wf = head_p.float()
                r_row = wf.norm(dim=1, keepdim=True).clamp(min=1e-8)
                u_h.add_(wf * (row_eq_alpha * (1.0 - h_row_r0 / r_row)))
            head_p.copy_(sphere_step(head_p, u_h, lr_m))

            warm_m = min(1.0, step / 25.0)
            mom = (0.85 + 0.10 * warm_m) - 0.09 * cd
            for p, m_buf, v2_buf in zip(muon_params, muon_moms, muon_v2):
                if p.grad is None:
                    continue
                gf = p.grad.float()
                m_buf.lerp_(gf, 1.0 - mom)
                g_in = gf.lerp(m_buf, mom)
                o = polar_express_5(g_in)
                red_dim = -1 if p.shape[0] >= p.shape[1] else -2
                v_mean = o.square().mean(dim=red_dim, keepdim=True)
                v2_buf.lerp_(v_mean, 1.0 - 0.95)
                bc2 = 1.0 - (0.95 ** step)
                step_scale = (v2_buf / bc2).clamp_min(1e-20).rsqrt()
                u_m = o * step_scale
                aspect = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.copy_(sphere_step(p, u_m, lr_m * aspect))

            if step == late_start:
                pema_sd = {k_sd: v_sd.detach().float().clone() for k_sd, v_sd in model.state_dict().items()}
            elif step > late_start and pema_sd is not None:
                k_late = float(step - late_start + 1)
                beta_ema = (1.0 - 1.0 / max(2.0, k_late)) ** (gamma + 1.0)
                for k_sd, v_sd in model.state_dict().items():
                    pema_sd[k_sd].mul_(beta_ema).add_(v_sd.detach().float(), alpha=1.0 - beta_ema)

    dt = time.perf_counter() - t0
    raw_bpb, raw_nll = A.eval_unseen_agentic_bpb(model, va_data, eos_id)

    raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sphere_names = {
        f"core.layers.{li}.{pn}"
        for li, blk in enumerate(model.core.layers)
        for pn, p in blk.named_parameters()
        if p.ndim == 2
    }
    sphere_names.add("core.lm_head.weight")
    with torch.no_grad():
        sph_sd = {}
        for k_sd, v_ema in pema_sd.items():
            if k_sd in sphere_names:
                r_ref = raw_sd[k_sd].float().norm().clamp(min=1e-12)
                r_ema = v_ema.norm().clamp(min=1e-12)
                sph_sd[k_sd] = (v_ema * (r_ref / r_ema)).to(raw_sd[k_sd].dtype)
            else:
                sph_sd[k_sd] = v_ema.to(raw_sd[k_sd].dtype)
        model.load_state_dict(sph_sd, strict=True)
    pema_bpb, pema_nll = A.eval_unseen_agentic_bpb(model, va_data, eos_id)
    model.load_state_dict(raw_sd, strict=True)

    msg = (
        f"  [seed={seed}] {name:<26s} | trunk={trunk_non_emb/1e6:.3f}M (+ve={ve_p/1e6:.3f}M) "
        f"| raw_bpb={raw_bpb:.5f} | sph_pema16={pema_bpb:.5f} ({pema_bpb - raw_bpb:+.5f}) "
        f"| all_nll={raw_nll:.4f} | {dt:.1f}s"
    )
    print(msg, flush=True)
    return name, seed, {
        "trunk_m": trunk_non_emb / 1e6,
        "ve_m": ve_p / 1e6,
        "raw_bpb": raw_bpb,
        "pema_bpb": pema_bpb,
        "raw_nll": raw_nll,
        "pema_nll": pema_nll,
        "sec": dt,
    }


def main():
    cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    assert os.path.isfile(cache_path), f"Missing {cache_path}"
    d = torch.load(cache_path, weights_only=False)
    V, eos_id = d["V"], d["eos_id"]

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

    arm_specs = [
        ("A0_inkling2_ctrl",         dict(oproj_scale=1.0,   ve_mode="none",  use_smear=False, use_diag_v=False, row_eq_alpha=0.0)),
        ("A1_oproj0125",             dict(oproj_scale=0.125, ve_mode="none",  use_smear=False, use_diag_v=False, row_eq_alpha=0.0)),
        ("A2_phys_lexve4",           dict(oproj_scale=1.0,   ve_mode="phys4", use_smear=False, use_diag_v=False, row_eq_alpha=0.0)),
        ("A3_pass_lexve5",           dict(oproj_scale=1.0,   ve_mode="pass5", use_smear=False, use_diag_v=False, row_eq_alpha=0.0)),
        ("A4_pass_lexve5_smear",     dict(oproj_scale=1.0,   ve_mode="pass5", use_smear=True,  use_diag_v=False, row_eq_alpha=0.0)),
        ("A5_pass_lexve5_smear_dv",  dict(oproj_scale=1.0,   ve_mode="pass5", use_smear=True,  use_diag_v=True,  row_eq_alpha=0.0)),
        ("A6_pass_lexve5_roweq",     dict(oproj_scale=1.0,   ve_mode="pass5", use_smear=False, use_diag_v=False, row_eq_alpha=4.5)),
        ("A7_pass_lexve5_sm_roweq",  dict(oproj_scale=1.0,   ve_mode="pass5", use_smear=True,  use_diag_v=False, row_eq_alpha=4.5)),
    ]

    jobs = []
    for seed in (1337, 2027):
        for name, kw in arm_specs:
            jobs.append((name, dict(kw), dict(base_cfg), seed, cache_path, 96, 4))

    print(f"[ablate] launching {len(jobs)} jobs via 2-worker pool (8 arms x 2 seeds, OMP=1)...", flush=True)
    t0 = time.perf_counter()
    results = collections.defaultdict(dict)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(run_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            name, seed, res = fut.result()
            results[name][seed] = res

    print(f"\n=== FINAL 2-SEED SUMMARY ON FAITHFUL LOOPED INKLING 2 MINI ({time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    ctrl_raw = float(np.mean([results["A0_inkling2_ctrl"][s]["raw_bpb"] for s in (1337, 2027)]))
    summary = {}
    for name, _ in arm_specs:
        raws = [results[name][s]["raw_bpb"] for s in (1337, 2027)]
        pemas = [results[name][s]["pema_bpb"] for s in (1337, 2027)]
        m_raw = float(np.mean(raws))
        m_pema = float(np.mean(pemas))
        summary[name] = {
            "raw_seeds": raws,
            "pema_seeds": pemas,
            "mean_raw_bpb": m_raw,
            "delta_raw_vs_ctrl": m_raw - ctrl_raw,
            "mean_pema_bpb": m_pema,
            "delta_pema_vs_ctrl_raw": m_pema - ctrl_raw,
            "details": results[name],
        }
        print(
            f"  {name:<26s} | raw: s1={raws[0]:.5f} s2={raws[1]:.5f} mean={m_raw:.5f} ({m_raw - ctrl_raw:+.5f}) "
            f"| sph_pema16: s1={pemas[0]:.5f} s2={pemas[1]:.5f} mean={m_pema:.5f} ({m_pema - ctrl_raw:+.5f})",
            flush=True,
        )

    out_path = "/workspace/scripts/ablate_inkling2_lexve_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved ablation results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
