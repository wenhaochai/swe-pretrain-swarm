"""Paired 2-seed repo-disjoint /data/train ablation on 12L->24v Inkling 2 Mini (0 /data/dev reads).

Tests zero-init, zero-[V,D], zero-GEMM architectural upgrades on cached /tmp/ve5_cache_t96.pt:
  - C0_ctrl:     Stock 12L->24v Inkling 2 Mini + ShardedInklingMuonH (exact match to A0_ctrl)
  - C1_canon_a:  <eos>-isolated 3-tap residual conv on pre-attn q_in (feeds Q, RelLag, sinks, o_gate)
  - C2_canon_d:  <eos>-isolated 3-tap residual conv on (gate, up) before Softcapped SwiGLU
  - C3_canon_ad: Canon-A + Canon-D (2x2 factorial completion of Allen-Zhu 2025 arXiv:2512.17351)
  - C4_v0_skip:  ResFormer (Zhou et al. 2024 arXiv:2410.17897) pass-untied Visit-0 convolved value residual
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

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

RECIPE_DIR = "/workspace/forum/sr-52/inkling2-d3kernels-ve5-eq3349/recipe"
sys.path.insert(0, RECIPE_DIR)

import model as M
import optim_zero1 as OZ
import train as TR

ArmCfg = collections.namedtuple("ArmCfg", ["name", "canon_a", "canon_d", "v0_skip"])

ARMS = [
    ArmCfg("C0_ctrl",     False, False, False),
    ArmCfg("C1_canon_a",  True,  False, False),
    ArmCfg("C2_canon_d",  False, True,  False),
    ArmCfg("C3_canon_ad", True,  True,  False),
    ArmCfg("C4_v0_skip",  False, False, True),
]


def _resid_sconv3_fp32(x: torch.Tensor, w3: torch.Tensor, same1, same2, same3) -> torch.Tensor:
    """<eos>-isolated 3-tap causal horizontal residual: x[t] + sum_{k=1}^3 w[k-1] * same_k[t] * x[t-k]."""
    N = x.shape[0]
    w = w3.squeeze(1)  # [3, C]
    y = x
    if N > 1:
        y = y + F.pad(x[:-1] * same1, (0, 0, 1, 0)) * w[0]
    if N > 2:
        y = y + F.pad(x[:-2] * same2, (0, 0, 2, 0)) * w[1]
    if N > 3:
        y = y + F.pad(x[:-3] * same3, (0, 0, 3, 0)) * w[2]
    return y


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


class ScreenedInklingCanon(nn.Module):
    def __init__(self, cfg: dict, arm: ArmCfg):
        super().__init__()
        self.base = M.Inkling2Mini(cfg)
        self.arm = arm
        D, I, KV = cfg["hidden"], cfg["inter"], cfg["kv_heads"]
        n_visits = cfg["loop_start"] + cfg["loop_num_passes"] * (cfg["loop_end"] - cfg["loop_start"]) + (cfg["layers"] - cfg["loop_end"])
        for blk in self.base.layers:
            if arm.canon_a:
                blk.q_canon = nn.Parameter(torch.zeros(3, 1, D))
            else:
                blk.register_parameter("q_canon", None)
            if arm.canon_d:
                blk.gate_canon = nn.Parameter(torch.zeros(3, 1, I))
                blk.up_canon = nn.Parameter(torch.zeros(3, 1, I))
            else:
                blk.register_parameter("gate_canon", None)
                blk.register_parameter("up_canon", None)
        if arm.v0_skip:
            self.v0_alpha = nn.Parameter(torch.zeros(n_visits - 1, 1, KV))
        else:
            self.register_parameter("v0_alpha", None)

    @torch.no_grad()
    def init_weights(self, seed: int):
        self.base.init_weights(seed)
        for blk in self.base.layers:
            if blk.q_canon is not None:
                blk.q_canon.zero_()
            if blk.gate_canon is not None:
                blk.gate_canon.zero_()
                blk.up_canon.zero_()
        if self.v0_alpha is not None:
            self.v0_alpha.zero_()

    @staticmethod
    def _msg_gate_fp32(mg: M.MessageGate, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        nh = F.rms_norm(h, (h.shape[-1],), eps=mg.eps)
        nm = F.rms_norm(m, (m.shape[-1],), eps=mg.eps)
        g = F.linear(torch.cat([nh, nm], dim=-1), mg.down_proj.weight)
        fg = torch.tanh(F.linear(g, mg.forget_gate_proj.weight))
        mgt = torch.tanh(F.linear(g, mg.message_gate_proj.weight))
        return h * (1.0 - fg) + m * mgt

    def _run_block(self, visit_idx: int, blk: M.Block, hidden_states, normed_blocks, msgs,
                   B: int, T: int, log_scale, same1, same2, same3, v0_state):
        if msgs is None:
            qm = km = vm = mm = None
        else:
            qm, km, vm, mm = msgs
        N = hidden_states.shape[0]
        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else M._block_attn_res_impl(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if qm is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, blk.input_layernorm, blk.eps)
            else:
                q_in = M.rms_norm_f32(self._msg_gate_fp32(blk.q_msg_gate, h_in, qm), blk.input_layernorm, blk.eps)
                k_in = M.rms_norm_f32(self._msg_gate_fp32(blk.k_msg_gate, h_in, km), blk.input_layernorm, blk.eps)
                v_in = M.rms_norm_f32(self._msg_gate_fp32(blk.v_msg_gate, h_in, vm), blk.input_layernorm, blk.eps)
            if blk.q_canon is not None:
                q_in = _resid_sconv3_fp32(q_in, blk.q_canon, same1, same2, same3)
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float()
            k_conv = _sconv_static_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            k = M.l2_clip(k_conv, blk.qk_clip).float()
            v_conv = _sconv_static_fp32(F.linear(v_in, blk.v_proj.weight), blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float()
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if qm is not None:
                qh = self._msg_gate_fp32(blk.q_msg_gate, qh, qm)
                kh = self._msg_gate_fp32(blk.k_msg_gate, kh, km)
                vh = self._msg_gate_fp32(blk.v_msg_gate, vh, vm)
            q_in = M.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps)
            k_in = M.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps)
            v_in = M.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps)
            if blk.q_canon is not None:
                q_in = _resid_sconv3_fp32(q_in, blk.q_canon, same1, same2, same3)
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
            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, blk.H, blk.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls

        if self.v0_alpha is not None and visit_idx > 0:
            alpha = self.v0_alpha[visit_idx - 1].view(1, blk.KV, 1)
            v = M.unweighted_rms_norm_f32(v_conv + alpha * v0_state, blk.eps)
        else:
            v = M.unweighted_rms_norm_f32(v_conv, blk.eps)
            if visit_idx == 0:
                v0_state = v

        attn_out = _batched_rel_sink_attn_fp32(
            q, k, v, rel_states, blk.rel_proj.weight, sinks, B, T, blk.is_sliding, blk.window, blk.rel_ext
        )
        g_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        a_f32 = _sconv_static_fp32(
            F.linear(attn_out.reshape(N, -1) * g_o, blk.o_proj.weight), blk.post_attn_sconv, same1, same2, same3
        )
        if blk.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = hidden_states + a_f32

        m_in = M._block_attn_res_impl(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if mm is not None:
            m_in = self._msg_gate_fp32(blk.mlp_msg_gate, m_in, mm)
        m_norm = M.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps)
        g_lin = F.linear(m_norm, blk.gate_proj.weight)
        u_lin = F.linear(m_norm, blk.up_proj.weight)
        if blk.gate_canon is not None:
            g_lin = _resid_sconv3_fp32(g_lin, blk.gate_canon, same1, same2, same3)
            u_lin = _resid_sconv3_fp32(u_lin, blk.up_canon, same1, same2, same3)
        gp = blk.gate_cap * torch.tanh(g_lin / blk.gate_cap)
        up = blk.up_cap * torch.tanh(u_lin / blk.up_cap)
        m_f32 = _sconv_static_fp32(F.linear(F.silu(gp) * up, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3)
        return residual + m_f32, normed_br, v0_state

    def hidden(self, ids_2d: torch.Tensor):
        B, T = ids_2d.shape
        ids = ids_2d.reshape(-1)
        c = self.base.c
        eps = c["eps"]
        cu = torch.arange(0, (B + 1) * T, T, dtype=torch.int32)
        _, _, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu, B * T, c["log_scaling_n_floor"], c["log_scaling_alpha"]
        )
        s1f, s2f, s3f = same1.float(), same2.float(), same3.float()
        hidden_states = M.rms_norm_f32(self.base.embed(ids), self.base.embed_norm, eps)
        normed_blocks = []
        loop_s, loop_e, n_passes = c["loop_start"], c["loop_end"], c["loop_num_passes"]
        v0_state = None
        visit_idx = 0

        for l_idx in range(loop_s):
            hidden_states, nbr, v0_state = self._run_block(
                visit_idx, self.base.layers[l_idx], hidden_states, normed_blocks, None,
                B, T, log_scale, s1f, s2f, s3f, v0_state
            )
            visit_idx += 1
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre = len(pre_loop_blocks)

        for l_idx in range(loop_s, loop_e):
            hidden_states, nbr, v0_state = self._run_block(
                visit_idx, self.base.layers[l_idx], hidden_states, normed_blocks, None,
                B, T, log_scale, s1f, s2f, s3f, v0_state
            )
            visit_idx += 1
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = M.message_attn_res_all(prev_blocks, prev_hidden, self.base.message_queries, eps).float()
            for li, l_idx in enumerate(range(loop_s, loop_e)):
                msgs_i = all_msgs[li].unbind(0)
                hidden_states, nbr, v0_state = self._run_block(
                    visit_idx, self.base.layers[l_idx], hidden_states, normed_blocks, msgs_i,
                    B, T, log_scale, s1f, s2f, s3f, v0_state
                )
                visit_idx += 1
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]

        for l_idx in range(loop_e, c["layers"]):
            hidden_states, nbr, v0_state = self._run_block(
                visit_idx, self.base.layers[l_idx], hidden_states, normed_blocks, None,
                B, T, log_scale, s1f, s2f, s3f, v0_state
            )
            visit_idx += 1
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]

        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, self.base.final_input_query, eps)
        return M.rms_norm_f32(final_h, self.base.norm, eps)


def make_optimizer(wrapper: ScreenedInklingCanon):
    wrapper.layers = wrapper.base.layers
    wrapper.embed = wrapper.base.embed
    wrapper.lm_head = wrapper.base.lm_head
    return OZ.ShardedInklingMuonH(wrapper, rank=0, world=1, horizon_b2=True, mom_warm_steps=12, emb_wd=0.0)


@torch.no_grad()
def eval_tool_args_bpb(wrapper: ScreenedInklingCanon, wins, pb_lens: np.ndarray) -> float:
    wrapper.eval()
    tot_nll = 0.0
    tot_bytes = 0
    W = wrapper.base.lm_head.weight.float()
    for i in range(0, len(wins), 8):
        chunk = wins[i:i + 8]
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


def run_arm(arm: ArmCfg, seed: int, payload: dict, steps: int = 36):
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
        layers=12,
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
        loop_num_passes=3,
        loop_start=3,
        loop_end=9,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=4,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )
    torch.manual_seed(seed)
    wrapper = ScreenedInklingCanon(cfg, arm)
    wrapper.init_weights(seed)
    opt = make_optimizer(wrapper)

    rng = np.random.default_rng(seed + 900)
    B = 4
    w_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.00, 1.00, 0.36], dtype=np.float32)
    peak_lr = 0.024
    peak_alr = 0.0096
    step0_loss = None

    for step in range(1, steps + 1):
        idxs = rng.integers(0, len(train_wins), size=B)
        ids_2d = np.stack([train_wins[i][0] for i in idxs], axis=0)
        cats_2d = np.stack([train_wins[i][1] for i in idxs], axis=0)
        elig_2d = np.ones_like(cats_2d, dtype=bool)
        elig_2d[:, :16] = False
        tgt_flat, cat_tgt_flat, valid_flat = TR.build_dense_targets(ids_2d, cats_2d, elig_2d, payload["eos_id"])
        w_np = w_lut[cat_tgt_flat] * valid_flat.astype(np.float32)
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
        opt.step(lr, alr, W_act.grad, [], mom_cd_frac=mom_cd, batch_mult=1.0)

    opt.sync_fp32_to_model()
    seen_bpb = eval_tool_args_bpb(wrapper, train_wins[:32], pb_lens)
    unseen_bpb = eval_tool_args_bpb(wrapper, val_wins, pb_lens)
    return step0_loss, seen_bpb, unseen_bpb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/ve5_cache_t96.pt")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--arms", default="all")
    args = ap.parse_args()

    payload = torch.load(args.cache, weights_only=False)
    sel = ARMS if args.arms == "all" else [a for a in ARMS if a.name in args.arms.split(",")]
    ref_step0 = None
    for arm in sel:
        t0 = time.perf_counter()
        s0, seen, unseen = run_arm(arm, args.seed, payload, steps=args.steps)
        if ref_step0 is None:
            ref_step0 = s0
        diff = abs(s0 - ref_step0)
        print(
            f"seed={args.seed:3d} | {arm.name:15s} | step0_diff={diff:.2e} | "
            f"seen={seen:.5f} | unseen={unseen:.5f} | gap={unseen-seen:.5f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
