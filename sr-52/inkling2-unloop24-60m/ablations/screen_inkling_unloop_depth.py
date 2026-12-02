"""Paired 2-seed repo-disjoint /data/train depth & unlooping study on Inkling 2 Mini (0 /data/dev reads).

Compares looped 12L x 3-pass (24 visits) against unlooped (loop_num_passes=1, 0 MessageGate):
  - U0_12L_p3_b3_s36 : 12L x 3-pass (24 looped visits, block=3), 36 steps [exact match to A0_ctrl / C0_ctrl]
  - U1_12L_p1_b3_s36 : 12L x 1-pass (12 untied visits, block=3), 36 steps (equal steps)
  - U1_12L_p1_b3_s72 : 12L x 1-pass (12 untied visits, block=3), 72 steps (~equal visit-FLOPs, sr-69 #9e567d6)
  - U2_18L_p1_b3_s36 : 18L x 1-pass (18 untied visits, block=3), 36 steps (equal steps)
  - U2_18L_p1_b3_s48 : 18L x 1-pass (18 untied visits, block=3), 48 steps (~equal visit-FLOPs, sr-70 #ad324e5)
  - U3_24L_p1_b3_s36 : 24L x 1-pass (24 untied visits, block=3), 36 steps (equal visits & equal steps, sr-52 #91e7e9e)
  - U3_24L_p1_b3_s40 : 24L x 1-pass (24 untied visits, block=3), 40 steps (+11% steps from dropping 48 MessageGates)
  - U4_24L_p1_b6_s36 : 24L x 1-pass (24 untied visits, block=6), 36 steps (block=6 comparison)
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

ArmCfg = collections.namedtuple("ArmCfg", ["name", "layers", "passes", "loop_s", "loop_e", "block_sz", "steps"])

ARMS = [
    ArmCfg("U0_12L_p3_b3_s36", 12, 3, 3,  9, 3, 36),
    ArmCfg("U1_12L_p1_b3_s36", 12, 1, 3,  9, 3, 36),
    ArmCfg("U1_12L_p1_b3_s72", 12, 1, 3,  9, 3, 72),
    ArmCfg("U2_18L_p1_b3_s36", 18, 1, 3, 15, 3, 36),
    ArmCfg("U2_18L_p1_b3_s48", 18, 1, 3, 15, 3, 48),
    ArmCfg("U3_24L_p1_b3_s36", 24, 1, 3, 21, 3, 36),
    ArmCfg("U3_24L_p1_b3_s40", 24, 1, 3, 21, 3, 40),
    ArmCfg("U4_24L_p1_b6_s36", 24, 1, 6, 18, 6, 36),
]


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


class ScreenedInklingDepth(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.base = M.Inkling2Mini(cfg)
        if cfg["loop_num_passes"] == 1:
            # Prune dead MessageGates and message_queries when unlooped (exact match to production unlooped build)
            self.base.register_parameter("message_queries", None)
            for blk in self.base.layers:
                if getattr(blk, "is_loop_layer", False):
                    blk.is_loop_layer = False
                    for attr in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"):
                        if hasattr(blk, attr):
                            delattr(blk, attr)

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
        if self.base.message_queries is not None:
            self.base.message_queries.zero_()

        for blk in self.base.layers:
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

    @staticmethod
    def _msg_gate_fp32(mg: M.MessageGate, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        nh = F.rms_norm(h, (h.shape[-1],), eps=mg.eps)
        nm = F.rms_norm(m, (m.shape[-1],), eps=mg.eps)
        g = F.linear(torch.cat([nh, nm], dim=-1), mg.down_proj.weight)
        fg = torch.tanh(F.linear(g, mg.forget_gate_proj.weight))
        mgt = torch.tanh(F.linear(g, mg.message_gate_proj.weight))
        return h * (1.0 - fg) + m * mgt

    def _run_block(self, blk: M.Block, hidden_states, normed_blocks, msgs,
                   B: int, T: int, log_scale, same1, same2, same3):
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
        gp = blk.gate_cap * torch.tanh(F.linear(m_norm, blk.gate_proj.weight) / blk.gate_cap)
        up = blk.up_cap * torch.tanh(F.linear(m_norm, blk.up_proj.weight) / blk.up_cap)
        m_f32 = _sconv_static_fp32(F.linear(F.silu(gp) * up, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3)
        return residual + m_f32, normed_br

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

        if n_passes == 1:
            for l_idx in range(c["layers"]):
                hidden_states, nbr = self._run_block(
                    self.base.layers[l_idx], hidden_states, normed_blocks, None, B, T, log_scale, s1f, s2f, s3f
                )
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
        else:
            for l_idx in range(loop_s):
                hidden_states, nbr = self._run_block(
                    self.base.layers[l_idx], hidden_states, normed_blocks, None, B, T, log_scale, s1f, s2f, s3f
                )
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre = len(pre_loop_blocks)
            for l_idx in range(loop_s, loop_e):
                hidden_states, nbr = self._run_block(
                    self.base.layers[l_idx], hidden_states, normed_blocks, None, B, T, log_scale, s1f, s2f, s3f
                )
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
                    hidden_states, nbr = self._run_block(
                        self.base.layers[l_idx], hidden_states, normed_blocks, msgs_i, B, T, log_scale, s1f, s2f, s3f
                    )
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
            for l_idx in range(loop_e, c["layers"]):
                hidden_states, nbr = self._run_block(
                    self.base.layers[l_idx], hidden_states, normed_blocks, None, B, T, log_scale, s1f, s2f, s3f
                )
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]

        final_h = M._block_attn_res_impl(normed_blocks, hidden_states, self.base.final_input_query, eps)
        return M.rms_norm_f32(final_h, self.base.norm, eps)


def make_optimizer(wrapper: ScreenedInklingDepth):
    wrapper.layers = wrapper.base.layers
    wrapper.embed = wrapper.base.embed
    wrapper.lm_head = wrapper.base.lm_head
    return OZ.ShardedInklingMuonH(wrapper, rank=0, world=1, horizon_b2=True, mom_warm_steps=12, emb_wd=0.0)


@torch.no_grad()
def eval_tool_args_bpb(wrapper: ScreenedInklingDepth, wins, pb_lens: np.ndarray) -> float:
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


def run_arm(arm: ArmCfg, seed: int, payload: dict):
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
        loop_num_passes=arm.passes,
        loop_start=arm.loop_s,
        loop_end=arm.loop_e,
        n_layers_per_attn_res_block=arm.block_sz,
        loop_gate_rank=4,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
    )
    torch.manual_seed(seed)
    wrapper = ScreenedInklingDepth(cfg)
    wrapper.init_weights(seed)
    opt = make_optimizer(wrapper)

    rng = np.random.default_rng(seed + 900)
    B = 4
    w_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.00, 1.00, 0.36], dtype=np.float32)
    peak_lr = 0.024
    peak_alr = 0.0096
    steps = arm.steps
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
    n_params = sum(p.numel() for p in wrapper.base.parameters())
    return step0_loss, seen_bpb, unseen_bpb, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/ve5_cache_t96.pt")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default="all")
    args = ap.parse_args()

    payload = torch.load(args.cache, weights_only=False)
    sel = ARMS if args.arms == "all" else [a for a in ARMS if a.name in args.arms.split(",")]
    for arm in sel:
        t0 = time.perf_counter()
        s0, seen, unseen, n_p = run_arm(arm, args.seed, payload)
        print(
            f"seed={args.seed:3d} | {arm.name:18s} | p={n_p:7d} | s0={s0:.5f} | "
            f"seen={seen:.5f} | unseen={unseen:.5f} | gap={unseen-seen:.5f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
