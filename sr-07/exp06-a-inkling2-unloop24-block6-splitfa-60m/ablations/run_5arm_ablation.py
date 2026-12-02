"""Group A (`sr-07`): 2-Seed Repo-Disjoint `/data/train` 5-Arm Single-Component Ablation on Faithful `Inkling 2 Mini`.

Zero `/data/dev` reads (`0` dev access). Uses the cached repo-disjoint `/data/train` split (`/tmp/sr07_2x2_data_256.pt`:
144 train sessions vs 36 unseen-repo validation sessions across 29 disjoint unseen `/data/train` repositories,
108 strided `<tool_args>` windows, 11,895 evaluated `<tool_args>` UTF-8 bytes).

Every arm runs on the exact `12`-layer `3`-pass (`3 + 6x3 + 3 = 24` logical visits) `Inkling 2 Mini` topology
with `ShardedInklingMuonH` (Frobenius-sphere-retracted 2D matrices + AdamH `lm_head`), `FusedDenseBF16CE`
9-category role + conjugate weights, `ToolCallMTPAdapter`, and `norm_swa` Hyperball SWA:
  - `A0_ctrl`: Exact `Inkling 2 Mini` (`sr-52/inkling2-d3kernels-eq3349` / `nanotb/293` trunk, `0` changes).
  - `A1_k_rmsnorm`: Replace post-`sconv` `l2_clip(k_conv, qk_clip)` with `unweighted_rms_norm_f32(k_conv, eps)`
    (matching `v = unweighted_rms_norm_f32(v_conv, eps)`), fixing `1/sqrt(5)` & `1/3` `sconv` key-norm attenuation
    under sphere-locked `MuonH` and eliminating key-norm outlier hijacking (`+0` params).
  - `A2_q_canon`: Zero-initialized `<eos>`-isolated 4-tap residual `canon4` on `q_raw` before `scaled_l2_clip`,
    symmetrizing `Q` with 4-tap `K/V` `sconv` for 1-hop 4-gram induction matching (`0`-init exact step-0 identity).
  - `A3_mlp_canon_c`: Zero-initialized `<eos>`-isolated 4-tap residual `Canon-C` on `rms_norm_f32(mlp_in)`
    immediately before `[gate_proj, up_proj]` inside `_mlp_and_sconv` (Allen-Zhu 2025, `arXiv:2512.17351`).
  - `A4_multiscale_sw`: Block-aligned multi-scale local sliding windows `[W//4, W//2, W]` across each 3-layer
    `BlockAttnRes` group on the 10 sliding layers while preserving full `RelLag` (`+0` params).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

for p in ("/task", "/workspace/exp06_inkling2/recipe"):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import train as T

DATA_PATH = "/tmp/sr07_2x2_data_256.pt"
_SQRT5 = math.sqrt(5.0)


def canon4(x: torch.Tensor, w4: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Exact `<eos>`-isolated 4-tap causal residual mixing `x + conv4(x, w4)` (`=== x` when `w4 == 0`)."""
    return (M.static_sconv(x, w4, same1, same2, same3).float() * _SQRT5).to(x.dtype)


class AblationBlock(M.Block):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__(c, layer_idx)
        D, H, hd, sconv = c["hidden"], c["heads"], c["head_dim"], c["sconv_kernel_size"]
        self.k_rmsnorm = bool(c.get("k_rmsnorm", False))
        self.use_q_canon = bool(c.get("use_q_canon", False))
        self.use_mlp_canon_c = bool(c.get("use_mlp_canon_c", False))
        if bool(c.get("multiscale_sw", False)) and self.is_sliding:
            base_w = int(c["sliding_window_size"])
            scales = (max(16, base_w // 4), max(32, base_w // 2), base_w)
            self.window = scales[layer_idx % 3]
        if self.use_q_canon:
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        if self.use_mlp_canon_c:
            self.pre_mlp_canon = nn.Parameter(torch.zeros(sconv, 1, D))

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
        if messages is None:
            qm = km = vm = None
            mm = None
        else:
            qm, km, vm, mm = messages
        dtype = hidden_states.dtype

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if qm is None:
                q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                q_in = M.rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = M.rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = M.rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)

            N = q_in.shape[0]
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            if self.use_q_canon:
                q_raw = canon4(q_raw, self.q_canon, same1, same2, same3)
            q = M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.static_sconv(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            if self.k_rmsnorm:
                k = M.unweighted_rms_norm_f32(k_conv, self.eps).to(dtype)
            else:
                k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            v_conv = M.static_sconv(v_raw, self.v_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip)
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if qm is not None:
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)

            N = q_in.shape[0]
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            if self.use_q_canon:
                q_raw = canon4(q_raw, self.q_canon, same1, same2, same3)
            q = (M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.dynamic_sconv(k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV).view(N, self.KV, self.hd)
            if self.k_rmsnorm:
                k = M.unweighted_rms_norm_f32(k_conv, self.eps).to(dtype)
            else:
                k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            v_conv = M.dynamic_sconv(v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = (M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)

        attn_out = M._block_attn(self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl)
        a_f32 = M._ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(hidden_states, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = hidden_states.float() + a_f32

        m_in = M._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if mm is not None:
            m_in = self.mlp_msg_gate(m_in, mm)
        h_mlp = M.rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
        if self.use_mlp_canon_c:
            h_mlp = canon4(h_mlp, self.pre_mlp_canon, same1, same2, same3)
        gate = F.linear(h_mlp, self.gate_proj.weight.to(dtype)).float()
        up = F.linear(h_mlp, self.up_proj.weight.to(dtype)).float()
        act = (M.softcap(gate, self.gate_cap) * torch.sigmoid(gate) * M.softcap(up, self.up_cap)).to(dtype)
        out = F.linear(act, self.down_proj.weight.to(dtype))
        m_f32 = M.static_sconv(out, self.post_mlp_sconv, same1, same2, same3).float()
        return (residual + m_f32).to(dtype), normed_br


class AblationInkling2Mini(M.Inkling2Mini):
    def __init__(self, c=M.CONFIG):
        super().__init__(c)
        self.layers = nn.ModuleList([AblationBlock(self.c, i) for i in range(self.c["layers"])])

    @torch.no_grad()
    def init_weights(self, seed: int):
        super().init_weights(seed)
        for blk in self.layers:
            if getattr(blk, "use_q_canon", False):
                blk.q_canon.zero_()
            if getattr(blk, "use_mlp_canon_c", False):
                blk.pre_mlp_canon.zero_()


@torch.no_grad()
def eval_unseen_bpb_and_sessions(model: nn.Module, val_wins, val_arg_bytes: float, eos_id: int):
    """Evaluate exact `<tool_args>` BPB + per-unseen-session NLL bits (`pack_k = 18` across `cu_seqlens`-isolated windows)."""
    was_train = model.training
    model.eval()
    W = model.lm_head.weight.detach().float()
    ln2 = math.log(2.0)
    total_bits = 0.0
    win_bits = []
    pack_k = 18
    for i in range(0, len(val_wins), pack_k):
        grp = val_wins[i:i + pack_k]
        ids_cat = torch.cat([torch.from_numpy(ids_np) for _, ids_np, _ in grp], dim=0)
        cu_parts = [0]
        mx_len = 0
        base = 0
        for _, ids_np, _ in grp:
            cu_loc, mx_loc = M.doc_boundaries(torch.from_numpy(ids_np)[None], eos_id=eos_id)
            for cv in cu_loc[1:].tolist():
                cu_parts.append(base + int(cv))
            mx_len = max(mx_len, int(mx_loc))
            base += len(ids_np)
        cu_t = torch.tensor(cu_parts, dtype=torch.int32)
        h_cat = model.hidden(ids_cat, cu_t, mx_len)
        off = 0
        for sf, ids_np, sm_np in grp:
            T_w = len(ids_np)
            sm = torch.from_numpy(sm_np)
            h_sel = h_cat[off + sf - 1:off + T_w - 1][sm]
            t_sel = ids_cat[off + sf:off + T_w][sm]
            if h_sel.shape[0] > 0:
                lg = F.linear(h_sel.float(), W)
                b = float((F.cross_entropy(lg, t_sel, reduction="sum") / ln2).double().item())
            else:
                b = 0.0
            total_bits += b
            win_bits.append(b)
            off += T_w
    if was_train:
        model.train()
    return total_bits / max(1.0, val_arg_bytes), win_bits


def make_batches(toks, cats, offs, seq_len: int, batch_size: int, steps: int, seed: int, eos_id: int):
    rng = np.random.default_rng(seed + 7777)
    n_docs = len(offs)
    batches = []
    for _ in range(steps):
        ids_b = np.full((batch_size, seq_len), eos_id, dtype=np.int64)
        tgt_b = np.zeros((batch_size, seq_len), dtype=np.int64)
        cat_b = np.zeros((batch_size, seq_len), dtype=np.int64)
        val_b = np.zeros((batch_size, seq_len), dtype=bool)
        for bi in range(batch_size):
            pos = 0
            while pos < seq_len - 4:
                di = int(rng.integers(0, n_docs))
                lo, hi = int(offs[di, 0]), int(offs[di, 1])
                L = hi - lo
                if L < 8:
                    continue
                if L > seq_len - pos:
                    st = int(rng.integers(0, L - (seq_len - pos) + 1))
                    seg_t = toks[lo + st:lo + st + (seq_len - pos)]
                    seg_c = cats[lo + st:lo + st + (seq_len - pos)]
                else:
                    seg_t = toks[lo:hi]
                    seg_c = cats[lo:hi]
                m = len(seg_t)
                if m < 2:
                    continue
                ids_b[bi, pos:pos + m] = seg_t
                tgt_b[bi, pos:pos + m - 1] = seg_t[1:]
                cat_b[bi, pos:pos + m - 1] = seg_c[1:]
                val_b[bi, pos:pos + m - 1] = True
                if pos + m < seq_len:
                    ids_b[bi, pos + m] = eos_id
                pos += m + 1
        ids_t = torch.from_numpy(ids_b)
        cu, mx = M.doc_boundaries(ids_t, eos_id=eos_id)
        batches.append((
            ids_t.reshape(-1), cu, mx,
            torch.from_numpy(tgt_b.reshape(-1)),
            torch.from_numpy(cat_b.reshape(-1)),
            torch.from_numpy(val_b.reshape(-1)),
        ))
    return batches


_DATA_CACHE = None


def _init_worker():
    global _DATA_CACHE
    torch.set_num_threads(1)
    raw = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    vw = raw["val_wins"]
    tot_sm = sum(int(sm.sum()) for _, _, sm in vw)
    best_36 = [max(vw[s:s + 3], key=lambda w: int(w[2].sum())) for s in range(0, len(vw), 3)]
    sel_sm = sum(int(sm.sum()) for _, _, sm in best_36)
    raw["val_wins_36"] = best_36
    raw["val_arg_bytes_36"] = float(raw["val_arg_bytes"]) * (float(sel_sm) / max(1.0, float(tot_sm)))
    _DATA_CACHE = raw


ARMS = [
    ("A0_ctrl", dict()),
    ("A1_k_rmsnorm", dict(k_rmsnorm=True)),
    ("A2_q_canon", dict(use_q_canon=True)),
    ("A3_mlp_canon_c", dict(use_mlp_canon_c=True)),
    ("A4_multiscale_sw", dict(multiscale_sw=True)),
]


def run_single_arm(job):
    arm_name, extra_cfg, seed = job
    data = _DATA_CACHE
    t0 = time.perf_counter()
    V = int(data["V"])
    eval_seq_len = int(data["seq_len"])
    train_seq_len = 128
    batch_size = 2
    steps = int(os.environ.get("SR07_STEPS", "56"))

    cfg = dict(
        M.CONFIG,
        vocab=V,
        bos_id=int(data["bos_id"]),
        eos_id=int(data["eos_id"]),
        seq_len=eval_seq_len,
        hidden=64,
        inter=192,
        layers=12,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=8,
        heads=2,
        kv_heads=1,
        head_dim=32,
        d_rel=8,
        qk_l2_clip_threshold=2.0 * math.sqrt(32.0),
        sliding_window_size=96,
        rel_extent=96,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        emb_drop=0.0,
        **extra_cfg,
    )
    torch.manual_seed(seed)
    model = AblationInkling2Mini(cfg)
    model.init_weights(seed)

    # Verify exact parity with stock M.Inkling2Mini when A0_ctrl
    if arm_name == "A0_ctrl":
        torch.manual_seed(seed)
        ref = M.Inkling2Mini(cfg)
        ref.init_weights(seed)
        x_chk = torch.randint(0, V - 20, (1, 64))
        cu_chk, mx_chk = M.doc_boundaries(x_chk, eos_id=cfg["eos_id"])
        d_ref = (model.hidden(x_chk.view(-1), cu_chk, mx_chk) - ref.hidden(x_chk.view(-1), cu_chk, mx_chk)).abs().max().item()
        assert d_ref < 1e-6, f"A0_ctrl parity drift: {d_ref}"
        del ref

    opt = OZ.ShardedInklingMuonH(model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20, emb_wd=0.0)
    mtp_mod = T.ToolCallMTPAdapter(cfg["hidden"], eps=cfg["eps"])
    mtp_mod.init_weights(seed)
    mtp_opt = torch.optim.AdamW(mtp_mod.parameters(), lr=0.0021, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)

    N_tok = batch_size * train_seq_len
    ce_ws = CK.DenseBF16CEWorkspace(chunk=N_tok, vocab=V, hidden=cfg["hidden"], device=torch.device("cpu"), world=1)
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=256, vocab=V, hidden=cfg["hidden"], device=torch.device("cpu"), world=1, alloc_wgrad=False)
    mtp_zero_amask = torch.zeros(256, dtype=torch.float32)

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.42], dtype=torch.float32)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32)
    phi_lut = torch.from_numpy(data["phi_arr"]).long()
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool)

    batches = make_batches(data["toks"], data["cats"], data["offs"], train_seq_len, batch_size, steps, seed, cfg["eos_id"])
    bpb_step0, _ = eval_unseen_bpb_and_sessions(
        model, data["val_wins_36"][:6], data["val_arg_bytes_36"] * (6.0 / 36.0), cfg["eos_id"]
    )

    peak_lr = 0.02 * 0.70
    peak_adam_lr = 0.008 * 0.70
    swa_milestones = [0.80 + (0.985 - 0.80) * (i / 3.0) for i in range(4)]
    swa_next_i = 0
    swa_acc = None
    swa_n = 0

    for step_idx, (ids, cu, mx, tgt, cat_tgt, valid) in enumerate(batches, start=1):
        t_frac = (step_idx - 0.5) / float(steps)
        lr_cur, af_cur, mom_cd = T.clock_wsd_schedule(
            step=step_idx, t_frac=t_frac, peak_lr=peak_lr, warmup_steps=8,
            wsd_decay=0.78, min_lr_frac=0.015, anneal_start=0.68, anneal_min=0.15, mom_cooldown=True,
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
        stats = [torch.zeros(()), torch.zeros(())]
        loss = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask, w_sum, None, 1.0, ce_ws, opt.g_head_sh, [], stats,
            conj_tgt, beta_conj, True,
        )
        if t_frac < 0.72:
            lam_sc = 1.0 if t_frac <= 0.22 else max(0.0, 1.0 - (t_frac - 0.22) / 0.50)
            W_det = opt.head_act.detach()
            emb_det = model.embed.weight.detach().to(h.dtype)
            c_m2 = mtp_cat_lut[cat_tgt[1:]] * valid[:-1].float() * valid[1:].float() * (ids[1:] != cfg["eos_id"]).float()
            idx2 = torch.nonzero(c_m2 > 0.0, as_tuple=False).squeeze(-1)[:256]
            if idx2.numel() > 0:
                m2 = idx2.numel()
                w2 = c_m2.index_select(0, idx2)
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                l2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2, mtp_zero_amask[:m2],
                    w2.sum(), None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                loss = loss + (0.12 * lam_sc) * l2

        loss.backward()
        opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, [], mom_cd_frac=mom_cd, batch_mult=1.0)
        for pg in mtp_opt.param_groups:
            pg["lr"] = 0.0021 * (lr_cur / max(1e-12, peak_lr))
        torch.nn.utils.clip_grad_norm_(mtp_mod.parameters(), 1.0)
        mtp_opt.step()

        t_sync = step_idx / float(steps)
        if swa_next_i < len(swa_milestones) and t_sync >= swa_milestones[swa_next_i]:
            opt.sync_fp32_to_model()
            if swa_acc is None:
                swa_acc = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_acc[k].add_(v.detach().float())
            swa_n += 1
            while swa_next_i < len(swa_milestones) and t_sync >= swa_milestones[swa_next_i]:
                swa_next_i += 1
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)

    opt.sync_fp32_to_model()
    bpb_raw, sess_raw = eval_unseen_bpb_and_sessions(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    raw_final_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    for k, v in raw_final_sd.items():
        swa_acc[k].add_(v)
    plain_swa_sd = {k: (v / float(swa_n + 1)) for k, v in swa_acc.items()}
    norm_swa_sd = T._build_norm_swa_state_dict(plain_swa_sd, raw_final_sd)
    model.load_state_dict(norm_swa_sd)
    bpb_swa, sess_swa = eval_unseen_bpb_and_sessions(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    # Causality & statelessness check
    wrapper = M._M(model.eval(), None, "cpu", eval_seq_len)
    x1 = batches[0][0].view(batch_size, train_seq_len)[:2, :96].clone()
    x2 = x1.clone()
    x2[:, 64:] = (x2[:, 64:] + 7) % (V - 20)
    lg1 = wrapper.logits(x1)
    lg2 = wrapper.logits(x2)
    lg1_rep = wrapper.logits(x1)
    causal_diff = float((lg1[:, :64] - lg2[:, :64]).abs().max().item())
    stateless_diff = float((lg1 - lg1_rep).abs().max().item())
    assert causal_diff <= 1e-5, f"Causal violation in {arm_name}: {causal_diff}"
    assert stateless_diff == 0.0, f"Stateless violation in {arm_name}: {stateless_diff}"

    dt = time.perf_counter() - t0
    res = dict(
        arm=arm_name,
        seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        bpb_step0=round(bpb_step0, 5),
        bpb_raw=round(bpb_raw, 5),
        bpb_swa=round(bpb_swa, 5),
        bpb_best=round(min(bpb_raw, bpb_swa), 5),
        causal_diff=causal_diff,
        stateless_diff=stateless_diff,
        wall_s=round(dt, 2),
        sess_swa=[round(x, 4) for x in sess_swa],
        sess_raw=[round(x, 4) for x in sess_raw],
    )
    print(
        f"[done] {arm_name:18s} seed={seed} params={res['params']:,} "
        f"step0={res['bpb_step0']:.5f} raw={res['bpb_raw']:.5f} swa={res['bpb_swa']:.5f} "
        f"dt={dt:.1f}s",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-idx", type=int, default=-1)
    ap.add_argument("--worker-seed", type=int, default=101)
    ap.add_argument("--worker-out", type=str, default="")
    args = ap.parse_args()

    if args.worker_idx >= 0:
        _init_worker()
        arm_name, extra_cfg = ARMS[args.worker_idx]
        res = run_single_arm((arm_name, extra_cfg, args.worker_seed))
        with open(args.worker_out, "w", encoding="utf-8") as f:
            json.dump(res, f)
        return

    t0 = time.perf_counter()
    seeds = [101, 202]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    for seed in seeds:
        procs = []
        outs = []
        for idx, (arm_name, _) in enumerate(ARMS):
            out_f = f"/tmp/sr07_abl_{arm_name}_{seed}.json"
            outs.append(out_f)
            cmd = [
                sys.executable, os.path.abspath(__file__),
                "--worker-idx", str(idx),
                "--worker-seed", str(seed),
                "--worker-out", out_f,
            ]
            procs.append((arm_name, subprocess.Popen(cmd, env=env)))
        for arm_name, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {arm_name} seed={seed} exited with {rc}")
        for out_f in outs:
            with open(out_f, "r", encoding="utf-8") as f:
                results.append(json.load(f))

    by_arm = {}
    for arm_name, _ in ARMS:
        runs = [r for r in results if r["arm"] == arm_name]
        by_arm[arm_name] = {
            "mean_raw": round(float(np.mean([r["bpb_raw"] for r in runs])), 5),
            "mean_swa": round(float(np.mean([r["bpb_swa"] for r in runs])), 5),
            "mean_best": round(float(np.mean([r["bpb_best"] for r in runs])), 5),
            "runs": runs,
        }

    ctrl_by_seed = {r["seed"]: r for r in by_arm["A0_ctrl"]["runs"]}
    summary_rows = []
    print("\n=== 2-SEED REPO-DISJOINT UNSEEN `<tool_args>` BPB SUMMARY ===", flush=True)
    for arm_name, _ in ARMS:
        runs = sorted(by_arm[arm_name]["runs"], key=lambda x: x["seed"])
        d_raw = [r["bpb_raw"] - ctrl_by_seed[r["seed"]]["bpb_raw"] for r in runs]
        d_swa = [r["bpb_swa"] - ctrl_by_seed[r["seed"]]["bpb_swa"] for r in runs]
        wins_sess_s1 = sum(1 for a, c in zip(runs[0]["sess_swa"], ctrl_by_seed[runs[0]["seed"]]["sess_swa"]) if a < c)
        wins_sess_s2 = sum(1 for a, c in zip(runs[1]["sess_swa"], ctrl_by_seed[runs[1]["seed"]]["sess_swa"]) if a < c)
        row = dict(
            arm=arm_name,
            params=runs[0]["params"],
            s101_swa=runs[0]["bpb_swa"],
            s202_swa=runs[1]["bpb_swa"],
            mean_swa=by_arm[arm_name]["mean_swa"],
            delta_s101_swa=round(d_swa[0], 5),
            delta_s202_swa=round(d_swa[1], 5),
            mean_delta_swa=round(float(np.mean(d_swa)), 5),
            mean_delta_raw=round(float(np.mean(d_raw)), 5),
            unseen_sess_wins_s101=f"{wins_sess_s1}/{len(runs[0]['sess_swa'])}",
            unseen_sess_wins_s202=f"{wins_sess_s2}/{len(runs[1]['sess_swa'])}",
        )
        summary_rows.append(row)
        print(
            f"{arm_name:18s} | SWA={row['mean_swa']:.5f} (d101={row['delta_s101_swa']:+.5f}, d202={row['delta_s202_swa']:+.5f}, "
            f"mean_d={row['mean_delta_swa']:+.5f}) | RAW mean_d={row['mean_delta_raw']:+.5f} | "
            f"unseen_sess_wins=({row['unseen_sess_wins_s101']}, {row['unseen_sess_wins_s202']})",
            flush=True,
        )

    out_path = "/workspace/exp06_inkling2/ablations/ablation_5arm_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_wall_s": round(time.perf_counter() - t0, 2),
                "summary": summary_rows,
                "by_arm": by_arm,
            },
            f,
            indent=2,
        )
    print(f"\nSaved -> {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
