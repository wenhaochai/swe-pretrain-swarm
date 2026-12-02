"""Group A (`sr-07`): 2-Seed Repo-Disjoint `/data/train` 8-Arm Unlooped-24L & `BigramLexMixV` Ablation on `Inkling 2 Mini`.

Zero `/data/dev` reads (`0` dev access). Reuses `/tmp/sr07_2x2_data_256.pt` (`144` train sessions vs `36` unseen-repo
validation sessions across `29` disjoint unseen `/data/train` repositories, `11,895` `<tool_args>` UTF-8 bytes).
Runs strictly `<= 4` concurrent single-threaded CPU workers (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).

Single-change 8-arm ladder (`24` logical visits across all arms, `ShardedInklingMuonH` + linear WSD + `norm_swa`):
  - `U0_loop3_clone`: Stock `12L x 3-pass = 24v`, `block=3`, `VE-Free`, stock clone `lm_head` (`A0_ctrl` anchor).
  - `U1_loop3_indep`: `U0` + independent `lm_head.weight = z_head / sqrt(D)` while keeping `embed.weight = z_emb / D`
    (`#33e57c7` self-echo fix without `emb_sqrtD` AdamW regression).
  - `U2_unloop24_b3`: `24L x 1-pass = 24v` (`loop_num_passes=1`, `0` dead `MessageGate` / `message_queries`),
    `block=3`, `VE-Free`, `indep_head=True` (`13:30 UTC` owner directive: unlooped `24L` vs looped `12L x 3` at equal visits).
  - `U3_unloop24_b6`: `U2` with `n_layers_per_attn_res_block = 6` (`4` `5:1` hybrid `BlockAttnRes` units vs `8`).
  - `U4_unloop24_sparseve`: `U2` + sparse `[V, KV*hd]` token Value Embeddings (`4` cyclic tables in `Adam` + head gate).
  - `U5_unloop24_lexmix8`: `U2` + `8`-layer dense `NorMuonH` `BoundaryLexMixV` on `(l+1)%3 == 0` (`b_init = -1.5`,
    complementary `2(1-sig)*v_raw + 2*sig*(x0 @ W_ve^T)` before `v_sconv`, `0` `[V, D]` tables).
  - `U6_unloop24_lexmix24`: `U2` + all-`24`-layer dense `NorMuonH` `LexMixV` (`nanotb/336` `use_lexmix_v=True`:
    complementary `2(1-sig)*v_raw + 2*sig*(x0 @ W_ve^T)` before `v_sconv` across all `24` layers, `0` `[V, D]` tables).
  - `U7_unloop24_bigram_lexmix24`: `U6` + `<eos>`-isolated entry `Smear` (`x0[t] = RMSNorm(e_t + g_t * e_{t-1})`)
    feeding both `BlockAttnRes` anchor `x0` and `24`-layer pre-`v_sconv` `LexMixV`.
"""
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

for p in ("/task", "/workspace/exp06_inkling2/recipe"):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import train as T

DATA_PATH = "/tmp/sr07_2x2_data_256.pt"


class UnloopBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        lexmix_mode = c.get("lexmix_mode", "none")
        self.has_lexmix = (
            (lexmix_mode == "all24")
            or (lexmix_mode == "boundary8" and ((layer_idx + 1) % 3 == 0))
        )
        self.has_sparse_ve = bool(c.get("sparse_ve", False))
        self.lexmix_bias_init = float(c.get("lexmix_bias_init", -1.5))
        self.veg_dim = min(32, D)

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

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
        if self.has_lexmix:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, self.veg_dim))
            self.ve_gate_b = nn.Parameter(torch.full((KV,), self.lexmix_bias_init))
        elif self.has_sparse_ve:
            self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, self.veg_dim))
            self.ve_gate_b = nn.Parameter(torch.full((KV,), -1.5))

        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = M.MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = M.MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = M.MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = M.MessageGate(D, c["loop_gate_rank"], self.eps)

    def _apply_ve_mix(self, v_raw: torch.Tensor, v_in: torch.Tensor, ve_ext: torch.Tensor) -> torch.Tensor:
        N = v_raw.shape[0]
        dt = v_raw.dtype
        sig = torch.sigmoid(
            F.linear(v_in[:, :self.veg_dim].float(), self.ve_gate_w.squeeze(0).float(), self.ve_gate_b.float())
        )
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        return (g_vr * v_raw.view(N, self.KV, self.hd) + g_ve * ve_ext.view(N, self.KV, self.hd)).reshape(N, -1)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_ext=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
        if messages is None:
            qm = km = vm = mm = None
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
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype)).view(N, self.H, self.hd)
            q = M.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.static_sconv(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            if ve_ext is not None:
                v_raw = self._apply_ve_mix(v_raw, v_in, ve_ext)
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
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype)).view(N, self.H, self.hd)
            q = (M.scaled_l2_clip(q_raw, self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.dynamic_sconv(
                k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            if ve_ext is not None:
                v_raw = self._apply_ve_mix(v_raw, v_in, ve_ext)
            v_conv = M.dynamic_sconv(
                v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = (M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)

        attn_out = M._block_attn(
            self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl
        )
        return M._block_post(self, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3)


class UnloopInkling2Mini(nn.Module):
    def __init__(self, c=M.CONFIG):
        super().__init__()
        self.c = dict(M.CONFIG)
        self.c.update(c)
        D = self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_gate_w = nn.Parameter(torch.zeros(1, 1, D))
            self.smear_gate_b = nn.Parameter(torch.full((1,), -2.0))
        self.sparse_ve = bool(self.c.get("sparse_ve", False))
        if self.sparse_ve:
            # 3D `[1, V, KV*hd]` so `optim_zero1` places sparse VE tables cleanly in Adam (`non_2d`)
            self.ve_tables = nn.ParameterList([
                nn.Parameter(torch.empty(1, self.c["vocab"], KV * hd)) for _ in range(4)
            ])
        self.layers = nn.ModuleList([UnloopBlock(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1:
            num_loop = self.c["loop_end"] - self.c["loop_start"]
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        if bool(self.c.get("indep_head", True)):
            z_head = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.use_smear:
            self.smear_gate_w.zero_()
            self.smear_gate_b.fill_(-2.0)
        if self.sparse_ve:
            ekv = self.c["kv_heads"] * self.c["head_dim"]
            for vt in self.ve_tables:
                vt.copy_(tn(vt.shape) / math.sqrt(ekv))

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if getattr(blk, "has_lexmix", False):
                # Orthogonal NorMuonH init for W_ve `[KV*hd, D]` so ||W_ve||_F matches row-unit scale
                w_raw = tn(blk.ve_proj.weight.shape).float()
                q_orth, _ = torch.linalg.qr(w_raw.T, mode="reduced")
                blk.ve_proj.weight.copy_(q_orth.T.to(blk.ve_proj.weight.dtype))
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.fill_(blk.lexmix_bias_init)
            elif getattr(blk, "has_sparse_ve", False):
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.fill_(-1.5)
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

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, None, None)

        x_emb = self.embed(ids)
        act_dt = torch.bfloat16 if x_emb.is_cuda else torch.float32
        if self.use_smear and n_toks > 1:
            ef = x_emb.float()
            prev_ef = F.pad(ef[:-1] * same1, (0, 0, 1, 0))
            g_sm = torch.sigmoid(
                F.linear(ef, self.smear_gate_w.squeeze(0).float(), self.smear_gate_b.float())
            )
            x_emb = ef + g_sm * prev_ef

        hidden_states = M.rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        x0 = hidden_states
        normed_blocks: list = []

        # Fused trunk-entry LexMixV GEMM if active
        lex_layers = [blk for blk in self.layers if blk.has_lexmix]
        if lex_layers:
            w_cat = torch.cat([blk.ve_proj.weight.to(act_dt) for blk in lex_layers], dim=0)
            ve_chunks = F.linear(x0, w_cat).chunk(len(lex_layers), dim=-1)
            ve_by_layer = {blk.layer_idx: vc for blk, vc in zip(lex_layers, ve_chunks)}
        elif self.sparse_ve:
            vt_outs = [vt.squeeze(0)[ids].to(act_dt) for vt in self.ve_tables]
            ve_by_layer = {i: vt_outs[i % 4] for i in range(len(self.layers))}
        else:
            ve_by_layer = {}

        if n_passes == 1:
            for blk in self.layers:
                hidden_states, nb = blk(hidden_states, normed_blocks, None, meta, ve_by_layer.get(blk.layer_idx))
                if nb is not None:
                    normed_blocks.append(nb)
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for i in range(loop_start):
                hidden_states, nb = self.layers[i](hidden_states, normed_blocks, None, meta, ve_by_layer.get(i))
                if nb is not None:
                    normed_blocks = [*normed_blocks, nb]
            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            for layer_idx in range(loop_start, loop_end):
                hidden_states, nb = self.layers[layer_idx](
                    hidden_states, normed_blocks, None, meta, ve_by_layer.get(layer_idx)
                )
                if nb is not None:
                    normed_blocks = [*normed_blocks, nb]
            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = M.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, layer_idx in enumerate(range(loop_start, loop_end)):
                    msgs_i = all_msgs[li].unbind(0)
                    hidden_states, nb = self.layers[layer_idx](
                        hidden_states, normed_blocks, msgs_i, meta, ve_by_layer.get(layer_idx)
                    )
                    if nb is not None:
                        normed_blocks = [*normed_blocks, nb]
            for i in range(loop_end, len(self.layers)):
                hidden_states, nb = self.layers[i](hidden_states, normed_blocks, None, meta, ve_by_layer.get(i))
                if nb is not None:
                    normed_blocks = [*normed_blocks, nb]

        h_final = M._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return M.rms_norm_f32(h_final, self.norm, eps).to(act_dt)


@torch.no_grad()
def eval_unseen_bpb_and_sessions(model: nn.Module, val_wins, val_arg_bytes: float, eos_id: int):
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
    ("U0_loop3_clone", dict(layers=12, loop_num_passes=3, n_layers_per_attn_res_block=3, indep_head=False)),
    ("U1_loop3_indep", dict(layers=12, loop_num_passes=3, n_layers_per_attn_res_block=3, indep_head=True)),
    ("U2_unloop24_b3", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=True)),
    ("U3_unloop24_b6", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=6, indep_head=True)),
    ("U4_unloop24_sparseve", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=True, sparse_ve=True)),
    ("U5_unloop24_lexmix8", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=True, lexmix_mode="boundary8", lexmix_bias_init=-1.5)),
    ("U6_unloop24_lexmix24", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=True, lexmix_mode="all24", lexmix_bias_init=-1.5)),
    ("U7_unloop24_bigram_lex24", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=True, lexmix_mode="all24", lexmix_bias_init=-1.5, use_smear=True)),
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
    )
    cfg.update(extra_cfg)
    if cfg["n_layers_per_attn_res_block"] == 6 and cfg["loop_num_passes"] == 1:
        cfg["loop_start"] = 6
        cfg["loop_end"] = 18

    torch.manual_seed(seed)
    model = UnloopInkling2Mini(cfg)
    model.init_weights(seed)

    if arm_name == "U0_loop3_clone":
        torch.manual_seed(seed)
        ref = M.Inkling2Mini(cfg)
        ref.init_weights(seed)
        x_chk = torch.randint(0, V - 20, (1, 64))
        cu_chk, mx_chk = M.doc_boundaries(x_chk, eos_id=cfg["eos_id"])
        d_ref = (model.hidden(x_chk.view(-1), cu_chk, mx_chk) - ref.hidden(x_chk.view(-1), cu_chk, mx_chk)).abs().max().item()
        assert d_ref < 1e-6, f"U0_loop3_clone parity drift: {d_ref}"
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

    t_train0 = time.perf_counter()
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
        if step_idx == 1:
            none_grads = [n for n, p in model.named_parameters() if p is not model.lm_head.weight and p.grad is None]
            assert not none_grads, f"Dead/unused parameters in {arm_name}: {none_grads}"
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
    train_dt = time.perf_counter() - t_train0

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
        ms_per_step=round(1000.0 * train_dt / float(steps), 2),
        causal_diff=causal_diff,
        stateless_diff=stateless_diff,
        wall_s=round(dt, 2),
        sess_swa=[round(x, 4) for x in sess_swa],
        sess_raw=[round(x, 4) for x in sess_raw],
    )
    print(
        f"[done] {arm_name:24s} seed={seed} params={res['params']:,} "
        f"step0={res['bpb_step0']:.5f} raw={res['bpb_raw']:.5f} swa={res['bpb_swa']:.5f} "
        f"ms/st={res['ms_per_step']:.1f} dt={dt:.1f}s",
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
    max_workers = 4  # Strictly <= 4.0 vCPU sandbox limit
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    jobs = [(idx, arm_name, seed) for seed in seeds for idx, (arm_name, _) in enumerate(ARMS)]
    results = []

    for wave_start in range(0, len(jobs), max_workers):
        wave = jobs[wave_start:wave_start + max_workers]
        procs = []
        outs = []
        for idx, arm_name, seed in wave:
            out_f = f"/tmp/sr07_unloop_{arm_name}_{seed}.json"
            outs.append(out_f)
            cmd = [
                sys.executable, os.path.abspath(__file__),
                "--worker-idx", str(idx),
                "--worker-seed", str(seed),
                "--worker-out", out_f,
            ]
            procs.append((arm_name, seed, subprocess.Popen(cmd, env=env)))
        for arm_name, seed, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {arm_name} seed={seed} exited with {rc}")
        for out_f in outs:
            with open(out_f, "r", encoding="utf-8") as f:
                results.append(json.load(f))

    by_arm = {}
    for arm_name, _ in ARMS:
        runs = sorted([r for r in results if r["arm"] == arm_name], key=lambda x: x["seed"])
        by_arm[arm_name] = {
            "mean_step0": round(float(np.mean([r["bpb_step0"] for r in runs])), 5),
            "mean_raw": round(float(np.mean([r["bpb_raw"] for r in runs])), 5),
            "mean_swa": round(float(np.mean([r["bpb_swa"] for r in runs])), 5),
            "mean_best": round(float(np.mean([r["bpb_best"] for r in runs])), 5),
            "mean_ms": round(float(np.mean([r["ms_per_step"] for r in runs])), 2),
            "runs": runs,
        }

    # Compare both vs U0_loop3_clone and vs U1_loop3_indep (equal-visit looped control)
    u0_by_seed = {r["seed"]: r for r in by_arm["U0_loop3_clone"]["runs"]}
    u1_by_seed = {r["seed"]: r for r in by_arm["U1_loop3_indep"]["runs"]}
    summary_rows = []
    print("\n=== 2-SEED REPO-DISJOINT UNSEEN `<tool_args>` BPB SUMMARY (vs U1_loop3_indep) ===", flush=True)
    for arm_name, _ in ARMS:
        runs = by_arm[arm_name]["runs"]
        d_swa_u1 = [r["bpb_swa"] - u1_by_seed[r["seed"]]["bpb_swa"] for r in runs]
        d_raw_u1 = [r["bpb_raw"] - u1_by_seed[r["seed"]]["bpb_raw"] for r in runs]
        d_swa_u0 = [r["bpb_swa"] - u0_by_seed[r["seed"]]["bpb_swa"] for r in runs]
        w_s1 = sum(1 for a, c in zip(runs[0]["sess_swa"], u1_by_seed[runs[0]["seed"]]["sess_swa"]) if a < c)
        w_s2 = sum(1 for a, c in zip(runs[1]["sess_swa"], u1_by_seed[runs[1]["seed"]]["sess_swa"]) if a < c)
        row = dict(
            arm=arm_name,
            params=runs[0]["params"],
            mean_step0=by_arm[arm_name]["mean_step0"],
            s101_swa=runs[0]["bpb_swa"],
            s202_swa=runs[1]["bpb_swa"],
            mean_swa=by_arm[arm_name]["mean_swa"],
            mean_raw=by_arm[arm_name]["mean_raw"],
            d101_vs_u1=round(d_swa_u1[0], 5),
            d202_vs_u1=round(d_swa_u1[1], 5),
            mean_d_vs_u1=round(float(np.mean(d_swa_u1)), 5),
            mean_d_raw_vs_u1=round(float(np.mean(d_raw_u1)), 5),
            mean_d_vs_u0=round(float(np.mean(d_swa_u0)), 5),
            unseen_sess_wins_vs_u1=[f"{w_s1}/36", f"{w_s2}/36"],
            mean_ms_per_step=by_arm[arm_name]["mean_ms"],
        )
        summary_rows.append(row)
        print(
            f"{arm_name:24s} | step0={row['mean_step0']:.4f} | SWA={row['mean_swa']:.5f} "
            f"(d101={row['d101_vs_u1']:+.5f}, d202={row['d202_vs_u1']:+.5f}, mean_d_vs_U1={row['mean_d_vs_u1']:+.5f}, "
            f"vs_U0={row['mean_d_vs_u0']:+.5f}) | sess_wins=({w_s1}/36, {w_s2}/36) | {row['mean_ms_per_step']:.1f}ms/st",
            flush=True,
        )

    out_json = "/workspace/exp06_inkling2/ablations/ablation_unloop_lexmix_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_rows, "by_arm": by_arm, "wall_s": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"\nSaved -> {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
