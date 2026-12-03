"""Group A (`sr-07`): Paired 2-Seed (`101, 202`) Repo-Disjoint `/data/train` Falsification Ladder for `exp07`.

Zero `/data/dev` reads (`0` dev access). Builds `/tmp/sr07_exp07_data.pt` strictly from `/data/train`
(`144` train sessions on seen `/data/train` repositories vs `36` unseen-repo validation sessions across
strictly disjoint `/data/train` repositories + `18` seen-repo sessions to track `mem_gap = unseen - seen`).

Single-factor falsification on top of `C1_unloop24_b6_lexsym` (`24L x 1-pass`, `block=6`, `LexSym` + `DualSurface`
+ `ShardedInklingMuonH` + `HomoConj-CE` + `TF-MTP-{2,3}` + `norm_swa`):
  - `E0_ctrl`: `C1_unloop24_b6_lexsym` + `DualSurface` (`head_bias = 0.0`, exact `exp06` baseline).
  - `E1_args_lse0_froz`: `E0` + Frozen `ArgsOnly-LSE0` `<tool_args>` `lm_head.bias` (`cats in {6,7}` train-only, `logsumexp(b) == 0.0`).
  - `E1b_args_lse0_learn`: `E0` + Learnable `ArgsOnly-LSE0` `lm_head.bias` (`wd=0.0`).
  - `E2_eos_smear`: `E1_args_lse0_froz` + `<eos>`-isolated input `Smear` (`nanotb/353`, `0.20 * sigmoid(proj(h) + bias)`).
  - `E3_b_msar12`: `E1_args_lse0_froz` + `<eos>`-isolated `Boundary MSAR-12` (`w12[0]=0, w12[r]=2^{-r}` at `4` `block=6` boundaries).
  - `E4_qd_canon`: `E1_args_lse0_froz` + `<eos>`-isolated unit-gain `Q-Canon + Canon-D` (`w=0` at `t=0`, `lr_scale=3.0`).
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

for p in ("/task", "/workspace/exp07"):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_kernels as CK
import dsir_extra as DSIR
import inkling_msar12 as MSAR12
import lexical as LEX
import model as M
import optim_zero1 as OZ
import train as T

DATA_PATH = "/tmp/sr07_exp07_data.pt"
_SQRT5 = math.sqrt(5.0)


def canon4(x: torch.Tensor, w4: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
    """Exact `<eos>`-isolated unit-gain 4-tap causal residual (`=== x` when `w4 == 0`)."""
    return (M.static_sconv(x, w4, same1, same2, same3).float() * _SQRT5).to(x.dtype)


def compute_args_lse0_bias(toks: np.ndarray, cats: np.ndarray, offs: np.ndarray, vocab_size: int, mpt: float = 8.0) -> torch.Tensor:
    """Laplace-smoothed `<tool_args>` (`cats in {6, 7}`) log-marginal strictly from training docs (`logsumexp(b) == 0.0`)."""
    counts = np.zeros(int(vocab_size), dtype=np.int64)
    for d_i in range(len(offs)):
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo < 2:
            continue
        t_seg = toks[lo + 1:hi]
        c_seg = cats[lo + 1:hi]
        m = (c_seg == 6) | (c_seg == 7)
        if np.any(m):
            counts += np.bincount(t_seg[m].astype(np.int64), minlength=int(vocab_size))[:vocab_size]
    tot = float(counts.sum())
    V = float(vocab_size)
    if tot <= 0.0:
        return torch.zeros(int(vocab_size), dtype=torch.float32)
    cnt_t = torch.from_numpy(counts.astype(np.float64))
    scaled = cnt_t * ((float(mpt) * V) / tot)
    b = torch.log(scaled + 1.0) - math.log((float(mpt) + 1.0) * V)
    b = b - torch.logsumexp(b, dim=0)
    return b.to(torch.float32)


def build_repo_disjoint_data():
    if os.path.isfile(DATA_PATH):
        return
    t0 = time.perf_counter()
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r")
    src_offs = np.load("/data/train/offsets.npy")
    dec = T.SourceDecoder("/task/tokenizer/tokenizer.json")

    # Scan strided `/data/train` sessions to extract canonical repo keys (`0` `/data/dev` reads)
    n_total = len(src_offs)
    stride = max(1, n_total // 640)
    cand_docs = []
    repo_to_docs = {}
    for d_i in range(0, n_total, stride):
        slo, shi = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
        L = shi - slo
        if L < 512 or L > 24576:
            continue
        body, _, _ = dec.decode_body(src_toks, slo, min(shi, slo + 8192))
        rk = DSIR.extract_repo_key_from_body(body)
        if not rk:
            continue
        repo_to_docs.setdefault(rk, []).append(d_i)
        cand_docs.append((d_i, rk))
        if len(cand_docs) >= 320 and len(repo_to_docs) >= 64:
            break

    # Partition repositories strictly into unseen validation repos (~25%) vs training repos (~75%)
    rng = np.random.default_rng(20261202)
    repos = sorted(repo_to_docs.keys())
    rng.shuffle(repos)
    val_docs_src = []
    val_repos = set()
    train_docs_src = []
    for rk in repos:
        d_list = repo_to_docs[rk]
        if len(val_docs_src) < 36 and len(d_list) <= 3:
            for d_i in d_list:
                if len(val_docs_src) < 36:
                    val_docs_src.append(d_i)
                    val_repos.add(rk)
        else:
            for d_i in d_list:
                if len(train_docs_src) < 144:
                    train_docs_src.append(d_i)
    assert len(val_docs_src) == 36 and len(train_docs_src) == 144, (len(val_docs_src), len(train_docs_src))

    # Fit CustomTikTok (`V=2048`) strictly on the 144 train sessions (`0` holdout leakage)
    sub_offs = src_offs[np.asarray(train_docs_src, dtype=np.int64)]
    ctok = T.fit_custom_tokenizer(
        src_toks, sub_offs, dec,
        target_vocab=2048, fit_docs=144, seed=1337,
        slice_toks=4096, max_mb=8.0, tc_frac=0.10, sys_macro_enable=True,
    )
    tagger = T.ToolArgsTokenTagger(ctok)
    V = int(ctok.vocab_size)

    def _enc_docs(doc_ids):
        tok_parts = []
        cat_parts = []
        offs_l = []
        cur = 0
        for d_i in doc_ids:
            slo, shi = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
            body, hb, he = dec.decode_body(src_toks, slo, shi)
            ids_b = np.asarray(ctok.encode(body), dtype=np.int64)
            arr = np.empty(len(ids_b) + int(hb) + int(he), dtype=np.int64)
            p = 0
            if hb:
                arr[0] = ctok.bos_id
                p = 1
            arr[p:p + len(ids_b)] = ids_b
            p += len(ids_b)
            if he:
                arr[p] = ctok.eos_id
            c_arr = tagger.tag_session_slice(arr[:len(arr) - int(he)], 0, len(arr)).astype(np.int64)
            offs_l.append((cur, cur + len(arr)))
            tok_parts.append(arr)
            cat_parts.append(c_arr)
            cur += len(arr)
        return np.concatenate(tok_parts), np.concatenate(cat_parts), np.asarray(offs_l, dtype=np.int64)

    tr_toks, tr_cats, tr_offs = _enc_docs(train_docs_src)
    va_toks, va_cats, va_offs = _enc_docs(val_docs_src)

    def _extract_eval_wins(toks_a, cats_a, offs_a, seq_len=256, max_docs=36):
        wins = []
        tot_bytes = 0.0
        pb_lens = tagger.pb_lens
        for d_i in range(min(max_docs, len(offs_a))):
            lo, hi = int(offs_a[d_i, 0]), int(offs_a[d_i, 1])
            arr = toks_a[lo:hi]
            ca = cats_a[lo:hi]
            arg_pos = np.flatnonzero((ca == 6) | (ca == 7))
            if len(arg_pos) == 0:
                continue
            # Pick richest `<tool_args>` 256-token window in this session (`sf = 32` context prefix)
            best_w = None
            best_nb = -1
            step_cand = max(1, len(arg_pos) // 6)
            for idx_p in arg_pos[::step_cand]:
                ed = min(len(arr), int(idx_p) + 96)
                st = max(0, ed - seq_len)
                ed = min(len(arr), st + seq_len)
                if ed - st < 48:
                    continue
                sf = min(32, (ed - st) // 2)
                sm = (ca[st + sf:ed] == 6) | (ca[st + sf:ed] == 7)
                nb = int(pb_lens[arr[st + sf:ed][sm]].sum()) if np.any(sm) else 0
                if nb > best_nb:
                    best_nb = nb
                    best_w = (sf, arr[st:ed].copy(), sm.copy(), nb)
            if best_w is not None and best_w[3] > 0:
                wins.append((best_w[0], best_w[1], best_w[2]))
                tot_bytes += float(best_w[3])
        return wins, tot_bytes

    val_wins_36, val_bytes_36 = _extract_eval_wins(va_toks, va_cats, va_offs, seq_len=256, max_docs=36)
    seen_wins_18, seen_bytes_18 = _extract_eval_wins(tr_toks, tr_cats, tr_offs, seq_len=256, max_docs=18)

    surf_rows = LEX.surface_rows(
        ctok.pb,
        tagger.canon_lut,
        specials=(*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id),
    )
    args_lse0 = compute_args_lse0_bias(tr_toks, tr_cats, tr_offs, V, mpt=8.0)
    phi_arr = np.asarray(tagger.canon_lut, dtype=np.int64)

    payload = dict(
        V=V,
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        seq_len=256,
        toks=tr_toks,
        cats=tr_cats,
        offs=tr_offs,
        phi_arr=phi_arr,
        surf_rows=surf_rows,
        args_lse0=args_lse0,
        val_wins_36=val_wins_36,
        val_arg_bytes_36=val_bytes_36,
        seen_wins_18=seen_wins_18,
        seen_arg_bytes_18=seen_bytes_18,
    )
    tmp_p = DATA_PATH + f".tmp.{os.getpid()}"
    torch.save(payload, tmp_p)
    os.replace(tmp_p, DATA_PATH)
    print(
        f"[data] Built {DATA_PATH} in {time.perf_counter() - t0:.1f}s | V={V} | "
        f"val_wins={len(val_wins_36)} ({val_bytes_36:.0f}B across {len(val_repos)} unseen repos) | "
        f"seen_wins={len(seen_wins_18)} ({seen_bytes_18:.0f}B) | lse0_check={float(torch.logsumexp(args_lse0, 0)):.2e}",
        flush=True,
    )


class Exp07Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 5)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel, self.I = H, KV, hd, d_rel, I
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        self.use_q_canon = bool(c.get("use_q_canon", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))

        if layer_idx > 0:
            self.attn_res_query = nn.Parameter(torch.zeros(D) if self.is_sliding else torch.zeros(3, 1, D))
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
        if self.use_q_canon:
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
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
        if self.use_canon_d:
            self.mlp_in_canon = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        N = hidden_states.shape[0]

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else M._BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            q_in = k_in = v_in = M.rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            if self.use_q_canon:
                q_raw = canon4(q_raw, self.q_canon, same1, same2, same3)
            q = M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.static_sconv(k_raw, self.k_sconv, same1, same2, same3).view(N, self.KV, self.hd)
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
            q_in = M.rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = M.rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = M.rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            ls = log_scale[:, None, None]

            q_raw = F.linear(q_in, self.q_proj.weight.to(dtype))
            if self.use_q_canon:
                q_raw = canon4(q_raw, self.q_canon, same1, same2, same3)
            q = (M.scaled_l2_clip(q_raw.view(N, self.H, self.hd), self.q_scale.view(self.H, self.hd), self.qk_clip).float() * ls).to(dtype)

            k_raw = F.linear(k_in, self.k_proj.weight.to(dtype))
            k_conv = M.dynamic_sconv(
                k_raw, k_in, self.k_sconv_static, self.k_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            k = M.l2_clip(k_conv, self.qk_clip)

            v_raw = F.linear(v_in, self.v_proj.weight.to(dtype))
            v_conv = M.dynamic_sconv(
                v_raw, v_in, self.v_sconv_static, self.v_sconv_proj.weight, same1, same2, same3, self.KV
            ).view(N, self.KV, self.hd)
            v = M.unweighted_rms_norm_f32(v_conv, self.eps).to(dtype)

            sinks = F.linear(q_in, self.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, self.rel_linear.weight.to(dtype)).view(N, self.H, self.d_rel)
            rel_states = (M.scaled_l2_clip(rel_raw, self.rel_scale.view(self.H, self.d_rel), self.rel_clip).float() * ls).to(dtype)

        attn_out = M.inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )
        block_residual = hidden_states
        gate_o = torch.sigmoid(F.linear(q_in, self.o_gate_proj.weight.to(dtype)).float())
        proj_o = F.linear((attn_out.reshape(N, -1).float() * gate_o).to(dtype), self.o_proj.weight.to(dtype))
        a_f32 = M.static_sconv(proj_o, self.post_attn_sconv, same1, same2, same3).float()
        if self.use_sublayer_scale:
            a_f32 = a_f32 * self.post_attn_scale.float()

        if self.is_block_boundary:
            normed_br = M.unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.use_boundary_msar:
                u_msar = MSAR12.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = M.unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            else:
                normed_br_msar = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            normed_br_msar = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = M._BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        h_m = M.rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
        if self.use_canon_d:
            gu = F.linear(h_m, torch.cat((self.gate_proj.weight.to(dtype), self.up_proj.weight.to(dtype)), dim=0))
            gu = canon4(gu, self.mlp_in_canon, same1, same2, same3)
            g_t, u_t = gu.chunk(2, dim=-1)
            gate = g_t.float()
            up = u_t.float()
        else:
            gate = F.linear(h_m, self.gate_proj.weight.to(dtype)).float()
            up = F.linear(h_m, self.up_proj.weight.to(dtype)).float()
        act = (M.softcap(gate, self.gate_cap) * torch.sigmoid(gate) * M.softcap(up, self.up_cap)).to(dtype)
        m_f32 = M.static_sconv(F.linear(act, self.down_proj.weight.to(dtype)), self.post_mlp_sconv, same1, same2, same3).float()
        if self.use_sublayer_scale:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar


class Exp07Model(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(M.CONFIG)
        self.c.update(c)
        D = self.c["hidden"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(1, 1, D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        self.layers = nn.ModuleList([Exp07Block(self.c, i) for i in range(self.c["layers"])])
        self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        use_learn_hb = bool(self.c.get("learn_head_bias", False))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=use_learn_hb)
        self.register_buffer("frozen_head_bias", None, persistent=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)
        self.disp_mode = "pos_excess"
        self._ws_dirty = True

    def effective_bias(self):
        if self.lm_head.bias is not None:
            return self.lm_head.bias
        return self.frozen_head_bias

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
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        for blk in self.layers:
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
            if blk.use_q_canon:
                blk.q_canon.zero_()
            if blk.use_canon_d:
                blk.mlp_in_canon.zero_()
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(float(self.c.get("attn_out_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_out_scale_init", 0.5)))
            if blk.use_boundary_msar:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        eps = self.c["eps"]
        n_toks = ids.numel()
        if n_toks == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=torch.float32, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        act_dt = torch.bfloat16
        hidden_states = M.rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        if self.use_smear and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states.float(), self.smear_proj.squeeze(0).float()) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)

        normed_blocks: list = []
        for blk in self.layers:
            hidden_states, nbr, nbr_msar = blk(hidden_states, normed_blocks, meta)
            if nbr is not None:
                if nbr_msar is not None:
                    normed_blocks = [*normed_blocks, nbr, nbr_msar]
                else:
                    normed_blocks = [*normed_blocks, nbr]
        final_h = M._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return M.rms_norm_f32(final_h, self.norm, eps).to(out_dt)


@torch.no_grad()
def eval_bpb(model: Exp07Model, wins, total_bytes: float, eos_id: int):
    was_train = model.training
    model.eval()
    W = model.lm_head.weight.detach().float()
    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        W = LEX.compose_vocab(W, model.head_surface_rows)
    eb = model.effective_bias()
    bf = eb.detach().float() if eb is not None else None
    ln2 = math.log(2.0)
    total_bits = 0.0
    sess_bits = []
    pack_k = 1
    for i in range(0, len(wins), pack_k):
        grp = wins[i:i + pack_k]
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
                lg = F.linear(h_sel.float(), W, bf)
                b = float((F.cross_entropy(lg, t_sel, reduction="sum") / ln2).double().item())
            else:
                b = 0.0
            total_bits += b
            sess_bits.append(b)
            off += T_w
    if was_train:
        model.train()
    return total_bits / max(1.0, total_bytes), sess_bits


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


ARMS = [
    ("E0_ctrl", dict(hb_mode="none")),
    ("E1_args_lse0_froz", dict(hb_mode="frozen")),
    ("E1b_args_lse0_learn", dict(hb_mode="learn", learn_head_bias=True)),
    ("E2_eos_smear", dict(hb_mode="frozen", use_smear=True)),
    ("E3_b_msar12", dict(hb_mode="frozen", use_boundary_msar=True)),
    ("E4_qd_canon", dict(hb_mode="frozen", use_q_canon=True, use_canon_d=True)),
    (
        "E5_18l_fl3_msar12",
        dict(
            hb_mode="frozen",
            use_boundary_msar=True,
            layers=18,
            loop_start=3,
            loop_end=15,
            n_layers_per_attn_res_block=3,
            full_attn_offset=3,
            steps_override=75,
        ),
    ),
    (
        "E6_18l_fl3_sub_msar12",
        dict(
            hb_mode="frozen",
            use_boundary_msar=True,
            sublayer_scale=True,
            layers=18,
            loop_start=3,
            loop_end=15,
            n_layers_per_attn_res_block=3,
            full_attn_offset=3,
            steps_override=75,
        ),
    ),
]


def run_worker(arm_idx: int, seed: int, out_path: str):
    torch.set_num_threads(1)
    data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    arm_name, extra_cfg = ARMS[arm_idx]
    t0 = time.perf_counter()

    V = int(data["V"])
    eval_seq_len = int(data["seq_len"])
    train_seq_len = 128
    batch_size = 2
    steps = int(extra_cfg.get("steps_override", os.environ.get("SR07_STEPS", "56")))

    cfg = dict(
        M.CONFIG,
        vocab=V,
        bos_id=int(data["bos_id"]),
        eos_id=int(data["eos_id"]),
        seq_len=eval_seq_len,
        hidden=64,
        inter=192,
        layers=24,
        loop_start=6,
        loop_end=18,
        loop_num_passes=1,
        n_layers_per_attn_res_block=6,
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
    model = Exp07Model(cfg)
    model.init_weights(seed)

    # Exact parity check on E0_ctrl vs M.Inkling2Mini
    surf_rows = data["surf_rows"].long()
    model.surface_rows = surf_rows.clone()
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    hb_mode = extra_cfg.get("hb_mode", "none")
    if hb_mode == "frozen":
        model.frozen_head_bias = data["args_lse0"].float().clone()
    elif hb_mode == "learn":
        model.lm_head.bias.data.copy_(data["args_lse0"].float())

    if arm_name == "E0_ctrl":
        torch.manual_seed(seed)
        ref = M.Inkling2Mini(cfg)
        ref.init_weights(seed)
        ref.surface_rows = surf_rows.clone()
        ref.head_surface_rows = surf_rows.clone()
        LEX.zero_non_owner_(ref.embed.weight.data, ref.surface_rows)
        LEX.zero_non_owner_(ref.lm_head.weight.data, ref.head_surface_rows)
        x_chk = torch.randint(0, V - 20, (1, 64))
        cu_chk, mx_chk = M.doc_boundaries(x_chk, eos_id=cfg["eos_id"])
        d_ref = (model.hidden(x_chk.view(-1), cu_chk, mx_chk) - ref.hidden(x_chk.view(-1), cu_chk, mx_chk)).abs().max().item()
        assert d_ref < 1e-6, f"E0_ctrl parity drift vs M.Inkling2Mini: {d_ref}"
        del ref

    opt = OZ.ShardedInklingMuonH(
        model, rank=0, world=1, horizon_b2=True, mom_warm_steps=20,
        wd_emb=0.02, head_bias_wd=0.0, head_bias_lr_scale=1.0,
    )
    if cfg.get("use_q_canon") or cfg.get("use_canon_d"):
        canon_ids = {id(p) for n, p in model.named_parameters() if "canon" in n}
        reg_non2d = [p for p in opt.non_2d if id(p) not in canon_ids]
        can_non2d = [p for p in opt.non_2d if id(p) in canon_ids]
        opt._adam_groups_spec = [{"params": [opt.emb], "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.02}]
        if reg_non2d:
            opt._adam_groups_spec.append({"params": reg_non2d, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0})
        if can_non2d:
            opt._adam_groups_spec.append({"params": can_non2d, "lr": 0.0, "lr_scale": 3.0, "weight_decay": 0.0})
        if opt.head_bias:
            opt._adam_groups_spec.append({"params": opt.head_bias, "lr": 0.0, "lr_scale": 1.0, "weight_decay": 0.0})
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

    batches = make_batches(data["toks"], data["cats"], data["offs"], train_seq_len, batch_size, steps, seed, cfg["eos_id"])
    bpb_step0, _ = eval_bpb(model, data["val_wins_36"][:6], data["val_arg_bytes_36"] * (6.0 / len(data["val_wins_36"])), cfg["eos_id"])

    peak_lr = 0.02 * 0.70
    peak_adam_lr = 0.008 * 0.70
    pema_start = 0.78

    t_train0 = time.perf_counter()
    for step_idx, (ids, cu, mx, tgt, cat_tgt, valid) in enumerate(batches, start=1):
        t_frac = (step_idx - 0.5) / float(steps)
        lr_cur, _, mom_cd = T.clock_wsd_schedule(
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
            none_grads = [n for n, p in model.named_parameters() if p is not model.lm_head.weight and p.grad is None]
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
            opt.pema_update(max(1e-3, t_end - pema_start + 0.01), gamma=3.50)

    train_dt = time.perf_counter() - t_train0
    opt.sync_fp32_to_model()
    bpb_raw, sess_raw = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="swa", alpha=1.0, live_adam_backup=None)
    bpb_swa, sess_swa = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="pema", alpha=1.0, live_adam_backup=bak)
    bpb_pema, sess_pema = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])
    seen_pema, _ = eval_bpb(model, data["seen_wins_18"], data["seen_arg_bytes_18"], cfg["eos_id"])

    # Causality & `<eos>`-isolation check (`max_diff == 0.0` in FP32)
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
        f"[done] {arm_name:22s} s={seed} | step0={res['bpb_step0']:.4f} raw={res['bpb_raw']:.5f} "
        f"swa={res['bpb_swa']:.5f} pema={res['bpb_pema']:.5f} gap={res['mem_gap']:+.4f} "
        f"eos_d={eos_diff:.1e} ({res['wall_s']:.1f}s)",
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

    build_repo_disjoint_data()
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    pending = []
    for idx, (arm_name, _) in enumerate(ARMS):
        for seed in (101, 202):
            out_f = f"/tmp/sr07_exp07_{arm_name}_{seed}.json"
            if os.path.isfile(out_f):
                with open(out_f, "r", encoding="utf-8") as f:
                    results.append(json.load(f))
            else:
                pending.append((idx, arm_name, seed, out_f))
    # Run pending jobs in waves of 4 single-threaded workers matching `cpu_millis = 4000`
    for w0 in range(0, len(pending), 4):
        wave = pending[w0:w0 + 4]
        procs = []
        for idx, arm_name, seed, out_f in wave:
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

    e0 = by_arm["E0_ctrl"]
    e1 = by_arm["E1_args_lse0_froz"]
    print("\n=== EXP07 2-SEED UNSEEN-REPO <tool_args> BPB ABLATION ===", flush=True)
    summary = []
    for arm_name, _ in ARMS:
        r101, r202 = by_arm[arm_name][101], by_arm[arm_name][202]
        m_pema = 0.5 * (r101["bpb_pema"] + r202["bpb_pema"])
        m_swa = 0.5 * (r101["bpb_swa"] + r202["bpb_swa"])
        m_raw = 0.5 * (r101["bpb_raw"] + r202["bpb_raw"])
        m_gap = 0.5 * (r101["mem_gap"] + r202["mem_gap"])
        d_e0 = [r101["bpb_pema"] - e0[101]["bpb_pema"], r202["bpb_pema"] - e0[202]["bpb_pema"]]
        d_e1 = [r101["bpb_pema"] - e1[101]["bpb_pema"], r202["bpb_pema"] - e1[202]["bpb_pema"]]
        wins_e1 = sum(1 for d in d_e1 if d < -1e-6)
        row = dict(
            arm=arm_name,
            params=r101["params"],
            s101_pema=r101["bpb_pema"],
            s202_pema=r202["bpb_pema"],
            mean_pema=round(m_pema, 5),
            mean_swa=round(m_swa, 5),
            mean_raw=round(m_raw, 5),
            mean_mem_gap=round(m_gap, 5),
            d_vs_e0=[round(x, 5) for x in d_e0],
            mean_d_vs_e0=round(float(np.mean(d_e0)), 5),
            d_vs_e1=[round(x, 5) for x in d_e1],
            mean_d_vs_e1=round(float(np.mean(d_e1)), 5),
            wins_vs_e1=f"{wins_e1}/2",
        )
        summary.append(row)
        print(
            f"{arm_name:22s} | PEMA={row['mean_pema']:.5f} (101={r101['bpb_pema']:.5f}, 202={r202['bpb_pema']:.5f}) "
            f"| vs E0={row['mean_d_vs_e0']:+.5f} | vs E1={row['mean_d_vs_e1']:+.5f} ({wins_e1}/2) | gap={m_gap:+.4f}",
            flush=True,
        )

    out_json = "/workspace/exp07/ablations/ablation_exp07_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": results, "wall_s": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"Saved -> {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
