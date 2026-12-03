"""Group A (`sr-07`): Paired 2-Seed (`101, 202`) Repo-Disjoint `/data/train` Ablation Ladder for `exp08`.

Zero `/data/dev` reads (`0` dev access). Reuses `/tmp/sr07_exp07_data.pt` (`144` train sessions on seen
`/data/train` repositories vs `36` unseen-repo validation sessions across `33` strictly disjoint `/data/train`
repositories, `22,864 B` `<tool_args>`) and caches `/tmp/sr07_exp08_rb.pt` (`RepoSqrt` `<tool_args>` marginal
computed strictly on the `144` training sessions).

Wave 1 — Single-Factor Falsification on top of `E6_18l_fl3_sub_msar12` (`exp07` shipped model, holding
re-origined `PEMA(pema_start=0.78, gamma=1.94)` fixed across every arm):
  - `G0_exp07_ctrl`: Exact `exp07` (`18L x 1p`, `block=3`, `full_attn_offset=3` -> `Full@[3,9,15]`,
    `<eos>`-isolated `Boundary MSAR-12`, `SublayerScale(2.0, 0.5)`, uniform Frozen `ArgsOnly-LSE0(mpt=8)`,
    `Scale-Decoupled LexSym`, `DualSurface`, `HomoConj-CE`, `TF-MTP`, `steps=75`).
  - `G1_block6_off5`: `G0` with `n_layers_per_attn_res_block=6, full_attn_offset=5` (`Full@[5,11,17]` depositing
    32K retrieval directly into `BlockAttnRes` boundaries `[6, 12]` and `final_h`, `NB=6 <= 8`).
  - `G2_reposqrt_lse0`: `G0` with `RepoSqrt-Balanced Frozen ArgsOnly-LSE0` (`rb=0.5, mpt=8.0, lse=0.0`).
  - `G3_mlpx0_anchor`: `G0` with learnable per-layer `mlp_x0_anchor(0.25)` (`m_in = _BLOCK_AR(...) + w_x0 * x0`).
  - `G4_hydra_ngram0`: `G0` with `<eos>`-isolated unit-anchor `{2,3}`-gram `NgramDepthSource` at Depth Source 0.
  - `G5a_dct_eqstep`: `G0` with `sr-72` DCT-II `projected_rel_proj` (`NEAR=6, NFREQ=8` for `rel_extent=96`) at equal `steps=75`.
  - `G5b_dct_isotime`: `G5a` at conservative `+24%` iso-time step budget (`steps=93` vs `75`, `715ms -> 576ms/step`).

Wave 2 — Progressive Stack (`--wave 2`):
  - Evaluates stacked combinations of `2/2`-seed Wave-1 winners (`G6_*`).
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
RB_CACHE_PATH = "/tmp/sr07_exp08_rb.pt"
_DCT_CACHE = {}


def _dct_basis(L: int, F_modes: int, device: torch.device):
    key = (int(L), int(F_modes), str(device))
    if key not in _DCT_CACHE:
        w = np.pi * np.arange(F_modes, dtype=np.float64) / float(L)
        B = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w))
        Bp = np.linalg.pinv(B)
        _DCT_CACHE[key] = (
            torch.tensor(B, dtype=torch.float32, device=device),
            torch.tensor(Bp, dtype=torch.float32, device=device),
        )
    return _DCT_CACHE[key]


def projected_rel_proj(P: torch.Tensor, rel_ext: int, window: int, is_sliding: bool, near: int = 6, nfreq: int = 8) -> torch.Tensor:
    """Exact `sr-72` DCT-II mid-band projection (`P[:near]` exact + `B @ B^+ @ P[near:span]`)."""
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_c = min(int(near), span)
    L = span - near_c
    if L <= 0:
        return P
    B, Bp = _dct_basis(L, min(int(nfreq), L), P.device)
    Pm = B @ (Bp @ P[near_c:near_c + L].float())
    return torch.cat([P[:near_c].float(), Pm, P[near_c + L:].float()], dim=0).to(P.dtype)


def build_reposqrt_cache():
    """Reconstructs the exact `144` train session repo keys (`0` `/data/dev` reads) and caches `args_lse0_rb05`."""
    if os.path.isfile(RB_CACHE_PATH):
        return
    if not os.path.isfile(DATA_PATH):
        raise RuntimeError(f"Missing {DATA_PATH}; build repo-disjoint data first.")
    t0 = time.perf_counter()
    data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    V = int(data["V"])
    tr_toks = data["toks"]
    tr_cats = data["cats"]
    tr_offs = data["offs"]

    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r")
    src_offs = np.load("/data/train/offsets.npy")
    dec = T.SourceDecoder("/task/tokenizer/tokenizer.json")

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

    rng = np.random.default_rng(20261202)
    repos = sorted(repo_to_docs.keys())
    rng.shuffle(repos)
    val_docs_src = []
    train_docs_src = []
    train_doc_repos = []
    for rk in repos:
        d_list = repo_to_docs[rk]
        if len(val_docs_src) < 36 and len(d_list) <= 3:
            for d_i in d_list:
                if len(val_docs_src) < 36:
                    val_docs_src.append(d_i)
        else:
            for d_i in d_list:
                if len(train_docs_src) < 144:
                    train_docs_src.append(d_i)
                    train_doc_repos.append(rk)
    assert len(train_docs_src) == len(tr_offs) == 144

    # Pass 1: total `<tool_args>` tokens per training repository
    repo_arg_mass = {}
    doc_arg_segs = []
    for idx_d, rk in enumerate(train_doc_repos):
        lo, hi = int(tr_offs[idx_d, 0]), int(tr_offs[idx_d, 1])
        if hi - lo < 2:
            doc_arg_segs.append((rk, np.empty(0, dtype=np.int64)))
            continue
        t_seg = tr_toks[lo + 1:hi]
        c_seg = tr_cats[lo + 1:hi]
        m = (c_seg == 6) | (c_seg == 7)
        sel = t_seg[m].astype(np.int64) if np.any(m) else np.empty(0, dtype=np.int64)
        doc_arg_segs.append((rk, sel))
        repo_arg_mass[rk] = repo_arg_mass.get(rk, 0) + int(len(sel))

    def _make_rb_lse0(rb_pow: float, mpt: float = 8.0) -> torch.Tensor:
        w_counts = np.zeros(V, dtype=np.float64)
        for rk, sel in doc_arg_segs:
            if len(sel) == 0:
                continue
            mass = max(1.0, float(repo_arg_mass.get(rk, len(sel))))
            w_d = mass ** (-float(rb_pow))
            w_counts += w_d * np.bincount(sel, minlength=V)[:V].astype(np.float64)
        tot_w = float(w_counts.sum())
        Vf = float(V)
        cnt_t = torch.from_numpy(w_counts)
        scaled = cnt_t * ((float(mpt) * Vf) / max(1e-12, tot_w))
        b = torch.log(scaled + 1.0) - math.log((float(mpt) + 1.0) * Vf)
        b = b - torch.logsumexp(b, dim=0)
        return b.to(torch.float32)

    rb05 = _make_rb_lse0(0.5, mpt=8.0)
    rb00 = _make_rb_lse0(0.0, mpt=8.0)
    max_unif_diff = float((rb00 - data["args_lse0"].float()).abs().max().item())
    assert max_unif_diff < 1e-6, f"rb=0.0 drift vs cached args_lse0: {max_unif_diff}"

    tmp_p = RB_CACHE_PATH + f".tmp.{os.getpid()}"
    torch.save({"args_lse0_rb05": rb05, "n_train_repos": len(repo_arg_mass)}, tmp_p)
    os.replace(tmp_p, RB_CACHE_PATH)
    print(
        f"[rb-cache] Built {RB_CACHE_PATH} in {time.perf_counter() - t0:.2f}s | "
        f"train_repos={len(repo_arg_mass)} | lse={float(torch.logsumexp(rb05, 0)):.2e} | "
        f"rms_diff_vs_unif={float((rb05 - rb00).pow(2).mean().sqrt()):.4f}",
        flush=True,
    )


class NgramDepthSource(nn.Module):
    """Strictly `<eos>`-isolated unit-anchor `{2,3}`-gram hashed lexical depth source (`3D` params -> AdamW).

    At initialization (`ngram_proj == 0`), `u_ng == x0` identically (exact RMS `1.0` anchor, `0` noise), while
    `ngram_table != 0` ensures `ngram_proj` receives non-zero `BlockAttnRes` gradients on step 1.
    """

    def __init__(self, hidden: int, buckets: int = 2048, d_ng: int | None = None):
        super().__init__()
        self.hidden = int(hidden)
        self.buckets = int(buckets)  # bucket 0 reserved for `<doc_start>` lag-absent sentinel; `1..buckets` active
        self.d_ng = int(d_ng if d_ng is not None else max(16, hidden // 4))
        # Stored as 3D tensors so `ShardedInklingMuonH` routes them to `non_2d` (AdamW) instead of MuonH NS
        self.ngram_table = nn.Parameter(torch.zeros(self.buckets + 1, 2, self.d_ng))
        self.ngram_proj = nn.Parameter(torch.zeros(1, self.hidden, 2 * self.d_ng))

    def forward(self, ids: torch.Tensor, x0: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return x0
        ids_i64 = ids.to(torch.int64)
        s1_mask = same1.squeeze(-1) > 0.5
        s2_mask = same2.squeeze(-1) > 0.5

        prev1 = torch.zeros_like(ids_i64)
        prev2 = torch.zeros_like(ids_i64)
        if N > 1:
            prev1[1:] = torch.where(s1_mask, ids_i64[:-1], torch.zeros_like(ids_i64[:-1]))
        if N > 2:
            prev2[2:] = torch.where(s2_mask, ids_i64[:-2], torch.zeros_like(ids_i64[:-2]))

        B = self.buckets
        # Bijective odd-prime hashes modulo `B`, shifted to `1..B`; masked to `0` when lag crosses `<eos>` / `t=0`
        h2_raw = ((ids_i64 * 1315423911 + prev1 * 2654435761 + 374761393) & 0x7FFFFFFF) % B + 1
        h3_raw = ((ids_i64 * 1140071481 + prev1 * 2246822519 + prev2 * 3266489917 + 668265263) & 0x7FFFFFFF) % B + 1

        has1 = torch.zeros(N, dtype=torch.bool, device=ids.device)
        has2 = torch.zeros(N, dtype=torch.bool, device=ids.device)
        if N > 1:
            has1[1:] = s1_mask
        if N > 2:
            has2[2:] = s2_mask & s1_mask[1:]

        idx2 = torch.where(has1, h2_raw, torch.zeros_like(h2_raw))
        idx3 = torch.where(has2, h3_raw, torch.zeros_like(h3_raw))

        e2 = self.ngram_table[:, 0, :].index_select(0, idx2).float() * has1.float().unsqueeze(-1)
        e3 = self.ngram_table[:, 1, :].index_select(0, idx3).float() * has2.float().unsqueeze(-1)
        feat = torch.cat([e2, e3], dim=-1)
        delta = F.linear(feat, self.ngram_proj.squeeze(0).float())
        return (x0.float() + delta).to(x0.dtype)


class Exp08Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 3)) % full_every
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

        self.use_boundary_msar = bool(c.get("use_boundary_msar", True)) and self.is_block_boundary
        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        self.use_mlp_x0 = bool(c.get("use_mlp_x0", False))
        self.use_dct_rel = bool(c.get("use_dct_rel", False))
        self.dct_near = int(c.get("dct_near", 6))
        self.dct_nfreq = int(c.get("dct_nfreq", 8))
        has_ng0 = bool(c.get("use_hydra_ngram0", False))

        # Note: if `use_hydra_ngram0=True`, `normed_blocks` already has `[normed_ng0]` entering layer 0!
        if layer_idx > 0 or has_ng0:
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

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, x0_anchor: torch.Tensor, meta):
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

        rel_w = (
            projected_rel_proj(self.rel_proj.weight, self.rel_ext, self.window, self.is_sliding, self.dct_near, self.dct_nfreq)
            if self.use_dct_rel
            else self.rel_proj.weight
        )
        attn_out = fast_attn_ref(q, k, v, rel_states, rel_w, sinks, attn_docs, self.is_sliding)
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


def build_attn_cache(cu_seqlens: torch.Tensor, window: int, rel_ext: int):
    cu = cu_seqlens.tolist()
    docs = []
    for i in range(len(cu) - 1):
        s, e = cu[i], cu[i + 1]
        L = e - s
        if L <= 0:
            continue
        idx = torch.arange(L, device=cu_seqlens.device)
        dist = idx[:, None] - idx[None, :]
        g_idx = dist.clamp(0, rel_ext - 1)
        pos_oob = (dist < 0) | (dist >= rel_ext)
        inv_full = dist < 0
        inv_slide = (dist < 0) | (dist >= window)
        docs.append((s, e, L, g_idx, pos_oob, inv_slide, inv_full))
    return docs


def fast_attn_ref(q, k, v, rel_states, rel_proj_w, sinks, attn_docs, is_sliding: bool):
    N, H, D = q.shape
    KV = k.shape[1]
    scale = D ** -0.5
    rel_all = F.linear(rel_states.float(), rel_proj_w.float())
    out = torch.empty((N, H, D), dtype=torch.float32, device=q.device)
    g = H // KV
    for s, e, L, g_idx, pos_oob, inv_slide, inv_full in attn_docs:
        qs = q[s:e].float()
        ks = k[s:e].float()
        vs = v[s:e].float()
        if KV != H:
            ks = ks.repeat_interleave(g, dim=1)
            vs = vs.repeat_interleave(g, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        rl = rel_all[s:e].permute(1, 0, 2)
        pos_bias = rl.gather(-1, g_idx.unsqueeze(0).expand(H, L, L)).masked_fill(pos_oob, 0.0)
        inv = inv_slide if is_sliding else inv_full
        scores = (scores + pos_bias).masked_fill(inv, float("-inf"))
        s_col = sinks[s:e].float().permute(1, 0).unsqueeze(-1)
        probs = torch.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        out[s:e] = torch.einsum("hqk,khd->qhd", probs, vs)
    return out.to(q.dtype)


class Exp08Model(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(M.CONFIG)
        self.c.update(c)
        D = self.c["hidden"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_hydra_ngram0 = bool(self.c.get("use_hydra_ngram0", False))
        if self.use_hydra_ngram0:
            self.ngram0 = NgramDepthSource(D, buckets=int(self.c.get("ngram_buckets", 2048)))
        self.layers = nn.ModuleList([Exp08Block(self.c, i) for i in range(self.c["layers"])])
        self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=True)
        self.lm_head.bias.requires_grad_(False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)
        self.disp_mode = "pos_excess"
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
            for m in blk.modules():
                if isinstance(m, nn.Linear):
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

        # Initialize optional `ngram0` LAST so RNG sequence for all shared transformer weights stays bit-identical!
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
        attn_docs = build_attn_cache(cu_seqlens, self.c["sliding_window_size"], self.c["rel_extent"])
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, attn_docs)
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        hidden_states = M.rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        x0_anchor = hidden_states

        normed_blocks: list = []
        if self.use_hydra_ngram0:
            u_ng = self.ngram0(ids, x0_anchor, same1, same2)
            normed_blocks.append(M.unweighted_rms_norm_f32(u_ng, eps).to(act_dt))

        for blk in self.layers:
            hidden_states, nbr, nbr_msar = blk(hidden_states, normed_blocks, x0_anchor, meta)
            if nbr is not None:
                if nbr_msar is not None:
                    normed_blocks = [*normed_blocks, nbr, nbr_msar]
                else:
                    normed_blocks = [*normed_blocks, nbr]
        final_h = M._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return M.rms_norm_f32(final_h, self.norm, eps).to(out_dt)


@torch.no_grad()
def eval_bpb(model: Exp08Model, wins, total_bytes: float, eos_id: int):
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
    for i in range(len(wins)):
        sf, ids_np, sm_np = wins[i]
        ids_t = torch.from_numpy(ids_np)
        cu_loc, mx_loc = M.doc_boundaries(ids_t[None], eos_id=eos_id)
        h_cat = model.hidden(ids_t, cu_loc, int(mx_loc))
        T_w = len(ids_np)
        sm = torch.from_numpy(sm_np)
        h_sel = h_cat[sf - 1:T_w - 1][sm]
        t_sel = ids_t[sf:T_w][sm]
        if h_sel.shape[0] > 0:
            lg = F.linear(h_sel.float(), W, bf)
            b = float((F.cross_entropy(lg, t_sel, reduction="sum") / ln2).double().item())
        else:
            b = 0.0
        total_bits += b
        sess_bits.append(b)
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


BASE_18L = dict(
    hb_mode="unif",
    use_boundary_msar=True,
    sublayer_scale=True,
    layers=18,
    loop_start=3,
    loop_end=15,
    n_layers_per_attn_res_block=3,
    full_attn_offset=3,
    steps_override=75,
)

ARMS = [
    ("G0_exp07_ctrl", dict(BASE_18L)),
    ("G1_block6_off5", dict(BASE_18L, n_layers_per_attn_res_block=6, full_attn_offset=5, loop_start=6, loop_end=12)),
    ("G2_reposqrt_lse0", dict(BASE_18L, hb_mode="rb05")),
    ("G3_mlpx0_anchor", dict(BASE_18L, use_mlp_x0=True, mlp_x0_init=0.25)),
    ("G4_hydra_ngram0", dict(BASE_18L, use_hydra_ngram0=True, ngram_buckets=2048)),
    ("G5a_dct_eqstep", dict(BASE_18L, use_dct_rel=True, dct_near=6, dct_nfreq=8, steps_override=75)),
    ("G5b_dct_isotime", dict(BASE_18L, use_dct_rel=True, dct_near=6, dct_nfreq=8, steps_override=93)),
]


def run_worker(arm_idx: int, seed: int, out_path: str):
    torch.set_num_threads(4)
    data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    rb_data = torch.load(RB_CACHE_PATH, map_location="cpu", weights_only=False)
    arm_name, extra_cfg = ARMS[arm_idx]
    t0 = time.perf_counter()

    V = int(data["V"])
    eval_seq_len = int(data["seq_len"])
    train_seq_len = 128
    batch_size = 2
    steps = int(extra_cfg.get("steps_override", 75))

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
    model = Exp08Model(cfg)
    model.init_weights(seed)

    surf_rows = data["surf_rows"].long()
    model.surface_rows = surf_rows.clone()
    model.head_surface_rows = surf_rows.clone()
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    hb_mode = extra_cfg.get("hb_mode", "unif")
    if hb_mode == "rb05":
        model.lm_head.bias.data.copy_(rb_data["args_lse0_rb05"].float())
    elif hb_mode == "unif":
        model.lm_head.bias.data.copy_(data["args_lse0"].float())

    # Exact bit-parity assertion between `G0_exp07_ctrl` and shipped `/workspace/exp07/model.py` (`M.Inkling2Mini`)!
    if arm_name == "G0_exp07_ctrl":
        torch.manual_seed(seed)
        ref = M.Inkling2Mini(dict(cfg, head_bias=True, learn_head_bias=False))
        ref.init_weights(seed)
        ref.surface_rows = surf_rows.clone()
        ref.head_surface_rows = surf_rows.clone()
        ref.lm_head.bias.data.copy_(data["args_lse0"].float())
        LEX.zero_non_owner_(ref.embed.weight.data, ref.surface_rows)
        LEX.zero_non_owner_(ref.lm_head.weight.data, ref.head_surface_rows)
        x_chk = torch.randint(0, V - 20, (1, 64))
        cu_chk, mx_chk = M.doc_boundaries(x_chk, eos_id=cfg["eos_id"])
        d_ref = (model.hidden(x_chk.view(-1), cu_chk, mx_chk) - ref.hidden(x_chk.view(-1), cu_chk, mx_chk)).abs().max().item()
        assert d_ref < 1e-5, f"G0_exp07_ctrl parity drift vs shipped M.Inkling2Mini: {d_ref}"
        del ref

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

    batches = make_batches(data["toks"], data["cats"], data["offs"], train_seq_len, batch_size, steps, seed, cfg["eos_id"])
    bpb_step0, _ = eval_bpb(model, data["val_wins_36"][:6], data["val_arg_bytes_36"] * (6.0 / len(data["val_wins_36"])), cfg["eos_id"])

    peak_lr = 0.02 * 0.70
    peak_adam_lr = 0.008 * 0.70
    pema_start = 0.78
    pema_gamma = 1.94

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
            # Exact re-origined PEMA matching `exp07/train.py`!
            t_pema = max(1e-4, min(0.9999, (t_end - pema_start) / max(1e-4, 1.0 - pema_start)))
            opt.pema_update(t_pema, gamma=pema_gamma)

    train_dt = time.perf_counter() - t_train0
    opt.sync_fp32_to_model()
    bpb_raw, sess_raw = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="swa", alpha=1.0, live_adam_backup=None)
    bpb_swa, sess_swa = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])

    bak = opt.sync_avg_to_model(mode="pema", alpha=1.0, live_adam_backup=bak)
    bpb_pema, sess_pema = eval_bpb(model, data["val_wins_36"], data["val_arg_bytes_36"], cfg["eos_id"])
    seen_pema, _ = eval_bpb(model, data["seen_wins_18"], data["seen_arg_bytes_18"], cfg["eos_id"])

    # Causality, `<eos>`-isolation, and statelessness verification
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
        f"[done] {arm_name:20s} s={seed} | step0={res['bpb_step0']:.4f} raw={res['bpb_raw']:.5f} "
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

    build_reposqrt_cache()
    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    results = []
    pending = []
    for idx, (arm_name, _) in enumerate(ARMS):
        for seed in (101, 202):
            out_f = f"/tmp/sr07_exp08_{arm_name}_{seed}.json"
            if os.path.isfile(out_f):
                with open(out_f, "r", encoding="utf-8") as f:
                    results.append(json.load(f))
            else:
                pending.append((idx, arm_name, seed, out_f))

    for w0 in range(0, len(pending), 14):
        wave = pending[w0:w0 + 14]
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

    g0 = by_arm["G0_exp07_ctrl"]
    print("\n=== EXP08 WAVE-1 2-SEED UNSEEN-REPO <tool_args> BPB ABLATION ===", flush=True)
    summary = []
    for arm_name, _ in ARMS:
        r101, r202 = by_arm[arm_name][101], by_arm[arm_name][202]
        m_pema = 0.5 * (r101["bpb_pema"] + r202["bpb_pema"])
        m_swa = 0.5 * (r101["bpb_swa"] + r202["bpb_swa"])
        m_raw = 0.5 * (r101["bpb_raw"] + r202["bpb_raw"])
        m_gap = 0.5 * (r101["mem_gap"] + r202["mem_gap"])
        d_g0 = [r101["bpb_pema"] - g0[101]["bpb_pema"], r202["bpb_pema"] - g0[202]["bpb_pema"]]
        d_raw = [r101["bpb_raw"] - g0[101]["bpb_raw"], r202["bpb_raw"] - g0[202]["bpb_raw"]]
        wins_g0 = sum(1 for d in d_g0 if d < -1e-6)
        sess_deltas = [
            0.5 * ((a1 + a2) - (b1 + b2))
            for a1, a2, b1, b2 in zip(r101["sess_pema"], r202["sess_pema"], g0[101]["sess_pema"], g0[202]["sess_pema"])
        ]
        sess_wins = sum(1 for sd in sess_deltas if sd < -1e-6)
        row = dict(
            arm=arm_name,
            steps=r101["steps"],
            params=r101["params"],
            s101_pema=r101["bpb_pema"],
            s202_pema=r202["bpb_pema"],
            mean_pema=round(m_pema, 5),
            mean_swa=round(m_swa, 5),
            mean_raw=round(m_raw, 5),
            mean_mem_gap=round(m_gap, 5),
            d_vs_g0=[round(x, 5) for x in d_g0],
            mean_d_pema=round(float(np.mean(d_g0)), 5),
            mean_d_raw=round(float(np.mean(d_raw)), 5),
            wins_vs_g0=f"{wins_g0}/2",
            sess_wins_36=f"{sess_wins}/36",
        )
        summary.append(row)
        print(
            f"{arm_name:20s} | PEMA={row['mean_pema']:.5f} (101={r101['bpb_pema']:.5f}, 202={r202['bpb_pema']:.5f}) "
            f"| dPEMA={row['mean_d_pema']:+.5f} ({wins_g0}/2, sess {sess_wins}/36) | dRAW={row['mean_d_raw']:+.5f} | gap={m_gap:+.4f}",
            flush=True,
        )

    out_json = "/workspace/exp08_ablations/ablation_exp08_wave1.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": results, "wall_s": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"Saved -> {out_json} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
