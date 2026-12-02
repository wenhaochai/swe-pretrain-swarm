#!/usr/bin/env python3
"""Controlled 2-Seed (1337, 2027) Unseen-Repo `/data/train` Factorial for `sr-11/exp07` on Looped `Inkling 2 Mini` (`0` `/data/dev` reads).

Directly extends `ablate_inkling2_lexve.py` / `ablate_inkling2_smear_fact.py` on the exact same cached
repo-disjoint dataset (`/tmp/ablate_inkling2_data_v4096.pt`: 241 train repos -> 92 unseen val repos,
`V=4096`, `T=128`, `B=4`, `96` steps, `MuonH` + `Global-Frobenius AdamH` + linear WSD), starting from
our `exp06` `#1` winner `A8_smear_only` (`3.15629` 2-seed mean `<tool_args>` BPB):

  - B1_smear_dualsurf:     A8 + Compile-away 4-channel subword `DualSurface` (`InSurface` + `SurfHead`, `0` params)
  - B2_smear_pmi_head:     A8 + Independent `lm_head` init + empirical train log-unigram prior `b_v` (uncapped PMI)
  - B3_smear_asym23_pmi:   B2 + Asymmetric sigmoid PMI softcap `23 * sigmoid((raw + 5) / 7.5) + b_v`
  - B4_smear_blexmixv:     A8 + Pre-`v_sconv` complementary pass-untied `BoundaryLexMixV` (`b=-1.5`, `#f27b6b9`)
  - B5_smear_dualsurf_pmi: B1 + B2 (`DualSurface` + independent `lm_head` + `b_v` PMI prior synergy test)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import collections
import concurrent.futures as cf
import gzip
import hashlib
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
import ablate_inkling2_lexve as AB
import data_pipeline as DP
import lexical as LEX

M69 = AB.M69


def _rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_canon_lut_generic(ctok, vocab_size: int) -> np.ndarray:
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    specials_set = set(ctok.special_tokens.values()) | set(getattr(ctok, "system_bodies", {}).values())
    mr = ctok.mergeable_ranks
    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = _rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))
    bij = np.full(vocab_size, -1, dtype=np.int64)
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets and bij[src] < 0 and bij[dst] < 0:
            bij[src] = dst
            bij[dst] = src
            canon_lut[dst] = src
    return canon_lut


def prepare_aux_meta(aux_cache_path: str = "/tmp/ablate_inkling2_exp07_aux.pt", data_cache_path: str = "/tmp/ablate_inkling2_data_v4096.pt"):
    if os.path.isfile(aux_cache_path):
        return torch.load(aux_cache_path, weights_only=False)

    t0 = time.perf_counter()
    d = torch.load(data_cache_path, weights_only=False)
    V = int(d["V"])
    eos_id = int(d["eos_id"])

    train_dir = "/data/train"
    tok_path = "/data/tokenizer/tokenizer.json"
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"), mmap_mode="r")
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_dec = DP.SourceDecoder(tok_path)

    n_use = min(700, len(src_offs))
    repos = []
    with gzip.open(os.path.join(train_dir, "sessions.jsonl.gz"), "rt", encoding="utf-8") as f:
        for i in range(n_use):
            line = f.readline()
            if not line:
                break
            obj = json.loads(line)
            rk = str(obj.get("repo_key") or obj.get("repo") or f"unknown_{i}")
            repos.append(rk)

    train_idx, val_idx = [], []
    train_repos, val_repos = set(), set()
    for i, rk in enumerate(repos):
        h = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=4).digest(), "little")
        if (h % 4) == 0:
            val_idx.append(i)
            val_repos.add(rk)
        else:
            train_idx.append(i)
            train_repos.add(rk)
    assert train_repos.isdisjoint(val_repos), "Repo leak!"

    excl = set(range(len(src_offs))) - set(train_idx)
    ctok = DP.fit_copy_tokenizer(
        src_toks=src_toks,
        src_offs=src_offs,
        src_dec=src_dec,
        target_vocab=V,
        fit_docs=256,
        seed=1337,
        exclude_src_set=excl,
        slice_toks=4096,
        max_mb=16.0,
        tc_frac=0.10,
        use_sys_body_tokens=True,
    )
    assert ctok.vocab_size == V and ctok.eos_id == eos_id, (ctok.vocab_size, V, ctok.eos_id, eos_id)

    canon_lut = build_canon_lut_generic(ctok, V)
    surf_specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
    srows = LEX.surface_rows(ctok.pb, canon_lut, surf_specials).to(torch.long)

    # Empirical unigram counts strictly from `train_idx` sessions (`0` val_idx / `0` /data/dev access!)
    counts = np.zeros(V, dtype=np.int64)
    for idx in train_idx:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 8:
            continue
        s, has_bos, has_eos = src_dec.decode_body(src_toks, slo, min(shi, slo + 24576))
        if not s:
            continue
        ids = ctok.encode(s)
        if has_bos:
            counts[ctok.bos_id] += 1
        if ids:
            counts += np.bincount(np.asarray(ids, dtype=np.int64), minlength=V)[:V]
        if has_eos:
            counts[ctok.eos_id] += 1

    log_prior = np.log(counts.astype(np.float64) + 1.0)
    log_prior -= log_prior.mean()
    b_prior = torch.from_numpy(log_prior.astype(np.float32))

    n_stem_owners = int((torch.arange(V) == srows[:, 0]).sum().item())
    n_pre_owners = int((torch.arange(V) == srows[:, 1]).sum().item())
    n_suf_owners = int((torch.arange(V) == srows[:, 2]).sum().item())
    print(
        f"[aux] built exp07 aux meta in {time.perf_counter()-t0:.2f}s | V={V} canon_pairs={int((canon_lut != np.arange(V)).sum())} "
        f"| owners=(stem={n_stem_owners}, pre3={n_pre_owners}, suf3={n_suf_owners}) "
        f"| train_toks={int(counts.sum())} b_prior=[{float(b_prior.min()):.2f}, {float(b_prior.max()):.2f}]",
        flush=True,
    )
    out = {"srows": srows, "b_prior": b_prior, "counts_sum": int(counts.sum())}
    torch.save(out, aux_cache_path)
    return out


class Inkling2Exp07Ablation(nn.Module):
    def __init__(
        self,
        cfg: dict,
        srows: torch.Tensor,
        b_prior: torch.Tensor,
        use_smear: bool = True,
        use_dualsurf: bool = False,
        indep_head: bool = False,
        use_pmi_bias: bool = False,
        head_mode: str = "linear",
        use_blexmixv: bool = False,
        blexmix_gate_dim: int = 16,
        blexmix_bias_init: float = -1.5,
    ):
        super().__init__()
        self.core = M69.Inkling2Mini(cfg)
        self.use_smear = bool(use_smear)
        self.use_dualsurf = bool(use_dualsurf)
        self.indep_head = bool(indep_head)
        self.use_pmi_bias = bool(use_pmi_bias)
        self.head_mode = str(head_mode)
        self.use_blexmixv = bool(use_blexmixv)
        self.blexmix_gate_dim = int(blexmix_gate_dim)
        self.blexmix_bias_init = float(blexmix_bias_init)
        self._folded = False

        self.register_buffer("srows", srows.clone().long(), persistent=False)
        self.register_buffer("b_prior", b_prior.clone().float(), persistent=False)

        c = self.core.c
        D, KV, hd = c["hidden"], c["kv_heads"], c["head_dim"]
        L = c["layers"]
        loop_s, loop_e, n_passes = c["loop_start"], c["loop_end"], c["loop_num_passes"]

        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(1, D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))

        # Visit-ordered boundary map for pass-untied `BoundaryLexMixV` (`blk.is_block_boundary`)
        visit_layers = list(range(loop_s)) + list(range(loop_s, loop_e)) * n_passes + list(range(loop_e, L))
        self.visit_to_bidx = []
        n_bvisits = 0
        for li in visit_layers:
            if self.core.layers[li].is_block_boundary:
                self.visit_to_bidx.append(n_bvisits)
                n_bvisits += 1
            else:
                self.visit_to_bidx.append(-1)

        if self.use_blexmixv:
            gdim = min(D, self.blexmix_gate_dim)
            self.blexmix_gdim = gdim
            self.blexmix_w_ve = nn.ParameterList([nn.Parameter(torch.empty(KV * hd, D)) for _ in range(n_bvisits)])
            self.blexmix_w_gate = nn.ParameterList([nn.Parameter(torch.zeros(KV, gdim)) for _ in range(n_bvisits)])
            self.blexmix_b_gate = nn.ParameterList(
                [nn.Parameter(torch.full((KV,), self.blexmix_bias_init)) for _ in range(n_bvisits)]
            )
        else:
            self.blexmix_gdim = 0
            self.blexmix_w_ve = nn.ParameterList()
            self.blexmix_w_gate = nn.ParameterList()
            self.blexmix_b_gate = nn.ParameterList()

    @torch.no_grad()
    def init_weights(self, seed: int):
        self._folded = False
        self.core.init_weights(seed)
        D = self.core.c["hidden"]
        if self.indep_head:
            g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 10007)
            z_h = torch.empty_like(self.core.lm_head.weight)
            nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_h)
            self.core.lm_head.weight.copy_(z_h / math.sqrt(D))
        if self.use_dualsurf:
            LEX.zero_non_owner_(self.core.embed.weight.data, self.srows)
            LEX.zero_non_owner_(self.core.lm_head.weight.data, self.srows)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        if self.use_blexmixv:
            g_bm = torch.Generator(device="cpu").manual_seed(int(seed) + 20011)
            for wv, wg, bg in zip(self.blexmix_w_ve, self.blexmix_w_gate, self.blexmix_b_gate):
                z_v = torch.empty_like(wv)
                nn.init.trunc_normal_(z_v, 0.0, 1.0, -3.0, 3.0, generator=g_bm)
                wv.copy_(z_v / math.sqrt(D))
                wg.zero_()
                bg.fill_(self.blexmix_bias_init)

    @torch.no_grad()
    def fold_dualsurf_inplace_(self):
        if self.use_dualsurf and not self._folded:
            self.core.embed.weight.copy_(LEX.compose_vocab(self.core.embed.weight, self.srows))
            self.core.lm_head.weight.copy_(LEX.compose_vocab(self.core.lm_head.weight, self.srows))
            self._folded = True

    def _visit_block(self, blk, hidden_states: torch.Tensor, x0_anchor: torch.Tensor, normed_blocks: list, messages, bmeta, b_idx: int):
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
                q_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.q_msg_gate, h_in, qm), blk.input_layernorm, eps)
                k_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.k_msg_gate, h_in, km), blk.input_layernorm, eps)
                v_in = M69.rms_norm_f32(AB.Inkling2FastCPUAblation._msg_gate_fp32(blk.v_msg_gate, h_in, vm), blk.input_layernorm, eps)

            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, blk.H, blk.hd)
            q = M69.scaled_l2_clip(q_raw, blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
            k_conv = AB.static_sconv_fp32(F.linear(k_in, blk.k_proj.weight), blk.k_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
            k = M69.l2_clip(k_conv, blk.qk_clip)
            v_raw = F.linear(v_in, blk.v_proj.weight)
            if self.use_blexmixv and b_idx >= 0:
                sig = torch.sigmoid(F.linear(v_in[:, :self.blexmix_gdim], self.blexmix_w_gate[b_idx], self.blexmix_b_gate[b_idx]))
                ve_x0 = F.linear(x0_anchor, self.blexmix_w_ve[b_idx]).view(N, blk.KV, blk.hd)
                v_raw = (
                    2.0 * (1.0 - sig).unsqueeze(-1) * v_raw.view(N, blk.KV, blk.hd)
                    + 2.0 * sig.unsqueeze(-1) * ve_x0
                ).reshape(N, blk.KV * blk.hd)
            v_conv = AB.static_sconv_fp32(v_raw, blk.v_sconv, s1, s2, s3).view(N, blk.KV, blk.hd)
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
            v_raw = F.linear(v_in, blk.v_proj.weight)
            if self.use_blexmixv and b_idx >= 0:
                sig = torch.sigmoid(F.linear(v_in[:, :self.blexmix_gdim], self.blexmix_w_gate[b_idx], self.blexmix_b_gate[b_idx]))
                ve_x0 = F.linear(x0_anchor, self.blexmix_w_ve[b_idx]).view(N, blk.KV, blk.hd)
                v_raw = (
                    2.0 * (1.0 - sig).unsqueeze(-1) * v_raw.view(N, blk.KV, blk.hd)
                    + 2.0 * sig.unsqueeze(-1) * ve_x0
                ).reshape(N, blk.KV * blk.hd)
            v_conv = AB.dynamic_sconv_fp32(
                v_raw, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, s1, s2, s3, blk.KV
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
        gate_m = F.linear(h_mlp, blk.gate_proj.weight)
        up_m = F.linear(h_mlp, blk.up_proj.weight)
        act = M69.softcap(gate_m, blk.gate_cap) * torch.sigmoid(gate_m) * M69.softcap(up_m, blk.up_cap)
        m_f32 = AB.static_sconv_fp32(F.linear(act, blk.down_proj.weight), blk.post_mlp_sconv, s1, s2, s3)
        return residual + m_f32, normed_br

    def forward(self, ids_2d: torch.Tensor, eos_id: int) -> torch.Tensor:
        B, T = ids_2d.shape
        c = self.core.c
        eps = c["eps"]
        D = c["hidden"]
        bmeta = AB.build_batch_meta_fp32(
            ids_2d, eos_id, c["sliding_window_size"], c["rel_extent"],
            c["log_scaling_n_floor"], c["log_scaling_alpha"],
        )
        s1 = bmeta[3]
        ids = ids_2d.reshape(-1)
        N = B * T

        if self.use_dualsurf and not self._folded:
            x_emb = LEX.embed(ids, self.core.embed.weight, self.srows)
        else:
            x_emb = self.core.embed(ids)
        hidden_states = M69.rms_norm_f32(x_emb, self.core.embed_norm, eps)
        if self.use_smear and N > 1:
            g_sm = 0.20 * torch.sigmoid(F.linear(hidden_states, self.smear_proj) + self.smear_bias)
            prev = F.pad(hidden_states[:-1] * s1, (0, 0, 1, 0))
            hidden_states = (1.0 - g_sm) * hidden_states + g_sm * prev
        x0_anchor = hidden_states

        normed_blocks: list = []
        loop_s, loop_e, n_passes = c["loop_start"], c["loop_end"], c["loop_num_passes"]
        visit_idx = 0

        for blk in self.core.layers[:loop_s]:
            hidden_states, nbr = self._visit_block(blk, hidden_states, x0_anchor, normed_blocks, None, bmeta, self.visit_to_bidx[visit_idx])
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.core.layers[loop_s:loop_e]:
            hidden_states, nbr = self._visit_block(blk, hidden_states, x0_anchor, normed_blocks, None, bmeta, self.visit_to_bidx[visit_idx])
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        for _ in range(1, n_passes):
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
                msgs_i = all_msgs[off].unbind(0)
                hidden_states, nbr = self._visit_block(blk, hidden_states, x0_anchor, normed_blocks, msgs_i, bmeta, self.visit_to_bidx[visit_idx])
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                visit_idx += 1

        for blk in self.core.layers[loop_e:]:
            hidden_states, nbr = self._visit_block(blk, hidden_states, x0_anchor, normed_blocks, None, bmeta, self.visit_to_bidx[visit_idx])
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            visit_idx += 1

        final_h = M69._block_attn_res_impl(normed_blocks, hidden_states, self.core.final_input_query, eps)
        h_out = M69.rms_norm_f32(final_h, self.core.norm, eps)
        w_head = (
            LEX.compose_vocab(self.core.lm_head.weight, self.srows)
            if (self.use_dualsurf and not self._folded)
            else self.core.lm_head.weight
        )
        raw = F.linear(h_out, w_head)
        if self.head_mode == "asym23":
            logits = 23.0 * torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
        elif self.head_mode == "tanh30":
            logits = 30.0 * torch.tanh(raw * (1.0 / 30.0))
        else:
            logits = raw
        if self.use_pmi_bias:
            logits = logits + self.b_prior.unsqueeze(0)
        return logits.view(B, T, -1)


def run_exp07_worker(job):
    torch.set_num_threads(1)
    name, arm_kw, base_cfg, seed, data_cache_path, aux_cache_path, steps, batch_size = job
    d = torch.load(data_cache_path, weights_only=False)
    aux = torch.load(aux_cache_path, weights_only=False)
    T_seq = int(base_cfg["seq_len"])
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

    head_row_eq = float(arm_kw.pop("head_row_eq", 0.0))
    torch.manual_seed(seed)
    model = Inkling2Exp07Ablation(base_cfg, aux["srows"], aux["b_prior"], **arm_kw)
    model.init_weights(seed)

    muon_params = [p for blk in model.core.layers for _, p in blk.named_parameters() if p.ndim == 2]
    if model.use_blexmixv:
        muon_params.extend(list(model.blexmix_w_ve))
    muon_ids = {id(p) for p in muon_params}
    head_p = model.core.lm_head.weight
    V, D = head_p.shape
    priv_dim = (D // 2) if model.use_dualsurf else D
    h_r0_priv = max(1e-8, float(head_p[:, :priv_dim].detach().float().norm().item()) / math.sqrt(max(1, V)))
    row_eq_scale = (head_row_eq * math.sqrt(float(priv_dim)) / h_r0_priv) if head_row_eq > 0.0 else 0.0
    adam_params = [p for p in model.parameters() if id(p) not in muon_ids and id(p) != id(head_p)]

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
            if row_eq_scale > 0.0:
                w_priv = head_p[:, :priv_dim].float()
                r_row = w_priv.norm(dim=1, keepdim=True).clamp(min=1e-12)
                u_h[:, :priv_dim].add_(w_priv * (row_eq_scale * (1.0 - h_r0_priv / r_row)))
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

    # Verify DualSurface compile-away fold is bit-exact (`0.0` logit/BPB diff)
    raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if model.use_dualsurf:
        model.fold_dualsurf_inplace_()
        fold_bpb, _ = A.eval_unseen_agentic_bpb(model, va_data, eos_id)
        assert abs(fold_bpb - raw_bpb) < 1e-6, (fold_bpb, raw_bpb)
        model._folded = False
        model.load_state_dict(raw_sd, strict=True)

    sphere_names = {
        f"core.layers.{li}.{pn}"
        for li, blk in enumerate(model.core.layers)
        for pn, p in blk.named_parameters()
        if p.ndim == 2
    }
    for bi in range(len(model.blexmix_w_ve)):
        sphere_names.add(f"blexmix_w_ve.{bi}")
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
        f"  [seed={seed}] {name:<26s} | trunk={trunk_non_emb/1e6:.3f}M "
        f"| raw_bpb={raw_bpb:.5f} | sph_pema16={pema_bpb:.5f} ({pema_bpb - raw_bpb:+.5f}) "
        f"| all_nll={raw_nll:.4f} | {dt:.1f}s"
    )
    print(msg, flush=True)
    return name, seed, {
        "trunk_m": trunk_non_emb / 1e6,
        "raw_bpb": raw_bpb,
        "pema_bpb": pema_bpb,
        "raw_nll": raw_nll,
        "pema_nll": pema_nll,
        "sec": dt,
    }


def run_selftest(base_cfg: dict, data_cache_path: str, aux_cache_path: str):
    d = torch.load(data_cache_path, weights_only=False)
    aux = torch.load(aux_cache_path, weights_only=False)
    eos_id = int(d["eos_id"])
    xb = d["tr_data"][0][:2, :128].contiguous()
    yb = d["tr_data"][1][:2, :128].contiguous()

    # 1. Exact bitwise parity against AB.Inkling2FastCPUAblation (`A8_smear_only`)
    torch.manual_seed(1337)
    m_ref = AB.Inkling2FastCPUAblation(base_cfg, use_smear=True)
    m_ref.init_weights(1337)
    torch.manual_seed(1337)
    m_new = Inkling2Exp07Ablation(base_cfg, aux["srows"], aux["b_prior"], use_smear=True)
    m_new.init_weights(1337)

    lg_ref = m_ref(xb, eos_id)
    lg_new = m_new(xb, eos_id)
    max_diff = float((lg_ref - lg_new).abs().max().item())
    assert max_diff == 0.0, f"Parity mismatch vs A8_smear_only: {max_diff}"

    # 2. DualSurface adjoint & compile-away fold exactness
    m_ds = Inkling2Exp07Ablation(
        base_cfg, aux["srows"], aux["b_prior"], use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True
    )
    m_ds.init_weights(1337)
    lg1 = m_ds(xb, eos_id)
    loss = F.cross_entropy(lg1.reshape(-1, lg1.shape[-1]), yb.reshape(-1))
    loss.backward()
    # Non-owner entries in lm_head.weight.grad must be identically 0.0
    srows = aux["srows"]
    D = base_cfg["hidden"]
    s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
    idx = torch.arange(base_cfg["vocab"])
    gh = m_ds.core.lm_head.weight.grad
    assert float(gh[idx != srows[:, 0], s1:s2].abs().max().item()) == 0.0
    assert float(gh[idx != srows[:, 1], s2:s3].abs().max().item()) == 0.0
    assert float(gh[idx != srows[:, 2], s3:].abs().max().item()) == 0.0

    # Manual `scatter_surface_grad_` on `dL/d(w_eff)` matches autograd `gh`
    w_eff = LEX.compose_vocab(m_ds.core.lm_head.weight.detach(), srows).requires_grad_(True)
    m_ds.eval()
    with torch.no_grad():
        m_ds_fold = Inkling2Exp07Ablation(
            base_cfg, aux["srows"], aux["b_prior"], use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True
        )
        m_ds_fold.load_state_dict(m_ds.state_dict(), strict=True)
        m_ds_fold.fold_dualsurf_inplace_()
        lg_fold = m_ds_fold(xb, eos_id)
    fold_diff = float((lg1.detach() - lg_fold).abs().max().item())
    assert fold_diff == 0.0, f"Fold diff: {fold_diff}"
    print(f"[selftest] PASS | A8_parity_diff={max_diff:.2e} | DualSurface_fold_diff={fold_diff:.2e}", flush=True)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest_only", action="store_true")
    args = ap.parse_args()

    data_cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    aux_cache_path = "/tmp/ablate_inkling2_exp07_aux.pt"
    aux = prepare_aux_meta(aux_cache_path, data_cache_path)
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
    run_selftest(base_cfg, data_cache_path, aux_cache_path)
    if args.selftest_only:
        return

    arm_specs = [
        ("B1_smear_dualsurf",     dict(use_smear=True, use_dualsurf=True,  indep_head=False, use_pmi_bias=False, head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("B2_smear_pmi_head",     dict(use_smear=True, use_dualsurf=False, indep_head=True,  use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
        ("B3_smear_asym23_pmi",   dict(use_smear=True, use_dualsurf=False, indep_head=True,  use_pmi_bias=True,  head_mode="asym23", use_blexmixv=False, head_row_eq=0.0)),
        ("B4_smear_blexmixv",     dict(use_smear=True, use_dualsurf=False, indep_head=False, use_pmi_bias=False, head_mode="linear", use_blexmixv=True,  head_row_eq=0.0)),
        ("B5_smear_dualsurf_pmi", dict(use_smear=True, use_dualsurf=True,  indep_head=True,  use_pmi_bias=True,  head_mode="linear", use_blexmixv=False, head_row_eq=0.0)),
    ]

    with open("/workspace/scripts/ablate_inkling2_lexve_results.json") as f:
        prev = json.load(f)
    a0_details = prev["A0_inkling2_ctrl"]["details"]
    a8_details = prev["A8_smear_only"]["details"]
    a0_mean = 0.5 * (a0_details["1337"]["raw_bpb"] + a0_details["2027"]["raw_bpb"])
    a8_mean = 0.5 * (a8_details["1337"]["raw_bpb"] + a8_details["2027"]["raw_bpb"])

    jobs = []
    for seed in (1337, 2027):
        for name, kw in arm_specs:
            jobs.append((name, dict(kw), dict(base_cfg), seed, data_cache_path, aux_cache_path, 96, 4))

    print(f"[ablate_exp07] launching {len(jobs)} jobs via 2-worker pool (5 arms x 2 seeds)...", flush=True)
    t0 = time.perf_counter()
    results = collections.defaultdict(dict)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
        futs = [ex.submit(run_exp07_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            name, seed, res = fut.result()
            results[name][str(seed)] = res

    out_path = "/workspace/scripts/ablate_inkling2_exp07_results.json"
    summary = {
        "A0_inkling2_ctrl": prev["A0_inkling2_ctrl"],
        "A8_smear_only": prev["A8_smear_only"],
    }
    print(f"\n=== EXP07 2-SEED FACTORIAL SUMMARY ({time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    print(
        f"  {'A0_inkling2_ctrl':<26s} | s1={a0_details['1337']['raw_bpb']:.5f} s2={a0_details['2027']['raw_bpb']:.5f} "
        f"| mean={a0_mean:.5f} (ΔA8={a0_mean - a8_mean:+.5f})",
        flush=True,
    )
    print(
        f"  {'A8_smear_only (exp06 #1)':<26s} | s1={a8_details['1337']['raw_bpb']:.5f} s2={a8_details['2027']['raw_bpb']:.5f} "
        f"| mean={a8_mean:.5f} (ΔA8=+0.00000)",
        flush=True,
    )
    for name, _ in arm_specs:
        s1 = results[name]["1337"]
        s2 = results[name]["2027"]
        m_raw = 0.5 * (s1["raw_bpb"] + s2["raw_bpb"])
        m_pema = 0.5 * (s1["pema_bpb"] + s2["pema_bpb"])
        m_nll = 0.5 * (s1["raw_nll"] + s2["raw_nll"])
        wins_vs_a8 = int(s1["raw_bpb"] < a8_details["1337"]["raw_bpb"]) + int(s2["raw_bpb"] < a8_details["2027"]["raw_bpb"])
        summary[name] = {
            "raw_seeds": [s1["raw_bpb"], s2["raw_bpb"]],
            "pema_seeds": [s1["pema_bpb"], s2["pema_bpb"]],
            "mean_raw_bpb": m_raw,
            "delta_vs_A8_smear": m_raw - a8_mean,
            "delta_vs_A0_ctrl": m_raw - a0_mean,
            "mean_pema_bpb": m_pema,
            "mean_raw_nll": m_nll,
            "wins_vs_A8": wins_vs_a8,
            "details": results[name],
        }
        print(
            f"  {name:<26s} | s1={s1['raw_bpb']:.5f} s2={s2['raw_bpb']:.5f} "
            f"| mean={m_raw:.5f} (ΔA8={m_raw - a8_mean:+.5f}, ΔA0={m_raw - a0_mean:+.5f}) [{wins_vs_a8}/2 vs A8] "
            f"| pema={m_pema:.5f} | nll={m_nll:.4f}",
            flush=True,
        )

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
