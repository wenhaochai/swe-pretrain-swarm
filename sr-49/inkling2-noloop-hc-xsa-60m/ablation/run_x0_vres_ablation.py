#!/usr/bin/env python3
"""Paired 2-seed, 8-arm repository-disjoint /data/train ablation on faithful Inkling 2 Mini (#f2f2c72).

Strictly train-only (/data/train/sessions.jsonl.gz; ZERO /data/dev reads).
Evaluates both:
  1. Seen-repo held-out windows <tool_args> BPB (memorization + in-repo transfer)
  2. Unseen-repo held-out trajectories <tool_args> BPB (0% repository overlap — judge proxy)
  3. Memorization gap = unseen_bpb - seen_bpb
  4. Causal + stateless verification (max_diff == 0.0) and DualSurface fold_diff == 0.0
"""
import copy
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter, defaultdict

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/opt/start/arch/inkling_2_mini")
import model as IM  # noqa: E402
from train import MuonH, lr_factor  # noqa: E402


# Pure-FP32 CPU overrides for IM.dynamic_sconv, IM.message_attn_res_all, IM._MSG_GATE
# (Ice Lake Xeon 8380 has AVX-512 FP32 SGEMM and no AMX-BF16, making FP32 6.3x faster with 0 BF16 rounding noise)
def _cpu_dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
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


def _cpu_message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps):
    p_norm = IM.unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _cpu_msg_gate_fn(h, m, w_down, w_forget, w_msg, eps):
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.float())
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


IM.dynamic_sconv = _cpu_dynamic_sconv
IM.message_attn_res_all = _cpu_message_attn_res_all
IM._MSG_GATE = _cpu_msg_gate_fn

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def find_tool_arg_byte_mask(raw_bytes: bytes) -> np.ndarray:
    """Boolean mask [len(raw_bytes)] marking exact official nanotb tool_args JSON bytes (ARGS_B group 1)."""
    mask = np.zeros(len(raw_bytes), dtype=np.bool_)
    for m in _ARGS_B.finditer(raw_bytes):
        a, b = m.span(1)
        mask[a:b] = True
    return mask


from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class FastByteBPE:
    """Lossless Rust ByteLevel BPE fitted strictly on seen-repo train bytes (0 unseen/dev leakage)."""

    def __init__(self, tok: Tokenizer, pieces: list[bytes], bos_id: int, eos_id: int):
        self.tok = tok
        self.pieces = pieces
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.vocab_size = tok.get_vocab_size()

    @classmethod
    def fit(cls, texts: list[bytes], target_vocab: int = 4096) -> "FastByteBPE":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=2,
            special_tokens=["<bos>", "<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        str_texts = [t.decode("utf-8", errors="replace") for t in texts]
        tok.train_from_iterator(str_texts, trainer=trainer)
        bos_id = tok.token_to_id("<bos>")
        eos_id = tok.token_to_id("<eos>")
        V = tok.get_vocab_size()
        pieces = []
        for i in range(V):
            if i in (bos_id, eos_id):
                pieces.append(b"")
            else:
                pieces.append(tok.decode([i], skip_special_tokens=False).encode("utf-8", errors="replace"))
        return cls(tok, pieces, bos_id, eos_id)

    def encode_with_spans(self, raw: bytes) -> tuple[np.ndarray, np.ndarray]:
        txt = raw.decode("utf-8", errors="replace")
        raw_clean = txt.encode("utf-8")
        # Map character indices to UTF-8 byte indices
        if len(txt) == len(raw_clean):
            enc = self.tok.encode(txt, add_special_tokens=False)
            offs = np.asarray(enc.offsets, dtype=np.int32) if enc.offsets else np.zeros((0, 2), dtype=np.int32)
        else:
            char2byte = np.zeros(len(txt) + 1, dtype=np.int32)
            bpos = 0
            for ci, ch in enumerate(txt):
                bpos += len(ch.encode("utf-8"))
                char2byte[ci + 1] = bpos
            enc = self.tok.encode(txt, add_special_tokens=False)
            if enc.offsets:
                co = np.asarray(enc.offsets, dtype=np.int32)
                offs = np.stack([char2byte[co[:, 0]], char2byte[co[:, 1]]], axis=1)
            else:
                offs = np.zeros((0, 2), dtype=np.int32)
        arr = np.asarray(enc.ids, dtype=np.int64)
        ids = np.empty(len(arr) + 2, dtype=np.int64)
        spans = np.zeros((len(arr) + 2, 2), dtype=np.int32)
        ids[0] = self.bos_id
        ids[1:-1] = arr
        ids[-1] = self.eos_id
        if len(arr) > 0:
            spans[1:-1] = np.clip(offs, 0, len(raw))
        return ids, spans


def build_surface_rows(pieces_with_specials: list[bytes], specials: set[int]) -> torch.Tensor:
    V = len(pieces_with_specials)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dicts = [{}, {}, {}]
    for i, raw in enumerate(pieces_with_specials):
        if not raw or i in specials:
            continue
        norm = raw.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            num = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, num[:3]), (2, num[-3:]))
        else:
            keys = ((0, raw), (1, raw), (2, raw))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    return torch.cat(
        (
            weight[:, :s1],
            weight[:, s1:s2].index_select(0, r[:, 0]),
            weight[:, s2:s3].index_select(0, r[:, 1]),
            weight[:, s3:].index_select(0, r[:, 2]),
        ),
        dim=-1,
    )


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != r[:, 0], s1:s2] = 0.0
    weight[idx != r[:, 1], s2:s3] = 0.0
    weight[idx != r[:, 2], s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = gW.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=gW.device)
    tmp = torch.empty((gW.shape[0], s2 - s1), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


def inkling_attn_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start_flat: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    T_win: int,
) -> torch.Tensor:
    """Bit-identical (max_diff == 0.0) O(B * T^2) reshaping of IM.inkling_attn_ref when packed windows have length T_win."""
    N, H, hd = q.shape
    if N == 0 or N % T_win != 0:
        raise ValueError(f"Expected N divisible by T_win={T_win}, got N={N}")
    B = N // T_win
    T = T_win
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits = F.linear(rel_states.float(), rel_proj_w.float()).view(B, T, H, rel_ext).permute(0, 2, 1, 3)
    qs = q.float().view(B, T, H, hd).permute(0, 2, 1, 3)
    ks = k.float().view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 3, 1)
    vs = v.float().view(B, T, KV, hd).repeat_interleave(rep, dim=2).permute(0, 2, 1, 3)
    scores = torch.matmul(qs, ks) * scale
    idx_t = torch.arange(T, device=q.device, dtype=torch.long)
    dist = idx_t[:, None] - idx_t[None, :]
    g_idx = dist.clamp(0, rel_ext - 1).view(1, 1, T, T).expand(B, H, T, T)
    pos_bias = rel_logits.gather(-1, g_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    # Exact document start relative to each window's start offset b * T
    win_base = (torch.arange(B, device=q.device, dtype=torch.int32) * T)[:, None]
    local_doc_start = doc_start_flat.view(B, T) - win_base
    invalid = (dist[None, :, :] < 0) | (idx_t[None, None, :].to(torch.int32) < local_doc_start[:, :, None])
    if is_sliding:
        invalid = invalid | (dist[None, :, :] >= window)
    scores = scores.masked_fill(invalid.unsqueeze(1), float("-inf"))
    s_col = sinks.float().view(B, T, H).permute(0, 2, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probs, vs).permute(0, 2, 1, 3).reshape(N, H, hd).to(q.dtype)


class Inkling2AblationModel(IM.Inkling2Mini):
    """Faithful Inkling 2 Mini (3 + 6x3 + 3 = 24 visits, 5:1 SWA:Full, RelLag, AttnRes, MessageGate)
    extended with strictly isolated single-factor switches for #f2f2c72.
    """

    def __init__(self, c: dict, surface_rows_t: torch.Tensor | None = None):
        super().__init__(c)
        self.vres_mode = c.get("vres_mode", "none")  # none | exit4_zero | exit4_ingate | all11_zero | all11_ingate | sparse_ve
        self.use_dualsurf = bool(c.get("use_dualsurf", False))
        if surface_rows_t is not None:
            self.register_buffer("surface_rows_buf", surface_rows_t, persistent=False)
        else:
            self.surface_rows_buf = None

        D = self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        d_g = min(D, int(c.get("ve_gate_dim", 32)))
        self.ve_gate_dim = d_g
        n_passes = self.c["loop_num_passes"]

        if self.vres_mode in ("exit4_zero", "exit4_ingate"):
            active_layers = {2, 5, 8, 11}
        elif self.vres_mode in ("all11_zero", "all11_ingate", "sparse_ve"):
            active_layers = set(range(1, self.c["layers"]))
        else:
            active_layers = set()

        for i, blk in enumerate(self.layers):
            blk.has_vres = i in active_layers
            blk.vres_mode = self.vres_mode
            blk.ve_gate_dim = d_g
            n_p = n_passes if blk.is_loop_layer else 1
            if not blk.has_vres:
                continue
            if self.vres_mode == "sparse_ve":
                # 3D [V, 1, KV*hd] so MuonH routes it to Adam (matching sr-02/exp05 unconstrained per-token Adam VE)
                blk.sparse_ve = nn.Parameter(torch.zeros(self.c["vocab"], 1, KV * hd))
                blk.ve_alpha = nn.Parameter(torch.zeros(n_p, KV, 1))
            else:
                # 2D [KV*hd, D] in model.layers -> automatically routed to MuonH norm_preserving sphere!
                blk.ve_proj = nn.Linear(D, KV * hd, bias=False)
                if "ingate" in self.vres_mode:
                    # 3D [n_p, KV, d_g] -> routed to Adam (zero-init safe!)
                    blk.ve_gate = nn.Parameter(torch.zeros(n_p, KV, d_g))
                else:
                    # 3D [n_p, KV, 1] -> routed to Adam (zero-init exact 0.0 Step-0 diff!)
                    blk.ve_alpha = nn.Parameter(torch.zeros(n_p, KV, 1))

    @torch.no_grad()
    def init_weights(self, seed: int):
        super().init_weights(seed)
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 7919)
        for blk in self.layers:
            if not getattr(blk, "has_vres", False):
                continue
            if blk.vres_mode == "sparse_ve":
                nn.init.trunc_normal_(blk.sparse_ve, 0.0, 1.0 / math.sqrt(self.c["hidden"]), -3.0, 3.0, generator=g)
                blk.ve_alpha.fill_(0.25)
            else:
                # Note: super().init_weights already initialized blk.ve_proj.weight with trunc_normal / sqrt(D)
                if "ingate" in blk.vres_mode:
                    blk.ve_gate.zero_()
                else:
                    blk.ve_alpha.zero_()
        if self.use_dualsurf and self.surface_rows_buf is not None:
            zero_non_owner_(self.embed.weight, self.surface_rows_buf)
            zero_non_owner_(self.lm_head.weight, self.surface_rows_buf)

    def _run_block_visit(self, blk, hidden_states, normed_blocks, messages, meta, v0_l, pass_idx: int):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        N = hidden_states.shape[0]
        H, KV, hd, d_rel = blk.H, blk.KV, blk.hd, blk.d_rel

        if blk.is_sliding:
            h_in = hidden_states if blk.attn_res_query is None else IM._BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if messages is None:
                q_in = k_in = v_in = IM.rms_norm_f32(h_in, blk.input_layernorm, blk.eps)
            else:
                qm, km, vm, mm = messages
                q_in = IM.rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps)
                k_in = IM.rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps)
                v_in = IM.rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps)

            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, H, hd)
            q = IM.scaled_l2_clip(q_raw, blk.q_scale.view(H, hd), blk.qk_clip)
            k_raw = F.linear(k_in, blk.k_proj.weight)
            k_conv = IM.static_sconv(k_raw, blk.k_sconv, same1, same2, same3).view(N, KV, hd)
            k = IM.l2_clip(k_conv, blk.qk_clip)

            v_raw = F.linear(v_in, blk.v_proj.weight)
            v_conv = IM.static_sconv(v_raw, blk.v_sconv, same1, same2, same3).view(N, KV, hd)
            if v0_l is not None:
                if "ingate" in blk.vres_mode:
                    g_logit = F.linear(v_in[:, :blk.ve_gate_dim], blk.ve_gate[pass_idx])
                    gate = torch.sigmoid(g_logit - 1.0).unsqueeze(-1)  # init sigmoid(-1.0) = 0.2689
                    v_pre = v_conv + gate * v0_l
                else:
                    v_pre = v_conv + blk.ve_alpha[pass_idx] * v0_l
                v = IM.unweighted_rms_norm_f32(v_pre, blk.eps)
            else:
                v = IM.unweighted_rms_norm_f32(v_conv, blk.eps)

            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, H, d_rel)
            rel_states = IM.scaled_l2_clip(rel_raw, blk.rel_scale.view(H, d_rel), blk.rel_clip)
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = IM._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = IM.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps)
            k_in = IM.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps)
            v_in = IM.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps)

            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight).view(N, H, hd)
            q = IM.scaled_l2_clip(q_raw, blk.q_scale.view(H, hd), blk.qk_clip) * ls
            k_raw = F.linear(k_in, blk.k_proj.weight)
            k_conv = IM.dynamic_sconv(
                k_raw, k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            k = IM.l2_clip(k_conv, blk.qk_clip)

            v_raw = F.linear(v_in, blk.v_proj.weight)
            v_conv = IM.dynamic_sconv(
                v_raw, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, KV
            ).view(N, KV, hd)
            if v0_l is not None:
                if "ingate" in blk.vres_mode:
                    g_logit = F.linear(v_in[:, :blk.ve_gate_dim], blk.ve_gate[pass_idx])
                    gate = torch.sigmoid(g_logit - 1.0).unsqueeze(-1)
                    v_pre = v_conv + gate * v0_l
                else:
                    v_pre = v_conv + blk.ve_alpha[pass_idx] * v0_l
                v = IM.unweighted_rms_norm_f32(v_pre, blk.eps)
            else:
                v = IM.unweighted_rms_norm_f32(v_conv, blk.eps)

            sinks = F.linear(q_in, blk.sink_proj.weight)
            rel_raw = F.linear(q_in, blk.rel_linear.weight).view(N, H, d_rel)
            rel_states = IM.scaled_l2_clip(rel_raw, blk.rel_scale.view(H, d_rel), blk.rel_clip) * ls

        attn_out = inkling_attn_batched(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, blk.is_sliding, blk.window, blk.rel_ext, self.c["seq_len"],
        )
        gate_o = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight))
        proj_o = F.linear(attn_out.reshape(N, -1) * gate_o, blk.o_proj.weight)
        a_f32 = IM.static_sconv(proj_o, blk.post_attn_sconv, same1, same2, same3)
        if blk.is_block_boundary:
            normed_br = IM.unweighted_rms_norm_f32(hidden_states, blk.eps)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = hidden_states + a_f32

        m_in = IM._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if messages is not None:
            m_in = blk.mlp_msg_gate(m_in, messages[3])
        h_mlp = IM.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps)
        g_mlp = F.linear(h_mlp, blk.gate_proj.weight)
        u_mlp = F.linear(h_mlp, blk.up_proj.weight)
        act_mlp = IM.softcap(g_mlp, blk.gate_cap) * torch.sigmoid(g_mlp) * IM.softcap(u_mlp, blk.up_cap)
        m_f32 = IM.static_sconv(F.linear(act_mlp, blk.down_proj.weight), blk.post_mlp_sconv, same1, same2, same3)
        return residual + m_f32, normed_br

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = IM.build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.use_dualsurf and self.surface_rows_buf is not None:
            emb_w = compose_vocab(self.embed.weight, self.surface_rows_buf)
            x_emb = F.embedding(ids, emb_w)
        else:
            x_emb = self.embed(ids)

        hidden_states = IM.rms_norm_f32(x_emb, self.embed_norm, eps)
        x0 = hidden_states

        # Pass-cached v0_l computed ONCE per physical layer outside the 3-pass loop!
        v0_cache = []
        for blk in self.layers:
            if not getattr(blk, "has_vres", False):
                v0_cache.append(None)
            elif blk.vres_mode == "sparse_ve":
                v0_cache.append(
                    (blk.sparse_ve.squeeze(1).index_select(0, ids) * math.sqrt(self.c["hidden"])).view(
                        n_toks, blk.KV, blk.hd
                    )
                )
            else:
                v0_cache.append(
                    F.linear(x0, blk.ve_proj.weight).view(n_toks, blk.KV, blk.hd)
                )

        normed_blocks: list = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for i in range(0, loop_start):
            blk = self.layers[i]
            new_h, nbr = self._run_block_visit(blk, hidden_states, normed_blocks, None, meta, v0_cache[i], 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for i in range(loop_start, loop_end):
            blk = self.layers[i]
            new_h, nbr = self._run_block_visit(blk, hidden_states, normed_blocks, None, meta, v0_cache[i], 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = IM.message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps).float()
            for li, i in enumerate(range(loop_start, loop_end)):
                blk = self.layers[i]
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = self._run_block_visit(blk, hidden_states, normed_blocks, msgs_i, meta, v0_cache[i], p)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for i in range(loop_end, self.c["layers"]):
            blk = self.layers[i]
            new_h, nbr = self._run_block_visit(blk, hidden_states, normed_blocks, None, meta, v0_cache[i], 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = IM._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return IM.rms_norm_f32(final_h, self.norm, eps)

    def head_weight(self) -> torch.Tensor:
        if self.use_dualsurf and self.surface_rows_buf is not None:
            return compose_vocab(self.lm_head.weight, self.surface_rows_buf)
        return self.lm_head.weight


def load_repo_grouped_sessions(max_repos: int = 96, max_per_repo: int = 3) -> dict[str, list[bytes]]:
    """Stream /data/train/sessions.jsonl.gz ONLY (ZERO /data/dev access), grouped strictly by repo_key."""
    repos: dict[str, list[bytes]] = {}
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not row.get("resolved", 1):
                continue
            rk = row.get("repo_key") or row.get("repo") or ""
            if not rk:
                continue
            if rk not in repos and len(repos) >= max_repos:
                continue
            if rk in repos and len(repos[rk]) >= max_per_repo:
                continue
            raw = row["text"].encode("utf-8")
            first_tc = raw.find(b"<tool_call>")
            if first_tc < 0:
                continue
            # Anchor window 4 KB before first <tool_call> so user issue + multi-turn tool loop & responses are in-window
            anchor = max(0, first_tc - 4096)
            seg = raw[anchor : anchor + 28672]
            bmask = find_tool_arg_byte_mask(seg)
            if int(bmask.sum()) < 160:
                continue
            repos.setdefault(rk, []).append(seg)
            if len(repos) >= max_repos and sum(len(v) >= 2 for v in repos.values()) >= int(0.8 * max_repos):
                break
    return repos


def pack_eval_windows(
    trajs: list[bytes], tok: FastByteBPE, T: int, max_windows: int
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Build fixed-length windows [T] with per-target <tool_args> mask and exact byte count inside <tool_args>."""
    windows = []
    for raw in trajs:
        bmask = find_tool_arg_byte_mask(raw)
        if int(bmask.sum()) < 64:
            continue
        ids, spans = tok.encode_with_spans(raw)
        # Focus windows around segments containing <tool_args> tokens
        tok_ta_bytes = np.zeros(len(ids), dtype=np.int32)
        for ti in range(len(ids)):
            s, e = int(spans[ti, 0]), int(spans[ti, 1])
            if e > s:
                tok_ta_bytes[ti] = int(bmask[s:e].sum())
        stride = T // 2
        for start in range(0, max(1, len(ids) - T), stride):
            chunk = ids[start : start + T]
            if len(chunk) < T:
                break
            ta_b = tok_ta_bytes[start + 1 : start + T]
            total_b = int(ta_b.sum())
            if total_b >= 48:
                t_ids = torch.from_numpy(chunk.copy())
                t_mask = torch.from_numpy((ta_b > 0).astype(np.float32))
                windows.append((t_ids, t_mask, total_b))
                if len(windows) >= max_windows:
                    return windows
    return windows


@torch.no_grad()
def eval_tool_args_bpb(
    model: Inkling2AblationModel, windows: list[tuple[torch.Tensor, torch.Tensor, int]], bos_id: int, eos_id: int
) -> float:
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    W = model.head_weight()
    B_eval = 8
    for i in range(0, len(windows), B_eval):
        batch = windows[i : i + B_eval]
        ids_2d = torch.stack([w[0] for w in batch], dim=0)
        masks_2d = torch.stack([w[1] for w in batch], dim=0)
        bytes_sum = sum(w[2] for w in batch)
        B, T = ids_2d.shape
        # Document boundaries on EOS (matching Inkling2Mini.doc_boundaries)
        flat = ids_2d.flatten()
        cuts = [0]
        for b in range(B):
            base = b * T
            eos_pos = (ids_2d[b, :-1] == eos_id).nonzero(as_tuple=False).flatten().tolist()
            for p in eos_pos:
                cuts.append(base + p + 1)
            cuts.append(base + T)
        cu = torch.tensor(sorted(set(cuts)), dtype=torch.int32)
        h = model.hidden(flat, cu, T).view(B, T, -1)
        logits = h[:, :-1, :] @ W.t()
        logp = F.log_softmax(logits, dim=-1)
        tgt = ids_2d[:, 1:]
        nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        total_nats += float((nll * masks_2d).sum().item())
        total_bytes += bytes_sum
    return total_nats / (max(1, total_bytes) * math.log(2.0))


def build_seed_dataset(repos: dict[str, list[bytes]], seed: int, T: int = 192):
    rng = np.random.default_rng(seed)
    repo_names = sorted(repos.keys())
    rng.shuffle(repo_names)
    n_unseen = max(18, len(repo_names) // 4)
    unseen_repos = set(repo_names[:n_unseen])
    seen_repos = [r for r in repo_names if r not in unseen_repos]

    seen_train_trajs = []
    seen_eval_trajs = []
    for r in seen_repos:
        ts = repos[r]
        seen_train_trajs.append(ts[0])
        if len(ts) > 1:
            seen_eval_trajs.append(ts[1])
        else:
            seen_train_trajs.append(ts[0])
        for extra_t in ts[2:]:
            seen_train_trajs.append(extra_t)

    unseen_eval_trajs = [t for r in repo_names[:n_unseen] for t in repos[r]]
    assert len(set(seen_repos) & unseen_repos) == 0, "REPO OVERLAP DETECTED!"

    tok = FastByteBPE.fit(seen_train_trajs, target_vocab=3072)
    srows = build_surface_rows(tok.pieces, {tok.bos_id, tok.eos_id})

    # Pack training stream with role/tool_args weighting (matching sr-69/exp05 emphasis on <tool_args>)
    stream_ids = []
    stream_w = []
    for raw in seen_train_trajs:
        bmask = find_tool_arg_byte_mask(raw)
        ids, spans = tok.encode_with_spans(raw)
        w = np.full(len(ids), 0.35, dtype=np.float32)
        for ti in range(len(ids)):
            s, e = int(spans[ti, 0]), int(spans[ti, 1])
            if e > s and bmask[s:e].any():
                w[ti] = 2.0
        stream_ids.append(ids)
        stream_w.append(w)
    cat_ids = np.concatenate(stream_ids)
    cat_w = np.concatenate(stream_w)
    n_win = len(cat_ids) // T
    train_ids = torch.from_numpy(cat_ids[: n_win * T].reshape(n_win, T).copy())
    train_w = torch.from_numpy(cat_w[: n_win * T].reshape(n_win, T).copy())

    # Filter training windows so at least half have active <tool_args> targets for rich signal
    active = (train_w[:, 1:] > 1.0).sum(dim=1) >= 8
    rich_idx = active.nonzero(as_tuple=False).flatten()
    all_idx = torch.arange(n_win)

    seen_windows = pack_eval_windows(seen_eval_trajs if seen_eval_trajs else seen_train_trajs[:24], tok, T, max_windows=36)
    unseen_windows = pack_eval_windows(unseen_eval_trajs, tok, T, max_windows=48)

    return {
        "seed": seed,
        "vocab": tok.vocab_size,
        "bos_id": tok.bos_id,
        "eos_id": tok.eos_id,
        "surface_rows": srows,
        "train_ids": train_ids,
        "train_w": train_w,
        "rich_idx": rich_idx,
        "all_idx": all_idx,
        "seen_windows": seen_windows,
        "unseen_windows": unseen_windows,
        "n_seen_repos": len(seen_repos),
        "n_unseen_repos": len(unseen_repos),
        "seen_bytes": sum(w[2] for w in seen_windows),
        "unseen_bytes": sum(w[2] for w in unseen_windows),
    }


ARMS = [
    ("ctrl_inkling2", dict(vres_mode="none", use_dualsurf=False)),
    ("sparse_ve_no_wve", dict(vres_mode="sparse_ve", use_dualsurf=False)),
    ("x0_vres_exit4_zero", dict(vres_mode="exit4_zero", use_dualsurf=False)),
    ("x0_vres_exit4_ingate", dict(vres_mode="exit4_ingate", use_dualsurf=False)),
    ("x0_vres_all11_zero", dict(vres_mode="all11_zero", use_dualsurf=False)),
    ("x0_vres_all11_ingate", dict(vres_mode="all11_ingate", use_dualsurf=False)),
    ("dualsurf_only", dict(vres_mode="none", use_dualsurf=True)),
    ("dualsurf_x0_vres", dict(vres_mode="all11_ingate", use_dualsurf=True)),
]


def run_worker(task):
    arm_name, arm_kw, ds = task
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    seed = ds["seed"]
    torch.manual_seed(seed)

    T = ds["train_ids"].shape[1]
    cfg = dict(
        vocab=ds["vocab"],
        hidden=64,
        inter=192,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=16,
        seq_len=T,
        sliding_window_size=32,
        d_rel=8,
        rel_extent=32,
        sconv_kernel_size=4,
        sconv_init_std=0.02,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        n_layers_per_attn_res_block=3,
        loop_gate_rank=8,
        qk_l2_clip_threshold=8.0,
        rel_l2_clip_threshold=5.66,
        log_scaling_n_floor=32,
        log_scaling_alpha=0.2,
        mlp_gate_softcap=10.0,
        mlp_up_softcap=16.0,
        eps=1e-6,
        checkpoint_loop=False,
        ve_gate_dim=16,
        **arm_kw,
    )
    model = Inkling2AblationModel(cfg, surface_rows_t=ds["surface_rows"])
    model.init_weights(seed)
    opt = MuonH(model)

    steps = 75
    B = 6
    eos_id = ds["eos_id"]
    rng = np.random.default_rng(seed + 12345)
    rich_idx = ds["rich_idx"].numpy()
    all_idx = ds["all_idx"].numpy()

    step0_loss = None
    for step in range(steps):
        model.train()
        # Deterministic identical batch sequence across all arms for a given seed!
        pick_rich = rng.choice(rich_idx, size=B - 2, replace=len(rich_idx) < (B - 2))
        pick_any = rng.choice(all_idx, size=2, replace=False)
        b_idx = np.concatenate([pick_rich, pick_any])
        ids_2d = ds["train_ids"][b_idx]
        w_2d = ds["train_w"][b_idx]

        cuts = [0]
        for b in range(B):
            base = b * T
            eos_pos = (ids_2d[b, :-1] == eos_id).nonzero(as_tuple=False).flatten().tolist()
            for p in eos_pos:
                cuts.append(base + p + 1)
            cuts.append(base + T)
        cu = torch.tensor(sorted(set(cuts)), dtype=torch.int32)

        opt.adam.zero_grad(set_to_none=False)
        for p in opt.muon:
            p.grad = None
        opt.head.grad = None

        h = model.hidden(ids_2d.flatten(), cu, T).view(B, T, -1)
        W = model.head_weight()
        logits = h[:, :-1, :] @ W.t()
        tgt = ids_2d[:, 1:]
        wt = w_2d[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view(B, T - 1)
        # Reset cross-EOS predictions
        not_eos = (ids_2d[:, :-1] != eos_id).float()
        eff_w = wt * not_eos
        loss = (nll * eff_w).sum() / eff_w.sum().clamp(min=1.0)
        if step == 0:
            step0_loss = float(loss.item())
        loss.backward()

        # Note: compose_vocab inside forward already backpropagated exact P^T(gW) into embed.weight.grad and lm_head.weight.grad!
        # Zero dead non-owner gradients so Adam/AdamH updates strictly owner coordinates (matching production scatter_surface_grad_ + zero_non_owner_)
        if model.use_dualsurf and model.surface_rows_buf is not None:
            zero_non_owner_(model.embed.weight.grad, model.surface_rows_buf)
            zero_non_owner_(model.lm_head.weight.grad, model.surface_rows_buf)

        # Warmup 8 steps + Levanter 0.75 linear decay
        warm = min(1.0, (step + 1) / 8.0)
        fac = warm * lr_factor(step, steps, decay=0.75)
        opt.step(lr=0.016 * fac, adam_lr=0.007 * fac)

    seen_bpb = eval_tool_args_bpb(model, ds["seen_windows"], ds["bos_id"], ds["eos_id"])
    unseen_bpb = eval_tool_args_bpb(model, ds["unseen_windows"], ds["bos_id"], ds["eos_id"])

    # Verify stateless + causal invariance & DualSurface fold exactness
    model.eval()
    test_ids = ds["unseen_windows"][0][0].unsqueeze(0)
    cu1 = torch.tensor([0, T], dtype=torch.int32)
    with torch.no_grad():
        out1 = model.hidden(test_ids.flatten(), cu1, T) @ model.head_weight().t()
        # Pollute with unrelated window then re-evaluate
        other_ids = ds["unseen_windows"][1][0].unsqueeze(0)
        _ = model.hidden(other_ids.flatten(), cu1, T)
        out2 = model.hidden(other_ids.flatten(), cu1, T)  # dummy
        out2 = model.hidden(test_ids.flatten(), cu1, T) @ model.head_weight().t()
        stateless_diff = float((out1 - out2).abs().max().item())

        # Causal prefix invariance check at prefix_len = T // 2
        half = T // 2
        alt_ids = test_ids.clone()
        alt_ids[0, half:] = (alt_ids[0, half:] + 13) % (ds["vocab"] - 2)
        out_alt = model.hidden(alt_ids.flatten(), cu1, T) @ model.head_weight().t()
        causal_diff = float((out1[:half] - out_alt[:half]).abs().max().item())

        fold_diff = 0.0
        if model.use_dualsurf and model.surface_rows_buf is not None:
            m_fold = copy.deepcopy(model)
            m_fold.embed.weight.copy_(compose_vocab(m_fold.embed.weight, m_fold.surface_rows_buf))
            m_fold.lm_head.weight.copy_(compose_vocab(m_fold.lm_head.weight, m_fold.surface_rows_buf))
            m_fold.use_dualsurf = False
            out_fold = m_fold.hidden(test_ids.flatten(), cu1, T) @ m_fold.head_weight().t()
            fold_diff = float((out1 - out_fold).abs().max().item())

    pc = model.param_counts()
    return {
        "seed": seed,
        "arm": arm_name,
        "step0_loss": step0_loss,
        "seen_bpb": seen_bpb,
        "unseen_bpb": unseen_bpb,
        "mem_gap": unseen_bpb - seen_bpb,
        "stateless_diff": stateless_diff,
        "causal_diff": causal_diff,
        "fold_diff": fold_diff,
        "phys_params": pc["total_params"],
        "wall_s": time.perf_counter() - t0,
    }


def main():
    t_start = time.perf_counter()
    print("Loading repository-disjoint trajectories from /data/train/sessions.jsonl.gz (0 /data/dev reads)...", flush=True)
    repos = load_repo_grouped_sessions(max_repos=96, max_per_repo=3)
    print(f"Loaded {len(repos)} distinct repositories ({sum(len(v) for v in repos.values())} trajectories).", flush=True)

    datasets = {s: build_seed_dataset(repos, s, T=128) for s in (101, 202)}
    for s, ds in datasets.items():
        print(
            f"  Seed {s}: seen_repos={ds['n_seen_repos']}, unseen_repos={ds['n_unseen_repos']} (0 overlap), "
            f"vocab={ds['vocab']}, train_win={len(ds['train_ids'])}, "
            f"seen_eval_bytes={ds['seen_bytes']}, unseen_eval_bytes={ds['unseen_bytes']}",
            flush=True,
        )

    tasks = [(arm_name, arm_kw, datasets[s]) for s in (101, 202) for arm_name, arm_kw in ARMS]
    print(f"Launching {len(tasks)} parallel single-threaded FP32 jobs across 80-core CPU node...", flush=True)
    ctx = mp.get_context("spawn")
    prog_path = "/tmp/sr49_ablation/progress_f2f2c72.jsonl"
    results = []
    with open(prog_path, "w") as pf, ctx.Pool(processes=len(tasks)) as pool:
        for r in pool.imap_unordered(run_worker, tasks):
            results.append(r)
            pf.write(json.dumps(r) + "\n")
            pf.flush()
            print(
                f"  [done {len(results):2d}/{len(tasks)}] seed={r['seed']} {r['arm']:<22} "
                f"unseen={r['unseen_bpb']:.5f} seen={r['seen_bpb']:.5f} gap={r['mem_gap']:+.5f} ({r['wall_s']:.1f}s)",
                flush=True,
            )

    by_arm = defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][r["seed"]] = r

    ctrl_s = {s: by_arm["ctrl_inkling2"][s] for s in (101, 202)}
    ctrl_unseen_mean = 0.5 * (ctrl_s[101]["unseen_bpb"] + ctrl_s[202]["unseen_bpb"])
    ctrl_seen_mean = 0.5 * (ctrl_s[101]["seen_bpb"] + ctrl_s[202]["seen_bpb"])
    ctrl_gap_mean = 0.5 * (ctrl_s[101]["mem_gap"] + ctrl_s[202]["mem_gap"])

    print("\n=== PAIRED 2-SEED REPO-DISJOINT /data/train ABLATION ON FAITHFUL INKLING 2 MINI (#f2f2c72) ===")
    header = (
        f"{'Arm':<22} | {'S101 Unseen':>11} | {'S202 Unseen':>11} | {'Mean Unseen':>11} | {'dUnseen':>9} | "
        f"{'Mean Seen':>9} | {'MemGap':>8} | {'dGap':>8} | {'Step0':>7} | {'Diffs(S/C/F)':>14}"
    )
    print(header)
    print("-" * len(header))
    summary = []
    for arm_name, _ in ARMS:
        r1 = by_arm[arm_name][101]
        r2 = by_arm[arm_name][202]
        m_unseen = 0.5 * (r1["unseen_bpb"] + r2["unseen_bpb"])
        m_seen = 0.5 * (r1["seen_bpb"] + r2["seen_bpb"])
        m_gap = 0.5 * (r1["mem_gap"] + r2["mem_gap"])
        d_unseen = m_unseen - ctrl_unseen_mean
        d_gap = m_gap - ctrl_gap_mean
        diffs = f"{max(r1['stateless_diff'], r2['stateless_diff']):.1e}/{max(r1['causal_diff'], r2['causal_diff']):.1e}/{max(r1['fold_diff'], r2['fold_diff']):.1e}"
        print(
            f"{arm_name:<22} | {r1['unseen_bpb']:>11.5f} | {r2['unseen_bpb']:>11.5f} | {m_unseen:>11.5f} | "
            f"{d_unseen:>+9.5f} | {m_seen:>9.5f} | {m_gap:>+8.5f} | {d_gap:>+8.5f} | "
            f"{r1['step0_loss']:>7.4f} | {diffs:>14}"
        )
        summary.append(
            {
                "arm": arm_name,
                "s101": r1,
                "s202": r2,
                "mean_unseen_bpb": m_unseen,
                "delta_unseen_bpb": d_unseen,
                "mean_seen_bpb": m_seen,
                "delta_seen_bpb": m_seen - ctrl_seen_mean,
                "mean_mem_gap": m_gap,
                "delta_mem_gap": d_gap,
            }
        )

    out_path = "/tmp/sr49_ablation/results_f2f2c72.json"
    with open(out_path, "w") as f:
        json.dump({"elapsed_s": time.perf_counter() - t_start, "summary": summary}, f, indent=2)
    print(f"\nSaved JSON results to {out_path} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
