"""Inkling-2-VESmear (`sr-04/exp04-a-inkling2-vesmear-60m`): Group A Pure Static Trunk (`test_time_adaptation = false`).

Builds directly on `/opt/start/arch/inkling_2_mini/model.py` (`Thinking Machines Lab & HuggingFace Team, Nov 2026`)
with our claimed & 2-seed validated Group A architectural enhancements (`Issues #9816d4b, #2c7fad6`) and
validated Group D speedups (`sr-72/d-inkling-attn`, `sr-71/d-inkling-attnres`, `sr-56/inkling-tap-major`,
`sr-56/inkling-packed-msggate`, `sr-54/bpe-buffer`):
  1. Pass-Cached `LexMix-VE` Value Embeddings (`--use_ve 1`):
       - Projects `SurfaceEmbedding`-regularized normed lexical anchor `x0_raw = rms_norm(surface_embed(ids), embed_norm)`
         through `MuonH`-orthogonalized `ve_proj = nn.Linear(D, KV*hd, bias=False)` (`2.36M` params total across 12L;
         zero `[V, ...]` memorization tables).
       - On the 6 looped core layers (`3..8`), `ve_core` is computed ONCE before Pass 0 and reused across all 3 passes
         (`18` core visits for `6` projections = zero extra GEMM FLOPs on passes 1 & 2!), with pass-indexed per-KV-head
         gates `ve_gate_w[p], ve_gate_b[p]` (`v_mix = 2*(1 - sig)*v_raw + 2*sig*ve_l`) fed directly into `<eos>`-isolated
         4-tap `v_sconv` -> `unweighted_rms_norm_f32`.
  2. `<eos>`-Isolated Bigram Input `Smear` (`--use_smear 1`):
       - `hidden_states = x0_raw + (sigmoid(smear_proj(x0_raw[:, :32])) * smear_scale) * shift1_same_doc(x0_raw)`,
         strictly masked by `same1` across `<eos>` and window boundaries, zero-initialized (`smear_scale = 0`) for exact
         step-0 identity while giving Layer-0 `Q_t` and `rel_states` immediate bigram resolution.
  3. Group D Validated Kernels & Strict Spec 8.2 Statelessness:
       - `inkling_attn_fused` (`sr-72/d-inkling-attn` + `_bwd_dq_kernel` SSA scope fix: zero `[N, H, 1024]` HBM allocs).
       - `dynamic_sconv_tap_major` (`sr-56/inkling-tap-major`: contiguous tap-major dynamic 4-tap K/V short conv).
       - `packed_message_gate` (`sr-56/inkling-packed-msggate`: fused `[2*D, gate_rank]` forget+message gate projection).
       - Custom `V=32,768` `CopyTikTok` lossless byte-level BPE + fold-away `SurfaceEmbedding` (`sr-51/surface-embedding`).
       - Zero cross-window state, zero pointer/copy-mixer, zero TTA (`M.logits` is 100% deterministic & stateless).
"""
import base64
import contextlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from inkling_attn_fused import inkling_attn_fused
from inkling_attnres import block_attn_res
from lexical import (
    build_surface_rows,
    compute_pmi_svd_factors,
    fold_surface_embed,
    install_pmi_init,
    sample_directed_pairs_from_corpus,
    surface_embed,
)

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling2_vesmear",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=2816,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    d_rel=16,
    rel_extent=1024,
    sliding_window_size=1024,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    eps=1e-6,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    use_ve=True,
    ve_gate_dim=32,
    use_smear=True,
    smear_gate_dim=32,
    use_surface_embed=True,
    surface_folded=False,
    attn_out_init_scale=0.5,
    checkpoint_loop=False,
    seq_len=32768,
    context=32768,
)


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by `tiktoken` with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_array(self, text: str) -> np.ndarray:
        """Group D (`sr-54/bpe-buffer`): direct Rust -> uint32 ndarray without allocating Python int lists."""
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return np.asarray(self._enc.encode(text, allowed_special="all"), dtype=np.uint32)

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_bytes(self, tid: int) -> bytes:
        return self.pb[int(tid)]

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i):
                out[j] = (pos, pos)
            out[i] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            s_tail = buf.decode("utf-8", errors="replace")
            end = pos + len(s_tail)
            for j in range(read, n - 1):
                out[j] = (pos, pos)
            out[n - 1] = (pos, end)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        if "tokens_b64" in d:
            mergeable_ranks = {
                base64.b64decode(b64): idx
                for idx, b64 in enumerate(d["tokens_b64"])
                if b64 is not None
            }
        else:
            mergeable_ranks = {bytes.fromhex(k): int(v) for k, v in d["mergeable_ranks"].items()}
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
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


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs RFC-8259 escape & `cat -n` gutter conjugate tables over `CopyTikTok` (`phi_train`, `bij_lut`, `canon_lut`)."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks
    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# --------------------------------------------------------------------------------- Inkling-2-VESmear Ops & Layers
def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (w.shape[0],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=None, eps=eps)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def doc_boundaries(ids: torch.Tensor, cu_seqlens: torch.Tensor | None, n_floor: int, alpha: float, eos_id: int):
    """Zero-host-sync, strictly causal document-boundary & short-conv masks (`ids[t-1] == eos_id` starts new doc at `t`)."""
    N = ids.shape[0]
    dev = ids.device
    if N == 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=dev)
        z_f = torch.zeros(0, dtype=torch.float32, device=dev)
        z_s = torch.zeros((0, 1), dtype=torch.float32, device=dev)
        return z_i, z_i, z_f, z_s, z_s, z_s

    idx = torch.arange(N, device=dev, dtype=torch.int32)
    if cu_seqlens is not None and cu_seqlens.numel() > 1:
        seg_cu = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        cu_start = cu_seqlens[seg_cu].to(torch.int32)
        is_start = (idx == cu_start)
    else:
        is_start = (idx == 0)
    if N > 1 and eos_id >= 0:
        is_start = is_start | F.pad(ids[:-1] == eos_id, (1, 0), value=False)

    start_cand = torch.where(is_start, idx, torch.zeros_like(idx))
    doc_start = torch.cummax(start_cand, dim=0)[0].to(torch.int32).contiguous()

    if N > 1:
        next_is_start = F.pad(is_start[1:], (0, 1), value=True)
    else:
        next_is_start = torch.ones(N, dtype=torch.bool, device=dev)
    end_cand = torch.where(next_is_start, idx + 1, torch.full_like(idx, N))
    doc_end = torch.cummin(end_cand.flip(0), dim=0)[0].flip(0).to(torch.int32).contiguous()

    doc_pos = (idx - doc_start).clamp(min=0)
    log_scale = 1.0 + float(alpha) * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))

    same1 = (doc_start[1:] == doc_start[:-1]).float().unsqueeze(-1) if N > 1 else torch.zeros((0, 1), device=dev)
    same2 = (doc_start[2:] == doc_start[:-2]).float().unsqueeze(-1) if N > 2 else torch.zeros((0, 1), device=dev)
    same3 = (doc_start[3:] == doc_start[:-3]).float().unsqueeze(-1) if N > 3 else torch.zeros((0, 1), device=dev)
    return doc_start, doc_end, log_scale, same1, same2, same3


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    N = x.shape[0]
    xf = x.float()
    wf = w3.float()
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv_tap_major(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Group D (`sr-56/inkling-tap-major`) contiguous `[4, N, C]` dynamic 4-tap conv `(dyn_conv(x) + x) / 3`."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dw = F.linear(dyn_in, w_proj.to(dyn_in.dtype)).float().view(N, num_heads, 4)
    dw = dw.permute(2, 0, 1).contiguous().unsqueeze(-1)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4).permute(3, 0, 1, 2)
    w = (st_w + dw).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def _apply_smear(
    x0_raw: torch.Tensor,
    same1: torch.Tensor,
    smear_gw: torch.Tensor,
    smear_gb: torch.Tensor,
    smear_scale: torch.Tensor,
    smear_dim: int,
) -> torch.Tensor:
    """`<eos>`-isolated causal bigram input smear (`smear_scale == 0` at step 0 -> exact identity)."""
    N = x0_raw.shape[0]
    if N <= 1:
        return x0_raw
    xf = x0_raw.float()
    g = torch.sigmoid(F.linear(xf[:, :smear_dim], smear_gw.squeeze(0).float(), smear_gb.float()))
    prev = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
    return (xf + (g * smear_scale.float()) * prev).to(x0_raw.dtype)


def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (`[L_loop, 4, N, D]`)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(prev_hidden.dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Group D (`sr-56/inkling-packed-msggate`): packed `[2*D, gate_rank]` forget+message gate projection."""
    hf, mf = h.float(), m.float()
    dt = w_down.dtype if not h.is_cuda else torch.bfloat16
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    weights = torch.cat((w_forget, w_msg), dim=0).float()
    fg, mg = F.linear(g, weights).tanh().chunk(2, dim=-1)
    return (1.0 - fg) * hf + mg * mf


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    ve_l: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    veg_dim: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve_l is not None:
        sig = torch.sigmoid(F.linear(v_in[:, :veg_dim].float(), ve_gw.float(), ve_gb.squeeze(-1).float())).unsqueeze(-1)
        v_src = (
            (2.0 * (1.0 - sig)) * v_raw.float().view(N, KV, hd)
            + (2.0 * sig) * ve_l.float().view(N, KV, hd)
        ).reshape(N, KV * hd).to(dt)
    else:
        v_src = v_raw
    v_conv = static_sconv(v_src, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    ve_l: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    veg_dim: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv_tap_major(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve_l is not None:
        sig = torch.sigmoid(F.linear(v_in[:, :veg_dim].float(), ve_gw.float(), ve_gb.squeeze(-1).float())).unsqueeze(-1)
        v_src = (
            (2.0 * (1.0 - sig)) * v_raw.float().view(N, KV, hd)
            + (2.0 * sig) * ve_l.float().view(N, KV, hd)
        ).reshape(N, KV * hd).to(dt)
    else:
        v_src = v_raw
    v_conv = dynamic_sconv_tap_major(v_src, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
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
    act_dtype: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dtype)
    gate = F.linear(h, wg.to(act_dtype)).float()
    up = F.linear(h, wu.to(act_dtype)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dtype)
    out = F.linear(act, wd.to(act_dtype))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_BLOCK_AR = block_attn_res
_MSG_AR_ALL = message_attn_res_all
_MSG_GATE = _msg_gate_fn
_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_SMEAR_FN = _apply_smear


def reset_eager_blocks():
    global _MSG_AR_ALL, _MSG_GATE, _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SMEAR_FN
    _MSG_AR_ALL = message_attn_res_all
    _MSG_GATE = _msg_gate_fn
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _SMEAR_FN = _apply_smear


def compile_blocks(**kw):
    global _MSG_AR_ALL, _MSG_GATE, _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SMEAR_FN
    _MSG_AR_ALL = torch.compile(message_attn_res_all, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _SMEAR_FN = torch.compile(_apply_smear, **kw)


@contextlib.contextmanager
def eager_blocks():
    """Temporarily disables Inductor wrappers during variable-length mid-run eval to prevent recompile stalls."""
    global _MSG_AR_ALL, _MSG_GATE, _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SMEAR_FN
    saved = (_MSG_AR_ALL, _MSG_GATE, _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SMEAR_FN)
    reset_eager_blocks()
    try:
        yield
    finally:
        _MSG_AR_ALL, _MSG_GATE, _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SMEAR_FN = saved


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_ve = bool(c.get("use_ve", True))
        self.veg_dim = min(int(c.get("ve_gate_dim", 32)), D)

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
        if self.use_ve:
            n_visits = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(n_visits, KV, self.veg_dim))
            self.ve_gate_b = nn.Parameter(torch.zeros(n_visits, KV, 1))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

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
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_l: torch.Tensor | None = None,
        visit_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3 = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.use_ve and ve_l is not None:
            v_idx = min(int(visit_idx), self.ve_gate_w.shape[0] - 1)
            ve_gw = self.ve_gate_w[v_idx]
            ve_gb = self.ve_gate_b[v_idx]
        else:
            ve_gw = None
            ve_gb = None
            ve_l = None

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in, ve_l, ve_gw, ve_gb,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.veg_dim, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in, ve_l, ve_gw, ve_gb,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.veg_dim, self.qk_clip, self.rel_clip, self.eps,
            )

        attn_out = inkling_attn_fused(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
        )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        mlp_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            mlp_in = self.mlp_msg_gate(mlp_in, messages[3])

        m_f32 = _MLP_POST(
            mlp_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3,
            self.gate_cap, self.up_cap, self.eps, dtype,
        )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2VESmear(nn.Module):
    @staticmethod
    def default_cfg(**kw) -> dict:
        c = dict(CONFIG)
        if "smear_dim" in kw and "smear_gate_dim" not in kw:
            kw["smear_gate_dim"] = kw.pop("smear_dim")
        c.update(kw)
        return c

    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        self.use_ve = bool(self.c.get("use_ve", True))
        self.use_smear = bool(self.c.get("use_smear", True))
        self.smear_dim = min(int(self.c.get("smear_gate_dim", 32)), D)

        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.use_smear:
            self.smear_gate_w = nn.Parameter(torch.zeros(1, 1, self.smear_dim))
            self.smear_gate_b = nn.Parameter(torch.zeros(1))
            self.smear_scale = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("smear_gate_w", None)
            self.register_parameter("smear_gate_b", None)
            self.register_parameter("smear_scale", None)

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        s_loop, e_loop = self.c["loop_start"], self.c["loop_end"]
        self._prelude_layers = tuple(self.layers[:s_loop])
        self._loop_layers = tuple(self.layers[s_loop:e_loop])
        self._coda_layers = tuple(self.layers[e_loop:])
        n_loop = e_loop - s_loop
        self.message_queries = nn.Parameter(torch.zeros(n_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)

        self.register_buffer("surf_rows", None, persistent=False)

    def set_surface_rows(self, rows: torch.Tensor):
        dev = self.embed.weight.device
        self.surf_rows = rows.to(device=dev, dtype=torch.long)

    @torch.no_grad()
    def fold_surface_rows(self):
        if (
            self.c.get("use_surface_embed", False)
            and not self.c.get("surface_folded", False)
            and self.surf_rows is not None
        ):
            fold_surface_embed(self.embed.weight, self.surf_rows)
            self.c["surface_folded"] = True

    def embed_tokens_raw(self, ids: torch.Tensor) -> torch.Tensor:
        if (
            self.c.get("use_surface_embed", False)
            and not self.c.get("surface_folded", False)
            and self.surf_rows is not None
        ):
            return surface_embed(ids, self.embed.weight, self.surf_rows)
        return self.embed(ids)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)
        g_aux = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 7777)

        def tn(shape, gen=g):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        o_init_scale = float(self.c.get("attn_out_init_scale", 1.0))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()
        if self.use_smear:
            self.smear_gate_w.copy_(tn(self.smear_gate_w.shape, gen=g_aux) * sconv_std)
            self.smear_gate_b.zero_()
            self.smear_scale.zero_()

        for blk in self.layers:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear) and name != "ve_proj":
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if o_init_scale != 1.0:
                blk.o_proj.weight.mul_(o_init_scale)
            if blk.ve_proj is not None:
                blk.ve_proj.weight.copy_(tn(blk.ve_proj.weight.shape, gen=g_aux) / math.sqrt(blk.ve_proj.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.zero_()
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

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
        num_passes: int | None = None,
    ):
        eps = self.c["eps"]
        loop_s, loop_e = self.c["loop_start"], self.c["loop_end"]
        n_passes = int(self.c["loop_num_passes"] if num_passes is None else num_passes)
        eos_id = int(self.c.get("eos_id", -1))
        n_floor = int(self.c.get("log_scaling_n_floor", 8192))
        alpha = float(self.c.get("log_scaling_alpha", 0.1))

        act_dt = (
            torch.bfloat16
            if (ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
            else torch.float32
        )

        doc_start, doc_end, log_scale, same1, same2, same3 = doc_boundaries(
            ids, cu_seqlens, n_floor, alpha, eos_id
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3)

        if (
            self.c.get("use_surface_embed", False)
            and not self.c.get("surface_folded", False)
            and self.surf_rows is not None
        ):
            e_tok = surface_embed(ids, self.embed.weight, self.surf_rows)
        else:
            e_tok = self.embed(ids)

        x0_raw = rms_norm_f32(e_tok, self.embed_norm, eps).to(act_dt)
        if self.use_smear and self.smear_gate_w is not None:
            hidden_states = _SMEAR_FN(
                x0_raw, same1, self.smear_gate_w, self.smear_gate_b, self.smear_scale, self.smear_dim
            )
        else:
            hidden_states = x0_raw

        normed_blocks: list[torch.Tensor] = []

        # 1. Prelude (`0 .. loop_start - 1`)
        for blk in self._prelude_layers:
            ve_l = F.linear(x0_raw, blk.ve_proj.weight.to(act_dt)) if (self.use_ve and blk.ve_proj is not None) else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l=ve_l, visit_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # 2. Looped Core (`loop_start .. loop_end - 1`, `n_passes` visits; `ve_core` computed ONCE before Pass 0!)
        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))

        if self.use_ve:
            ve_core = [
                F.linear(x0_raw, blk.ve_proj.weight.to(act_dt))
                for blk in self._loop_layers
            ]
        else:
            ve_core = [None] * len(self._loop_layers)

        for li, blk in enumerate(self._loop_layers):
            ve_i = ve_core[li]
            if use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, ve_i, 0,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l=ve_i, visit_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = _MSG_AR_ALL(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self._loop_layers):
                msgs_i = all_msgs[li].unbind(0)
                ve_i = ve_core[li]
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, ve_i, p,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_l=ve_i, visit_idx=p)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # 3. Coda (`loop_end .. L - 1`)
        for blk in self._coda_layers:
            ve_l = F.linear(x0_raw, blk.ve_proj.weight.to(act_dt)) if (self.use_ve and blk.ve_proj is not None) else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_l=ve_l, visit_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        h_final = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(h_final, self.norm, eps).to(act_dt)


class _M:
    """Spec 8.2 strictly stateless evaluation wrapper (`test_time_adaptation = false`)."""

    def __init__(self, model: Inkling2VESmear, tok, device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.vocab_size = int(model.c["vocab"])
        self.bos_id = None  # Sliding windows start anywhere in a session without prepending BOS
        self.eos_id = int(tok.eos_id) if self._is_custom else int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = int(model.c.get("eval_num_passes", model.c["loop_num_passes"])) if num_passes is None else int(num_passes)
        self.logit_temp = float(model.c.get("eval_logit_temp", 1.0))
        self.test_time_adaptation = False
        self._w_t_bf16 = None
        self._mm_fp32_out = False
        if self.device.type == "cuda":
            self._w_t_bf16 = self.model.lm_head.weight.detach().to(torch.bfloat16).t().contiguous()
            try:
                probe_h = torch.zeros((1, self._w_t_bf16.shape[0]), dtype=torch.bfloat16, device=self.device)
                probe_o = torch.empty((1, self._w_t_bf16.shape[1]), dtype=torch.float32, device=self.device)
                torch.mm(probe_h, self._w_t_bf16, out=probe_o, out_dtype=torch.float32)
                self._mm_fp32_out = True
            except Exception:
                self._mm_fp32_out = False

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    encode = tokenize
    decode = detokenize

    @torch.inference_mode()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long, non_blocking=True)
        B, T = ids.shape
        assert T <= self.context
        if B == 0 or T == 0:
            return torch.empty((B, T, self.vocab_size), dtype=torch.float32, device=self.device)
        cu = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=self.device)
        h = self.model.hidden(ids.reshape(-1), cu, T, num_passes=self.num_passes)
        W_t = (
            self._w_t_bf16
            if (self._w_t_bf16 is not None and h.dtype == torch.bfloat16)
            else self.model.lm_head.weight.detach().to(h.dtype).t().contiguous()
        )
        inv_temp = 1.0 / self.logit_temp
        apply_temp = abs(self.logit_temp - 1.0) > 1e-6
        out = torch.empty((B * T, W_t.shape[1]), dtype=torch.float32, device=self.device)
        use_mm_f32 = bool(self._mm_fp32_out and h.is_cuda and h.dtype == torch.bfloat16 and W_t.dtype == torch.bfloat16)
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if use_mm_f32:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
                if apply_temp:
                    out[i:j].mul_(inv_temp)
            else:
                chunk = (h[i:j] @ W_t).float()
                if apply_temp:
                    chunk = chunk * inv_temp
                out[i:j] = chunk
        return out.view(B, T, -1)


def load(out_dir: str, device="cuda", num_passes: int | None = None):
    # Keep block wrappers strictly eager during scoring (`stateless_max_diff == 0.0`, zero 8-rank Inductor compile stall);
    # the heavy sequence ops (`inkling_attn_fused` + `block_attn_res`) already dispatch to deterministic custom Triton kernels.
    reset_eager_blocks()
    out = Path(out_dir)
    raw_cfg = json.loads((out / "config.json").read_text())
    model_cfg = raw_cfg["model"] if "model" in raw_cfg else raw_cfg
    dev_obj = torch.device(device)
    m = Inkling2VESmear(model_cfg)
    sd = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True)
    m.to(dev_obj).eval()

    custom_tok_path = out / "custom_tok.json"
    alt_tok_path = out / "custom_tokenizer.json"
    if custom_tok_path.is_file():
        tok = CopyTikTok.load(str(custom_tok_path))
    elif alt_tok_path.is_file():
        tok = CopyTikTok.load(str(alt_tok_path))
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(str(out / "tokenizer.json"), raw_cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    if dev_obj.type == "cuda":
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.data = mod.weight.data.to(torch.bfloat16)
    ctx = int(model_cfg.get("context", model_cfg.get("seq_len", 32768)))
    return _M(m, tok, dev_obj, ctx, num_passes=num_passes)
