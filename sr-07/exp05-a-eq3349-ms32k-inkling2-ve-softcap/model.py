"""MultiScale-32K Inkling 2 Mini (`sr-07` Group A Pure Static Trunk, `test_time_adaptation = false`).

Builds on `/opt/start/arch/inkling_2_mini/model.py` (`12` physical layers -> `24` logical visits `3 + 3x6 + 3`,
`5:1` SWA-1024 : full-32K, `BlockAttnRes`, `MessageGate`, `SoftcappedSwiGLU`, `NoPE` + `RelLag-1024`) with:
  1. Factorized 16-Scale Bernstein-Laplace 32K Relative Lag Bias (`laplace_32k=True`, `+6,144` params = `0.004%`,
     `0` extra HBM, `0.0` bitwise Step-0 diff vs vanilla Inkling) on global full-32K visits (`layers 5` and `11`),
     eliminating the `lag in [1024, 32767]` zero-bias blindspot via exact rank-16 in-tile exponential factorization.
  2. `<eos>`-Isolated Dyadic Head-Dilated K/V Short Convolutions (`kv_head_dilate=True`, `d_kvh = (1, 2, 4, 8)`,
     `0` extra params, `0` extra FLOPs), giving simultaneous 4-tok, 7-tok, 13-tok, and 25-tok K/V context signatures.
  3. Group D `sm_90` Fused In-Tile `InklingAttnMS32K` (`num_warps=8`, `STACK:0` forward, SSA-fixed backward) +
     Fused `BlockAttnRes` (`sr-71`) + `IsoHomoCopyTikTok` (`V=32,768`) + Compile-Away `SurfaceEmbedding`.
"""
import base64
import contextlib
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_ms32k as IA
import inkling_attnres as IAR
import lexical as LX

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

DYADIC_SHIFTS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
SHIFT_TO_IDX = {s: i for i, s in enumerate(DYADIC_SHIFTS)}

CONFIG = dict(
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    hidden=768,
    inter=2048,
    layers=12,
    heads=12,
    kv_heads=4,
    head_dim=64,
    seq_len=32768,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    qk_l2_clip_threshold=16.0,      # 2 * sqrt(64)
    rel_l2_clip_threshold=8.0,      # 2 * sqrt(16)
    log_scaling_alpha=0.22,
    log_scaling_n_floor=1024,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    mlp_gate_softcap=10.0,
    mlp_up_softcap=16.0,
    loop_num_passes=3,
    loop_start=3,
    loop_end=9,
    n_layers_per_attn_res_block=3,
    loop_gate_rank=24,
    laplace_32k=True,
    laplace_nb=16,
    kv_head_dilate=False,
    mlp_first=False,
    pmi_unigram_bias=False,
    num_ve_tables=5,
    ve_gate_dim=32,
    ve_gate_init_bias=-2.2,
    logit_softcap=True,
    checkpoint_loop=True,
    emb_drop=0.0,
    eps=1e-6,
)


def resolve_tokenizer_path(*candidates: str) -> str:
    for p in (*candidates, *DEFAULT_TOKENIZER_PATHS):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate source tokenizer.json")


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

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

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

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
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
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
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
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
    """Constructs training-only RFC-8259 escape-conjugate (`phi_train`) and canonicalization (`canon_lut`) tables."""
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


# ----------------------------------------------------------------------- Document boundaries & per-token metadata
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """Per-window document splits after every EOS; windows never attend across each other."""
    B, T = ids_2d.shape
    dev = ids_2d.device
    is_end = ids_2d == int(eos_id)
    is_end[:, -1] = True
    b_idx, t_idx = is_end.nonzero(as_tuple=True)
    ends = (b_idx * T + t_idx + 1).to(torch.int32)
    cu = torch.empty(ends.numel() + 1, dtype=torch.int32, device=dev)
    cu[0] = 0
    cu[1:] = ends
    mx = int((cu[1:] - cu[:-1]).max().item()) if ends.numel() > 0 else int(T)
    return cu, mx


def build_doc_meta(cu_seqlens: torch.Tensor, N: int, n_floor: int, alpha: float, window: int = 1024):
    """Precomputes `<eos>`-isolated document bounds, log-length scaling, causal shift masks, and hoisted Triton tile bounds."""
    dev = cu_seqlens.device
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    keep = lens > 0
    cu_starts = cu_seqlens[:-1][keep]
    cu_ends = cu_seqlens[1:][keep]
    lens_k = lens[keep]
    doc_id = torch.repeat_interleave(torch.arange(lens_k.numel(), device=dev, dtype=torch.int32), lens_k)
    doc_start = cu_starts[doc_id].contiguous()
    doc_end = cu_ends[doc_id].contiguous()

    pos_in_doc = (torch.arange(N, device=dev, dtype=torch.int32) - doc_start + 1).float()
    ratio = (pos_in_doc / float(max(1, n_floor))).clamp(min=1.0)
    log_scale = (1.0 + float(alpha) * torch.log(ratio)).contiguous()

    same_list = []
    for s in DYADIC_SHIFTS:
        if N > s:
            same_s = (doc_start[s:] == doc_start[:-s]).float().unsqueeze(1).contiguous()
        else:
            same_s = torch.empty((0, 1), dtype=torch.float32, device=dev)
        same_list.append(same_s)

    if IA._HAS_TRITON and cu_seqlens.is_cuda:
        need_bwd = torch.is_grad_enabled()
        bounds_slide = IA.precompute_attn_bounds(doc_start, doc_end, N, True, int(window), need_bwd=need_bwd)
        bounds_full = IA.precompute_attn_bounds(doc_start, doc_end, N, False, int(window), need_bwd=need_bwd)
    else:
        bounds_slide = None
        bounds_full = None
    return doc_start, doc_end, log_scale, tuple(same_list), bounds_slide, bounds_full


# ----------------------------------------------------------------------- Core norms, L2-clips, softcaps, & short convs
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float):
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float):
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float):
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, thresh: float):
    xf = x.float()
    nrm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp(min=1e-12)
    scale = torch.clamp(float(thresh) / nrm, max=1.0)
    return (xf * scale).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, w_scale: torch.Tensor, thresh: float):
    return (l2_clip(x, thresh).float() * w_scale.float()).to(x.dtype)


def softcap(x: torch.Tensor, cap: float):
    c = float(cap)
    return c * torch.tanh(x / c)


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Contiguous `d=1` 4-tap causal short conv `(conv(x) + x) / sqrt(5)`, isolated per `<eos>` document."""
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dyadic_static_sconv(x: torch.Tensor, w3: torch.Tensor, same_tup: tuple, KV: int):
    """`<eos>`-isolated per-KV-head dyadic `d=(1,2,4,8)` 4-tap causal short conv `(conv(x) + x) / sqrt(5)`."""
    N, C = x.shape
    hd = C // KV
    xf = x.float().view(N, KV, hd)
    wf = w3.squeeze(1).float().view(4, KV, hd)
    parts = []
    for g in range(KV):
        d_g = 1 << (g & 3)
        xg = xf[:, g, :]
        yg = xg * wf[0, g]
        s1, s2, s3 = d_g, 2 * d_g, 3 * d_g
        if N > s1:
            yg = yg + F.pad(xg[:-s1] * same_tup[SHIFT_TO_IDX[s1]], (0, 0, s1, 0)) * wf[1, g]
        if N > s2:
            yg = yg + F.pad(xg[:-s2] * same_tup[SHIFT_TO_IDX[s2]], (0, 0, s2, 0)) * wf[2, g]
        if N > s3:
            yg = yg + F.pad(xg[:-s3] * same_tup[SHIFT_TO_IDX[s3]], (0, 0, s3, 0)) * wf[3, g]
        parts.append(yg)
    y = torch.cat(parts, dim=-1)
    return ((y + x.float()) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """Contiguous `d=1` 4-tap dynamic causal short conv `(dyn_conv(x) + x) / 3`, isolated per `<eos>` document."""
    N, C = x.shape
    hd = C // num_heads
    act_dt = torch.bfloat16 if x.is_cuda else torch.float32
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(act_dt), w_proj.to(act_dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def dyadic_dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same_tup: tuple,
    num_heads: int,
):
    """`<eos>`-isolated per-KV-head dyadic `d=(1,2,4,8)` 4-tap dynamic short conv `(dyn_conv(x) + x) / 3`."""
    N, C = x.shape
    hd = C // num_heads
    act_dt = torch.bfloat16 if x.is_cuda else torch.float32
    xf = x.float().view(N, num_heads, hd)
    dyn_w = F.linear(dyn_in.to(act_dt), w_proj.to(act_dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 1, 0, 2)   # [4, KV, N, hd]
    parts = []
    for g in range(num_heads):
        d_g = 1 << (g & 3)
        xg = xf[:, g, :]
        yg = xg * w[0, g]
        s1, s2, s3 = d_g, 2 * d_g, 3 * d_g
        if N > s1:
            yg = yg + F.pad(xg[:-s1] * same_tup[SHIFT_TO_IDX[s1]], (0, 0, s1, 0)) * w[1, g]
        if N > s2:
            yg = yg + F.pad(xg[:-s2] * same_tup[SHIFT_TO_IDX[s2]], (0, 0, s2, 0)) * w[2, g]
        if N > s3:
            yg = yg + F.pad(xg[:-s3] * same_tup[SHIFT_TO_IDX[s3]], (0, 0, s3, 0)) * w[3, g]
        parts.append(yg)
    y = torch.cat(parts, dim=-1)
    return ((y + x.float()) * (1.0 / 3.0)).to(x.dtype)


# ----------------------------------------------------------------------- Block Attention Residual & Cross-Pass Gates
def _block_ar_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if partial.is_cuda and IA._HAS_TRITON:
        return IAR.block_attn_res(normed_blocks, partial, query, eps)
    return IAR.block_attn_res_ref(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Cross-pass depth attention (sr-55/inkling-message-mix@b83f1ed ordered FP32 in-place accumulator)."""
    N, D = prev_hidden.shape
    L_loop, Q, _ = queries.shape
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_blocks, p_norm]
    proj = queries.float().reshape(L_loop * Q, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), proj) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, :1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    act_dt = torch.bfloat16 if prev_hidden.is_cuda else torch.float32
    return out.to(act_dt).permute(1, 0, 2).reshape(L_loop, Q, N, D)


def _msg_gate_fn(h_f32: torch.Tensor, msg: torch.Tensor, ln_h: torch.Tensor, ln_m: torch.Tensor,
                 wg: torch.Tensor, wf: torch.Tensor, wm: torch.Tensor, eps: float):
    act_dt = torch.bfloat16 if h_f32.is_cuda else torch.float32
    hn = rms_norm_f32(h_f32, ln_h, eps).to(act_dt)
    mn = rms_norm_f32(msg, ln_m, eps).to(act_dt)
    cat_hm = torch.cat([hn, mn], dim=-1)
    z = torch.tanh(F.linear(cat_hm, wg.to(act_dt)).float()).to(act_dt)
    fg = torch.sigmoid(F.linear(z, wf.to(act_dt)).float())
    mg = torch.tanh(F.linear(z, wm.to(act_dt)).float())
    return h_f32.float() * fg + mn.float() * mg


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, D: int, rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.ln_h = nn.Parameter(torch.ones(D))
        self.ln_m = nn.Parameter(torch.ones(D))
        self.w_gate = nn.Linear(2 * D, rank, bias=False)
        self.w_forget = nn.Linear(rank, D, bias=False)
        self.w_msg = nn.Linear(rank, D, bias=False)

    def forward(self, h: torch.Tensor, msg: torch.Tensor):
        return _MSG_GATE(h, msg, self.ln_h, self.ln_m, self.w_gate.weight, self.w_forget.weight, self.w_msg.weight, self.eps)


# ----------------------------------------------------------------------- Compiled Pre/Post Sublayer Stages
def apply_logit_softcap(logits: torch.Tensor) -> torch.Tensor:
    """Asymmetric sigmoid logit softcap `23 * sigmoid((z + 5) / 7.5) in (0, 23)` (`GROUP_A.md` Section 1)."""
    return (23.0 * torch.sigmoid((logits.float() + 5.0) * (1.0 / 7.5))).to(logits.dtype)


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same_tup: tuple,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    kv_dilate: bool,
    ve: torch.Tensor | None = None,
    ve_gw: torch.Tensor | None = None,
    ve_gb: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    act_dt = torch.bfloat16 if q_in.is_cuda else torch.float32
    q_raw = F.linear(q_in, wq.to(act_dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(act_dt))
    if kv_dilate:
        k_conv = dyadic_static_sconv(k_raw, k_sconv_w, same_tup, KV).view(N, KV, hd)
    else:
        k_conv = static_sconv(k_raw, k_sconv_w, same_tup[0], same_tup[1], same_tup[2]).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if ve is not None and ve_gw is not None and ve_gb is not None:
        g_dim = ve_gw.shape[1]
        ve_gate = 2.0 * torch.sigmoid(F.linear(v_in[:, :g_dim].float(), ve_gw.float(), ve_gb.float()))
        v_raw = (v_raw.view(N, KV, hd) + (ve_gate.unsqueeze(-1) * ve.view(N, KV, hd).float()).to(v_raw.dtype)).reshape(N, KV * hd)
    if kv_dilate:
        v_conv = dyadic_static_sconv(v_raw, v_sconv_w, same_tup, KV).view(N, KV, hd)
    else:
        v_conv = static_sconv(v_raw, v_sconv_w, same_tup[0], same_tup[1], same_tup[2]).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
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
    same_tup: tuple,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    kv_dilate: bool,
    ve: torch.Tensor | None = None,
    ve_gw: torch.Tensor | None = None,
    ve_gb: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    act_dt = torch.bfloat16 if q_in.is_cuda else torch.float32
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(act_dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(act_dt))
    if kv_dilate:
        k_conv = dyadic_dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same_tup, KV).view(N, KV, hd)
    else:
        k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same_tup[0], same_tup[1], same_tup[2], KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if ve is not None and ve_gw is not None and ve_gb is not None:
        g_dim = ve_gw.shape[1]
        ve_gate = 2.0 * torch.sigmoid(F.linear(v_in[:, :g_dim].float(), ve_gw.float(), ve_gb.float()))
        v_raw = (v_raw.view(N, KV, hd) + (ve_gate.unsqueeze(-1) * ve.view(N, KV, hd).float()).to(v_raw.dtype)).reshape(N, KV * hd)
    if kv_dilate:
        v_conv = dyadic_dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same_tup, KV).view(N, KV, hd)
    else:
        v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same_tup[0], same_tup[1], same_tup[2], KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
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
    act_dt = torch.bfloat16 if q_in.is_cuda else torch.float32
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(act_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(act_dt))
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
):
    act_dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gate = F.linear(h, wg.to(act_dt)).float()
    up = F.linear(h, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/dyadic-short-conv/gate stages; Triton kernels run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def eager_blocks():
    """Temporarily run sublayer stages eagerly (avoids Inductor recompiles on variable-length holdout windows)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    prev = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
    _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = (
        _sliding_attn_pre, _full_attn_pre, _attn_out_and_sconv, _mlp_and_sconv, _msg_gate_fn
    )
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = prev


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
        self.kv_dilate = bool(c.get("kv_head_dilate", True))
        self.use_laplace = (not self.is_sliding) and bool(c.get("laplace_32k", True))
        self.laplace_nb = int(c.get("laplace_nb", IA.NB_LAPLACE))
        self.mlp_first = bool(c.get("mlp_first", False))

        if self.mlp_first:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
            if layer_idx > 0:
                self.mlp_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("mlp_res_query", None)
        else:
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
        if self.use_laplace:
            # 3-D zero-initialized parameter -> routed to Adam (0.0 WD) in ShardedInklingMuonH, exact 0.0 Step-0 diff
            self.laplace_proj = nn.Parameter(torch.zeros(H, d_rel, self.laplace_nb))
        else:
            self.register_parameter("laplace_proj", None)

        num_ve = int(c.get("num_ve_tables", 0))
        self.ve_table_idx = ((layer_idx - 1) % num_ve) if (num_ve > 0 and layer_idx > 0) else -1
        if self.ve_table_idx >= 0:
            n_ve_passes = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            g_dim = min(int(c.get("ve_gate_dim", 32)), D)
            g_bias = float(c.get("ve_gate_init_bias", -2.2))
            # 3-D pass-indexed VE gate -> routed to non_2d Adam (0.0 WD, zero-init safe) in ShardedInklingMuonH
            self.ve_gate_w = nn.Parameter(torch.zeros(n_ve_passes, KV, g_dim))
            self.ve_gate_b = nn.Parameter(torch.full((n_ve_passes, 1, KV), g_bias))
        else:
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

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

    def _run_attn(
        self, h_src: torch.Tensor, blocks: list, messages, meta, dtype: torch.dtype,
        ve: torch.Tensor | None = None, pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same_tup, cu_seqlens, bounds_slide, bounds_full = meta
        same1, same2, same3 = same_tup[0], same_tup[1], same_tup[2]
        if ve is not None and self.ve_gate_w is not None and self.ve_gate_b is not None:
            p_ve = min(max(0, int(pass_idx)), self.ve_gate_w.shape[0] - 1)
            ve_gw = self.ve_gate_w[p_ve]
            ve_gb = self.ve_gate_b[p_ve].squeeze(0)
        else:
            ve_gw = ve_gb = None
        if self.is_sliding:
            h_in = h_src if self.attn_res_query is None else _block_ar_dispatch(
                blocks, h_src, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same_tup,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps, self.kv_dilate,
                ve, ve_gw, ve_gb,
            )
            w_lap = None
        else:
            if self.attn_res_query is None:
                qh = kh = vh = h_src
            else:
                qh, kh, vh = _block_ar_dispatch(blocks, h_src, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same_tup,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps, self.kv_dilate,
                ve, ve_gw, ve_gb,
            )
            w_lap = torch.einsum("thd,hdb->thb", rel_states.float(), self.laplace_proj.float()) if self.use_laplace else None

        if IA._HAS_TRITON and q.is_cuda:
            attn_bounds = bounds_slide if self.is_sliding else bounds_full
            attn_out = IA.InklingAttnMS32K.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks, w_lap,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext, attn_bounds,
            )
        else:
            attn_out = IA.inkling_attn_ms32k_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks, w_lap,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        return _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                          self.post_attn_sconv, same1, same2, same3)

    def _run_mlp(self, h_src: torch.Tensor, blocks: list, messages, same_tup):
        same1, same2, same3 = same_tup[0], same_tup[1], same_tup[2]
        m_in = h_src if self.mlp_res_query is None else _block_ar_dispatch(
            blocks, h_src, self.mlp_res_query, self.eps
        )
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        return _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        )

    def forward(
        self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta,
        ve: torch.Tensor | None = None, pass_idx: int = 0,
    ):
        same_tup = meta[3]
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.mlp_first:
            m_f32 = self._run_mlp(block_residual, normed_blocks, messages, same_tup)
            if self.is_block_boundary:
                normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
                attn_blocks = [*normed_blocks, normed_br]
                residual = m_f32
            else:
                normed_br = None
                attn_blocks = normed_blocks
                residual = block_residual.float() + m_f32
            a_f32 = self._run_attn(residual, attn_blocks, messages, meta, dtype, ve=ve, pass_idx=pass_idx)
            return (residual + a_f32).to(dtype), normed_br

        a_f32 = self._run_attn(block_residual, normed_blocks, messages, meta, dtype, ve=ve, pass_idx=pass_idx)
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32
        m_f32 = self._run_mlp(residual, mlp_blocks, messages, same_tup)
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG, **dict(c))
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        num_ve = int(self.c.get("num_ve_tables", 0))
        kv_dim = int(self.c["kv_heads"]) * int(self.c["head_dim"])
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.ve_embeds = nn.ModuleList([nn.Embedding(self.c["vocab"], kv_dim) for _ in range(num_ve)])
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        if bool(self.c.get("pmi_unigram_bias", False)):
            self.register_buffer("lm_bias", torch.zeros(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("lm_bias", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.register_buffer("surf_rows", None, persistent=False)

    def attach_surface_rows(self, surf_rows: torch.Tensor):
        """Attaches training-only compile-away `[V, 3]` lexical surface row indices (`0` extra params, `0 ms` eval)."""
        assert self.c["hidden"] % 8 == 0
        self.surf_rows = surf_rows.to(device=self.embed.weight.device, dtype=torch.long)

    @torch.no_grad()
    def export_folded_state_dict(self) -> dict[str, torch.Tensor]:
        """Exports a pure static `Inkling2Mini` CPU FP32 state dict with `surf_rows` folded into `embed.weight`."""
        out = {}
        for k, v in self.state_dict().items():
            if k.startswith("mtp."):
                continue
            out[k] = v.detach().float().cpu().clone()
        if self.surf_rows is not None:
            all_ids = torch.arange(self.c["vocab"], device=self.embed.weight.device, dtype=torch.long)
            out["embed.weight"] = LX.embed(all_ids, self.embed.weight.detach().float(), self.surf_rows).cpu().clone()
        return out

    @torch.no_grad()
    def strip_training_aux_(self):
        """Folds `surf_rows` into `embed.weight` in-place and removes training-only `surf_rows` / `mtp` state."""
        if self.surf_rows is not None:
            all_ids = torch.arange(self.c["vocab"], device=self.embed.weight.device, dtype=torch.long)
            folded = LX.embed(all_ids, self.embed.weight.detach().float(), self.surf_rows)
            self.embed.weight.copy_(folded.to(self.embed.weight.dtype))
            self.surf_rows = None
        if hasattr(self, "mtp"):
            delattr(self, "mtp")

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        # Always generate on CPU then copy so seed parity holds across CPU/CUDA!
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32, device="cpu")
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(device=dev)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            if blk.mlp_res_query is not None:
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
                if blk.laplace_proj is not None:
                    blk.laplace_proj.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.fill_(float(self.c.get("ve_gate_init_bias", -2.2)))

        ve_std = 0.25 / math.sqrt(D)
        for emb_ve in self.ve_embeds:
            emb_ve.weight.copy_(tn(emb_ve.weight.shape) * ve_std)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        ve_emb = sum(p.numel() for p in self.ve_embeds.parameters())
        head = self.lm_head.weight.numel()
        aux = sum(p.numel() for p in self.mtp.parameters()) if hasattr(self, "mtp") else 0
        non_emb = total - emb - ve_emb - head - aux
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
            total_params=total - aux,
            embed_params=emb,
            ve_embed_params=ve_emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
            logical_total_params=emb + ve_emb + head + logical_non_emb,
            aux_train_only_params=aux,
        )

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surf_rows is not None:
            return LX.embed(ids, self.embed.weight, self.surf_rows)
        return self.embed(ids)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """`ids [N]` -> final-normed hidden states `[N, D]` (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same_tup, bounds_slide, bounds_full = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"],
            int(self.c["sliding_window_size"]),
        )
        meta = (doc_start, doc_end, log_scale, same_tup, cu_seqlens, bounds_slide, bounds_full)

        x_emb = self.embed_tokens(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        ve_cache = [emb_ve(ids).to(act_dt) for emb_ve in self.ve_embeds]
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            ve_b = ve_cache[blk.ve_table_idx] if blk.ve_table_idx >= 0 else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_b, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        # 01:35 UTC & N2 rule: force checkpoint_loop=True on CUDA whenever n_passes > 1 (avoids 79.19 GiB Inductor OOM)
        use_ckpt = torch.is_grad_enabled() and (
            bool(self.c.get("checkpoint_loop", True)) or (ids.is_cuda and n_passes > 1)
        )

        for blk in self.layers[loop_start:loop_end]:
            ve_b = ve_cache[blk.ve_table_idx] if blk.ve_table_idx >= 0 else None
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, ve_b, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_b, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                ve_b = ve_cache[blk.ve_table_idx] if blk.ve_table_idx >= 0 else None
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, ve_b, p_idx, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_b, p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            ve_b = ve_cache[blk.ve_table_idx] if blk.ve_table_idx >= 0 else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_b, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _block_ar_dispatch(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)


class _M:
    """Spec 8.2 pure static causal LM wrapper (strictly causal & stateless across windows and calls)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        W = self.model.lm_head.weight.to(h.dtype)
        b_f32 = self.model.lm_bias.float() if self.model.lm_bias is not None else None
        use_sc = bool(self.model.c.get("logit_softcap", False))
        N = B * T
        if N <= 4096:
            raw = (h @ W.t()).float()
            if b_f32 is not None:
                raw.add_(b_f32)
            if use_sc:
                raw = apply_logit_softcap(raw)
            return raw.view(B, T, -1)
        out = torch.empty((N, W.shape[0]), dtype=torch.float32, device=h.device)
        for i in range(0, N, 4096):
            raw = (h[i:i + 4096] @ W.t()).float()
            if b_f32 is not None:
                raw.add_(b_f32)
            if use_sc:
                raw = apply_logit_softcap(raw)
            out[i:i + 4096].copy_(raw)
        return out.view(B, T, -1)


def load(out_dir: str, device, num_passes: int | None = None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    model = Inkling2Mini(cfg["model"]).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    if dev.type == "cuda":
        for blk in model.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.rel_proj):
                    m.to(dtype=torch.bfloat16)
                    m.requires_grad_(False)
        for emb_ve in model.ve_embeds:
            emb_ve.to(dtype=torch.bfloat16)
            emb_ve.requires_grad_(False)
        if model.embed.weight is not model.lm_head.weight:
            model.lm_head.to(dtype=torch.bfloat16)
            model.lm_head.requires_grad_(False)
        if model.lm_bias is not None:
            model.lm_bias = model.lm_bias.to(dtype=torch.bfloat16)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
