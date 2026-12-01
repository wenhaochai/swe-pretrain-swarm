"""Group A Scaled Pure-Trunk Inkling-VarLoop (`D=1024`) + ResFormer Layer-0 Value Residual (`InklingVarLoop`),
with `CopyTikTok` 32K trajectory tokenizer (`cat -n` gutter + RFC-8259 JSON escape isolation),
fold-away `SurfaceEmbedding`, Group-D fused SM90 Triton kernels (`InklingAttnFused` + `_BlockAttnRes`),
and unseen-holdout-gated 1-GEMM shared-prefix multi-depth Coda readout (`test_time_adaptation = False`).

Official upstream architecture & campaign references:
  - Thinking Machines Lab (Nov 2026), `thinkingmachines/TML-d24-varloop-research` & `Inkling-2-Mini` (Apache-2.0,
    `/opt/start/arch/inkling_varloop` and `/opt/start/arch/inkling_2_mini`)
  - Zhou et al. (2024), *Value Residual Learning (ResFormer)* (`arXiv:2410.17897`, `/opt/start/literature/DIGEST_01.md` §3.8)
  - Schmidt et al. (2024), *Tokenization Is More Than Compression* (`arXiv:2402.18376`, `DIGEST_01.md` §5.4)
  - Fold-away `SurfaceEmbedding`: `sr-51/surface-embedding@67f5c8c`
  - Group-D verified Triton kernels: `sr-72@46e506c8` (`InklingAttnFused`), `sr-71@9ec3e13f` (`_BlockAttnRes`),
    `sr-55@b4c241f` (`message_attn_res_all`)
"""
import base64
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import lexical

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

# Official TML-d24-varloop-research Model Card Section 4: 1..5 passes sampled 1:2:6:2:1 (mean = 3.0)
VARLOOP_OFFICIAL_TABLE = (1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5)
# Asymmetric speedrun curriculum: faster early plateau (E[p]=2.60) -> deep-sharpening cooldown (E[p]=3.50)
VARLOOP_EARLY_TABLE = (1, 2, 2, 2, 3, 3, 3, 3, 4, 4)
VARLOOP_COOLDOWN_TABLE = (1, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5)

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
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2.0 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2.0 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3, # 4 blocks across 12 layers: 1 prelude + 2 core + 1 coda
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,             # D / 32 = 32 at D=1024
    is_varloop=True,
    use_v0_residual=True,          # ResFormer Layer-0 token-identity value residual
    v0_gate_init=-2.2,             # sigmoid(-2.2) = 0.0998 per KV head
    checkpoint_loop=False,         # Full-speed uncheckpointed loop by default
    checkpoint_loop_p4=False,      # Auto-flipped if Step-0 p=5 HBM preflight > 68 GiB
    eps=1e-6,
    seq_len=32768,
)


def _act_dt(x: torch.Tensor) -> torch.dtype:
    return torch.bfloat16 if x.is_cuda else torch.float32


def sample_num_passes(
    seed: int,
    step: int,
    t_frac: float = 0.0,
    cooldown_start: float = 0.76,
    mode: str = "asymmetric",
    fixed_passes: int = 3,
) -> int:
    """Deterministic per-step loop pass draw identical across all DDP ranks."""
    if mode == "fixed":
        return int(fixed_passes)
    rng = np.random.default_rng((int(seed) * 1_000_003 + int(step) * 97_409 + 17_389) & 0xFFFFFFFFFFFFFFFF)
    if mode == "official":
        tbl = VARLOOP_OFFICIAL_TABLE
    else:
        tbl = VARLOOP_COOLDOWN_TABLE if float(t_frac) >= float(cooldown_start) else VARLOOP_EARLY_TABLE
    return int(tbl[int(rng.integers(0, len(tbl)))])


# --------------------------------------------------------------------------------------------- CopyTikTok & conjugates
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
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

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


# --------------------------------------------------------------------------------------------- norms & activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(threshold / (norm + 1e-6), max=1.0)
    return (xf * scale).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, w: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * w.float()
    norm = torch.linalg.vector_norm(xf, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(threshold / (norm + 1e-6), max=1.0)
    return (xf * scale).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


# --------------------------------------------------------------------------------------------- document boundaries
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids_2d: [B, T]. New document at the start of each window and after each EOS token (`eos_id`)."""
    B, T = ids_2d.shape
    if B * T == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros_like(ids_2d, dtype=torch.bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1), as_tuple=False).squeeze(-1)
    cu = torch.empty(pos.numel() + 1, dtype=torch.int32, device=ids_2d.device)
    cu[:-1] = pos.to(torch.int32)
    cu[-1] = B * T
    max_seqlen = int((cu[1:] - cu[:-1]).max().item()) if pos.numel() > 0 else T
    return cu, max_seqlen


# --------------------------------------------------------------------------------------------- causal short convs
_INV_SQRT5 = 5.0 ** -0.5
_INV_3 = 1.0 / 3.0


def static_sconv(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """4-tap causal depthwise conv isolated per document, with Inkling `(conv(x) + x) / sqrt(5)` residual."""
    xf = x.float()
    wf = w.float()
    w0, w1, w2, w3 = wf[0], wf[1], wf[2], wf[3]
    y = xf * (w3 + 1.0)
    N = xf.shape[0]
    if N > 1:
        y[1:] = y[1:] + xf[:-1] * (same1[1:] * w2)
    if N > 2:
        y[2:] = y[2:] + xf[:-2] * (same2[2:] * w1)
    if N > 3:
        y[3:] = y[3:] + xf[:-3] * (same3[3:] * w0)
    return (y * _INV_SQRT5).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    kv_heads: int,
) -> torch.Tensor:
    """`Inkling2LoopDynamicCausalShortConv`: `(dyn_conv(x, dyn_in) + x) / 3` isolated per document."""
    N, C = x.shape
    hd = C // kv_heads
    adt = _act_dt(x)
    xf = x.float().view(N, kv_heads, hd)
    dw = F.linear(dyn_in.to(adt), w_proj.to(adt)).float().view(N, kv_heads, 4)
    sw = static_w.float().permute(2, 0, 1).reshape(kv_heads, hd, 4)
    w0 = dw[:, :, 0:1] + sw[None, :, :, 0]
    w1 = dw[:, :, 1:2] + sw[None, :, :, 1]
    w2 = dw[:, :, 2:3] + sw[None, :, :, 2]
    w3 = dw[:, :, 3:4] + sw[None, :, :, 3]
    y = xf * (w3 + 1.0)
    if N > 1:
        y[1:] = y[1:] + xf[:-1] * (same1[1:, :, None] * w2[1:])
    if N > 2:
        y[2:] = y[2:] + xf[:-2] * (same2[2:, :, None] * w1[2:])
    if N > 3:
        y[3:] = y[3:] + xf[:-3] * (same3[3:, :, None] * w0[3:])
    return (y.reshape(N, C) * _INV_3).to(x.dtype)


# --------------------------------------------------------------------------------------------- Group-D Triton Kernels
if _HAS_TRITON:
    @triton.jit
    def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   LAGW: tl.constexpr):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
                    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
                    mask=mask_m[:, None], other=0.0)
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                       sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                       GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                       IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]
        inv_ok = (inv >= 0) & (inv < BN)
        inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                dsb = tl.where(dist < REL, ds, 0.0)
                dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)
                dtc = dt.to(r.dtype)
                dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))
                dpseg = tl.dot(tl.trans(r), dtc)
                lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
                 mask=mask_m[:, None])
        tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
                 mask=mask_m[:, None])

    @triton.jit
    def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
                        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            for g in range(0, GQA):
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
                 mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])

    @triton.jit
    def _col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
            x = x.to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
                x = x.to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _col(pr, cw, KP + NB)[:, None] * x
                acc2 = _col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _col(pr, cw, KP + k)[:, None] * x
                    acc2 += _col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D

            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _col(ds, cw, NB)
                dx = _col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _col(ds, cw, KP + NB)
                    ds2 = _col(ds, cw, 2 * KP + NB)
                    dx += _col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _col(ds, cw, k)
                    dx = _col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _col(ds, cw, KP + k)
                        ds2 = _col(ds, cw, 2 * KP + k)
                        dx += _col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)


def _block_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    if N == 0:
        z = torch.zeros(0, device=doc_start.device, dtype=torch.int32)
        return z, z
    nb_m = (N + BM - 1) // BM
    nb_n = (N + BN - 1) // BN
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
                is_sliding: bool, window: int, rel_ext: int,
                kv_lo_fwd=None, kv_lo_bwd=None, q_hi_bwd=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        A = InklingAttnFused
        BM, BN, NW, NST = A.FWD_TILE
        if kv_lo_fwd is None:
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
        ctx.bwd_bounds = (kv_lo_bwd, q_hi_bwd)
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = A.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        kv_lo, q_hi = ctx.bwd_bounds
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        if kv_lo is None or q_hi is None:
            kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = InklingAttnFused.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common,
        )
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None, None, None


FWD_CFG = (8, 64, 4)
BWD_CFG = (8, 64, 4)
BWD_TILES = 16


class _BlockAttnRes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, partial, eps, *blocks):
        nq = 1 if query.ndim == 1 else query.shape[0]
        D = partial.shape[-1]
        N = partial.numel() // D
        partial_c = partial.contiguous()
        blocks_c = tuple(b.contiguous() for b in blocks)
        qw = query.reshape(nq, D).contiguous()
        nb = len(blocks_c)
        assert nq in (1, 3), "Inkling Block AttnRes uses 1 or 3 queries"
        kp = max(2, triton.next_power_of_2(nb + 1))
        w = triton.next_power_of_2(nq * kp)
        out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
        probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
        bn, bd, nw = FWD_CFG
        scale = D ** -0.5
        _ar_fwd_kernel[(triton.cdiv(N, bn),)](
            blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
            D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
        )
        ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
        ctx.meta = (nq, kp, w, N, D, scale, query.shape)
        return out

    @staticmethod
    def backward(ctx, gout):
        qw, partial, rstd, probs, *blocks = ctx.saved_tensors
        nq, kp, w, N, D, scale, qshape = ctx.meta
        g = gout.contiguous()
        bn, bd, nw = BWD_CFG
        grid = triton.cdiv(N, bn * BWD_TILES)
        d_blocks = tuple(torch.empty_like(b) for b in blocks)
        d_partial = torch.empty_like(partial)
        dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
        _ar_bwd_kernel[(grid,)](
            tuple(blocks) or (partial,), partial, qw, g, rstd, probs, d_blocks or (d_partial,), d_partial, dq_part,
            N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, TILES=BWD_TILES, num_warps=nw,
        )
        dq = (dq_part.sum(0) * scale).reshape(qshape)
        return (dq, d_partial, None, *d_blocks)


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float, window: int = 1024):
    """Per-token document bounds `[doc_start, doc_end)`, full-attn log-position scale, 3-lag document masks,
    and hoisted per-batch `InklingAttnFused` forward/backward tile bounds."""
    device = cu_seqlens.device
    if n_tokens == 0:
        z_i32 = torch.empty(0, dtype=torch.int32, device=device)
        z_f32 = torch.empty(0, dtype=torch.float32, device=device)
        return z_i32, z_i32, z_f32, z_f32, z_f32, z_f32, (None, None, None), (None, None, None)
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
    doc_ids = torch.repeat_interleave(torch.arange(lens.numel(), device=device, dtype=torch.long), lens)
    doc_start = cu_seqlens[:-1].index_select(0, doc_ids)
    doc_end = cu_seqlens[1:].index_select(0, doc_ids)
    pos = torch.arange(n_tokens, device=device, dtype=torch.int32) - doc_start
    ratio = torch.clamp((pos.float() + 1.0) / float(n_floor), min=1.0)
    log_scale = 1.0 + alpha * torch.log(ratio)

    same1 = torch.zeros((n_tokens, 1), dtype=torch.float32, device=device)
    same2 = torch.zeros((n_tokens, 1), dtype=torch.float32, device=device)
    same3 = torch.zeros((n_tokens, 1), dtype=torch.float32, device=device)
    if n_tokens > 1:
        same1[1:, 0] = (doc_ids[1:] == doc_ids[:-1]).float()
    if n_tokens > 2:
        same2[2:, 0] = (doc_ids[2:] == doc_ids[:-2]).float()
    if n_tokens > 3:
        same3[3:, 0] = (doc_ids[3:] == doc_ids[:-3]).float()

    if _HAS_TRITON and device.type == "cuda":
        fm, fn, _, _ = InklingAttnFused.FWD_TILE
        bm, bn, _, _ = InklingAttnFused.BWD_TILE
        s_f_lo, _ = _block_bounds(doc_start, doc_end, n_tokens, True, window, fm, fn)
        f_f_lo, _ = _block_bounds(doc_start, doc_end, n_tokens, False, window, fm, fn)
        if torch.is_grad_enabled():
            if (bm, bn) == (fm, fn):
                s_b_lo = s_f_lo
                _, s_b_hi = _block_bounds(doc_start, doc_end, n_tokens, True, window, bm, bn)
                f_b_lo = f_f_lo
                _, f_b_hi = _block_bounds(doc_start, doc_end, n_tokens, False, window, bm, bn)
            else:
                s_b_lo, s_b_hi = _block_bounds(doc_start, doc_end, n_tokens, True, window, bm, bn)
                f_b_lo, f_b_hi = _block_bounds(doc_start, doc_end, n_tokens, False, window, bm, bn)
        else:
            s_b_lo = s_b_hi = f_b_lo = f_b_hi = None
        slide_bounds = (s_f_lo, s_b_lo, s_b_hi)
        full_bounds = (f_f_lo, f_b_lo, f_b_hi)
    else:
        slide_bounds = (None, None, None)
        full_bounds = (None, None, None)
    return doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference for CPU verification and tests."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    G = H // KV
    sm_scale = hd ** -0.5
    rel_logits = F.linear(rel_states.float(), rel_proj_w.float())
    outs = []
    cu_list = cu_seqlens.tolist()
    for d in range(len(cu_list) - 1):
        s, e = cu_list[d], cu_list[d + 1]
        L = e - s
        if L == 0:
            continue
        qd = q[s:e].float().transpose(0, 1)
        kd = k[s:e].float().repeat_interleave(G, dim=1).transpose(0, 1)
        vd = v[s:e].float().repeat_interleave(G, dim=1).transpose(0, 1)
        scores = torch.matmul(qd, kd.transpose(-2, -1)) * sm_scale

        idx = torch.arange(L, device=q.device)
        dist = idx[:, None] - idx[None, :]
        valid = dist >= 0
        if is_sliding:
            valid = valid & (dist < window)

        in_rel = valid & (dist < rel_ext)
        d_clamp = dist.clamp(0, rel_ext - 1)
        rl = rel_logits[s:e].permute(1, 0, 2)
        rel_b = torch.gather(rl, 2, d_clamp.unsqueeze(0).expand(H, L, L))
        scores = scores + torch.where(in_rel.unsqueeze(0), rel_b, torch.zeros_like(rel_b))
        scores = scores.masked_fill(~valid.unsqueeze(0), -1.0e30)

        sk = sinks[s:e].float().transpose(0, 1).unsqueeze(-1)
        scores_cat = torch.cat([scores, sk], dim=-1)
        probs = F.softmax(scores_cat, dim=-1)[..., :-1]
        out_d = torch.matmul(probs, vd).transpose(0, 1)
        outs.append(out_d.to(q.dtype))
    return torch.cat(outs, dim=0)


# ------------------------------------------------------------------------------------ Block Attention Residuals & Gates
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial_sum: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial_sum, eps)
    if len(normed_blocks) == 0:
        if query.ndim == 1:
            return p_norm
        return (p_norm, p_norm, p_norm)

    states = [*normed_blocks, p_norm]
    D = p_norm.shape[-1]
    scale = D ** -0.5
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([torch.mv(s.float(), qf) for s in states], dim=-1)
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


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    if (
        not _HAS_TRITON
        or not partial.is_cuda
        or partial.numel() == 0
        or len(normed_blocks) == 0
        or len(normed_blocks) > 8
        or len({b.dtype for b in normed_blocks}) > 1
    ):
        return _block_attn_res_impl(normed_blocks, partial, query, eps)
    out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    if query.ndim == 1:
        return out[0]
    return out.unbind(0)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Exact ordered FP32 depth accumulation (`sr-55@b4c241f` verified)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.to(_act_dt(prev_hidden)).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    adt = _act_dt(h)
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(adt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(adt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(adt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = block_attn_res
_MSG_GATE = _msg_gate_fn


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


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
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
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    v0: torch.Tensor | None,
    v0_gate: torch.Tensor | None,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    adt = _act_dt(q_in)
    q_raw = F.linear(q_in, wq.to(adt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(adt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(adt))
    v_tok = v_raw
    if v0 is not None and v0_gate is not None:
        gv = torch.sigmoid(v0_gate.float()).view(1, KV, 1)
        v_raw = (
            (1.0 - gv) * v_raw.view(N, KV, hd).float() + gv * v0.view(N, KV, hd).float()
        ).to(q_in.dtype).view(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(adt)).float()
    rel_raw = F.linear(q_in, wrel.to(adt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks, v_tok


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
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    v0: torch.Tensor | None,
    v0_gate: torch.Tensor | None,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    adt = _act_dt(q_in)
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(adt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(adt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(adt))
    if v0 is not None and v0_gate is not None:
        gv = torch.sigmoid(v0_gate.float()).view(1, KV, 1)
        v_raw = (
            (1.0 - gv) * v_raw.view(N, KV, hd).float() + gv * v0.view(N, KV, hd).float()
        ).to(q_in.dtype).view(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(adt)).float()
    rel_raw = F.linear(q_in, wrel.to(adt)).view(N, H, d_rel)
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
    adt = _act_dt(q_in)
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(adt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(adt))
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
    mlp_drop: float,
    is_training: bool,
):
    adt = _act_dt(mlp_in_f32)
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(adt)
    gate = F.linear(h, wg.to(adt)).float()
    up = F.linear(h, wu.to(adt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(adt)
    if is_training and mlp_drop > 0.0:
        act = F.dropout(act, p=mlp_drop, training=True)
    out = F.linear(act, wd.to(adt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_COMPILED_CACHE: dict[str, object] = {}


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; raise Dynamo cache limits safely."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        torch._dynamo.config.accumulated_recompile_limit = max(
            256, int(getattr(torch._dynamo.config, "accumulated_recompile_limit", 64))
        )
    _COMPILED_CACHE["slide_pre"] = torch.compile(_sliding_attn_pre, **kw)
    _COMPILED_CACHE["full_pre"] = torch.compile(_full_attn_pre, **kw)
    _COMPILED_CACHE["attn_post"] = torch.compile(_attn_out_and_sconv, **kw)
    _COMPILED_CACHE["mlp_post"] = torch.compile(_mlp_and_sconv, **kw)
    _COMPILED_CACHE["msg_gate"] = torch.compile(_msg_gate_fn, **kw)
    set_compiled_blocks(True)


def set_compiled_blocks(enabled: bool):
    """O(1) toggle between cached compiled block helpers (fixed N_loc training) and eager (ragged eval windows)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    if enabled and _COMPILED_CACHE:
        _SLIDE_PRE = _COMPILED_CACHE["slide_pre"]
        _FULL_PRE = _COMPILED_CACHE["full_pre"]
        _ATTN_POST = _COMPILED_CACHE["attn_post"]
        _MLP_POST = _COMPILED_CACHE["mlp_post"]
        _MSG_GATE = _COMPILED_CACHE["msg_gate"]
    else:
        _SLIDE_PRE = _sliding_attn_pre
        _FULL_PRE = _full_attn_pre
        _ATTN_POST = _attn_out_and_sconv
        _MLP_POST = _mlp_and_sconv
        _MSG_GATE = _msg_gate_fn


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_v0_residual = bool(c.get("use_v0_residual", True))
        self.v0_gate_init = float(c.get("v0_gate_init", -2.2))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.mlp_drop = 0.0

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if layer_idx > 0 and self.use_v0_residual:
            self.v0_gate = nn.Parameter(torch.full((KV,), self.v0_gate_init))
        else:
            self.register_parameter("v0_gate", None)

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
        v0: torch.Tensor | None = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        v_tok_out = None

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
            q, k, v, rel_states, sinks, v_tok = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                v0 if self.v0_gate is not None else None,
                self.v0_gate,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
            if self.layer_idx == 0:
                v_tok_out = v_tok
            bounds = slide_bounds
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
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                v0 if self.v0_gate is not None else None,
                self.v0_gate,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
            bounds = full_bounds

        if _HAS_TRITON and q.is_cuda:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd = bounds
            attn_out = InklingAttnFused.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                kv_lo_fwd, kv_lo_bwd, q_hi_bwd,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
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

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3,
            self.gate_cap, self.up_cap, self.eps,
            float(self.mlp_drop), bool(self.training),
        )
        return (residual + m_f32).to(dtype), normed_br, v_tok_out


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.emb_drop = 0.0

    def set_surface_rows(self, rows: torch.Tensor | None):
        if rows is None:
            self.surface_rows = None
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            folded = lexical.fold_weight(self.embed.weight, self.surface_rows)
            self.embed.weight.copy_(folded)
            self.surface_rows = None

    def set_dropout(self, emb_drop: float = 0.0, mlp_drop: float = 0.0):
        self.emb_drop = max(0.0, float(emb_drop))
        md = max(0.0, float(mlp_drop))
        for blk in self.layers:
            blk.mlp_drop = md

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        v0_gate_init = float(self.c.get("v0_gate_init", -2.2))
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
            if blk.v0_gate is not None:
                blk.v0_gate.fill_(v0_gate_init)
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
        base_1p = non_emb - msg_gate_params - self.message_queries.numel()
        step_p = loop_layer_params + self.message_queries.numel()
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_emb_params=non_emb,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=base_1p + max(0, n_passes - 1) * step_p,
            logical_non_embed_passes_1=base_1p,
            logical_non_embed_passes_3=base_1p + 2 * step_p,
            logical_non_embed_passes_4=base_1p + 3 * step_p,
            logical_non_embed_passes_5=base_1p + 4 * step_p,
        )

    def _embed_normed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None:
            raw = lexical.embed(ids, self.embed.weight, self.surface_rows)
        else:
            raw = self.embed(ids)
        h = rms_norm(raw, self.embed_norm, self.c["eps"]).to(_act_dt(ids))
        if self.training and self.emb_drop > 0.0:
            h = F.dropout(h, p=self.emb_drop, training=True)
        return h

    def _run_coda_and_norm(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        meta,
        v0: torch.Tensor | None,
        use_ckpt: bool,
    ) -> torch.Tensor:
        eps = self.c["eps"]
        loop_end = self.c["loop_end"]
        nb = list(normed_blocks)
        h = hidden_states
        for blk in self.layers[loop_end:]:
            if use_ckpt:
                new_h, nbr, _ = grad_ckpt(blk, h, nb, None, meta, v0, use_reentrant=False)
            else:
                new_h, nbr, _ = blk(h, nb, None, meta, v0)
            if nbr is not None:
                nb = [*nb, nbr]
            h = new_h
        final_h = _BLOCK_AR(nb, h, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(_act_dt(hidden_states))

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] -> final-normed hidden states [N, D] in `_act_dt(ids)` (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds = build_doc_meta(
            cu_seqlens,
            ids.numel(),
            self.c["log_scaling_n_floor"],
            self.c["log_scaling_alpha"],
            int(self.c["sliding_window_size"]),
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds)

        hidden_states = self._embed_normed(ids)
        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        use_ckpt = torch.is_grad_enabled() and (
            bool(self.c.get("checkpoint_loop", False))
            or (bool(self.c.get("checkpoint_loop_p4", False)) and n_passes >= 4)
        )

        v0 = None
        for idx, blk in enumerate(self.layers[:loop_start]):
            if use_ckpt and idx > 0:
                new_h, nbr, v_tok = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, v0, use_reentrant=False)
            else:
                new_h, nbr, v_tok = blk(hidden_states, normed_blocks, None, meta, v0)
            if idx == 0 and self.c.get("use_v0_residual", True):
                v0 = v_tok
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr, _ = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, v0, use_reentrant=False)
            else:
                new_h, nbr, _ = blk(hidden_states, normed_blocks, None, meta, v0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_loop_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            normed_blocks = list(pre_loop_blocks)
            hidden_states = pre_loop_hidden

            all_msgs = message_attn_res_all(prev_loop_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr, _ = grad_ckpt(blk, hidden_states, normed_blocks, msgs, meta, v0, use_reentrant=False)
                else:
                    new_h, nbr, _ = blk(hidden_states, normed_blocks, msgs, meta, v0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        return self._run_coda_and_norm(hidden_states, normed_blocks, meta, v0, use_ckpt)

    @torch.no_grad()
    def hidden_pair(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, p_early: int = 3, p_late: int = 5):
        """Shared-prefix static multi-depth evaluation: runs Prelude + Core(1..p_early) once, branches Coda at p_early
        and continues Core(p_early+1..p_late) + Coda at p_late (`0` extra parameters, strictly causal & stateless)."""
        assert 1 <= p_early < p_late
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3, slide_bounds, full_bounds = build_doc_meta(
            cu_seqlens,
            ids.numel(),
            self.c["log_scaling_n_floor"],
            self.c["log_scaling_alpha"],
            int(self.c["sliding_window_size"]),
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, slide_bounds, full_bounds)

        hidden_states = self._embed_normed(ids)
        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        v0 = None
        for idx, blk in enumerate(self.layers[:loop_start]):
            new_h, nbr, v_tok = blk(hidden_states, normed_blocks, None, meta, v0)
            if idx == 0 and self.c.get("use_v0_residual", True):
                v0 = v_tok
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr, _ = blk(hidden_states, normed_blocks, None, meta, v0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        out_early = None
        if p_early == 1:
            out_early = self._run_coda_and_norm(hidden_states, normed_blocks, meta, v0, False)

        for p_idx in range(2, p_late + 1):
            prev_loop_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            normed_blocks = list(pre_loop_blocks)
            hidden_states = pre_loop_hidden

            all_msgs = message_attn_res_all(prev_loop_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs = all_msgs[li].unbind(0)
                new_h, nbr, _ = blk(hidden_states, normed_blocks, msgs, meta, v0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
            if p_idx == p_early:
                out_early = self._run_coda_and_norm(hidden_states, normed_blocks, meta, v0, False)

        out_late = self._run_coda_and_norm(hidden_states, normed_blocks, meta, v0, False)
        return out_early, out_late


InklingVarLoop = Inkling2Mini


class _M:
    """Spec 8.2 pure-static model wrapper (`test_time_adaptation = False`)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, eval_cfg: dict | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.max_seq_len = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.eval_cfg = dict(eval_cfg) if eval_cfg else {
            "mode": "single",
            "passes": int(model.c.get("loop_num_passes", 3)),
        }

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode(self, text: str):
        return self.tokenize(text)

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def decode(self, ids):
        return self.detokenize(ids)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.lm_head.weight.shape[0])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        W_raw = self.model.lm_head.weight
        mode = str(self.eval_cfg.get("mode", "single"))
        temp = float(self.eval_cfg.get("temp", 1.0))
        inv_temp = (1.0 / temp) if (temp > 0.0 and abs(temp - 1.0) > 1e-6) else None

        if mode == "blend":
            p_early = int(self.eval_cfg.get("p_early", 3))
            p_late = int(self.eval_cfg.get("p_late", 5))
            w_late = float(self.eval_cfg.get("w_late", 0.5))
            w_early = 1.0 - w_late
            h_e, h_l = self.model.hidden_pair(ids.reshape(-1), cu, mx, p_early=p_early, p_late=p_late)
            W = W_raw.to(h_e.dtype)
            # Linearity of `@ W.t()`: 1 GEMM instead of 2 GEMMs over [N, V]
            h = (w_early * h_e.float() + w_late * h_l.float()).to(W.dtype)
        else:
            n_passes = int(self.eval_cfg.get("passes", self.model.c.get("loop_num_passes", 3)))
            h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=n_passes)
            W = W_raw.to(h.dtype)

        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            row = (h[i:i + 4096] @ W.t()).float()
            if inv_temp is not None:
                row.mul_(inv_temp)
            out[i:i + 4096] = row
        return out.view(B, T, -1)


def load(out_dir: str, device, passes: int | None = None, num_passes: int | None = None):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    mcfg = dict(cfg["model"])
    mcfg["checkpoint_loop"] = False
    mcfg["checkpoint_loop_p4"] = False
    model = InklingVarLoop(mcfg).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.set_dropout(0.0, 0.0)
    model.eval()

    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    eval_cfg = dict(cfg.get("eval_cfg", {"mode": "single", "passes": int(mcfg.get("loop_num_passes", 3))}))
    chosen = passes if passes is not None else num_passes
    env_p = os.environ.get("INKLING_PASSES", "").strip()
    if chosen is not None:
        eval_cfg = {"mode": "single", "passes": int(chosen)}
    elif env_p:
        eval_cfg = {"mode": "single", "passes": int(env_p)}
    return _M(model, tok, torch.device(device), int(mcfg["seq_len"]), eval_cfg=eval_cfg)
