"""Pure-Trunk Engram-Inkling-2 (Looped 3x Inkling 2 Mini + Dual-Site O(1) Conditional Engram Memory).

100% Rule-1 compliant static causal LM:
  - ZERO pointer, ZERO copy-mixer, ZERO RenderCopy, ZERO test-time adaptation (`test_time_adaptation = False`).
  - Faithful Inkling 2 Mini backbone (`/opt/start/arch/inkling_2_mini`):
      * 3-phase looped topology: prelude `0..loop_start-1`, `loop_num_passes`x core `loop_start..loop_end-1`, coda `loop_end..L-1`.
      * 5:1 sliding-1024 : full-32K causal doc-isolated attention with input-conditioned relative position bias
        (`d_rel=16, rel_extent=1024`), learned Q scale + L2 clip, full-layer log position scale (`n_floor=8192, alpha=0.1`),
        per-token attention sinks, sigmoid output gate, V unweighted RMSNorm, 4-tap doc-isolated causal short convs
        (static on sliding K/V + post-attn + post-MLP; dynamic+static on full K/V), Block AttnRes, rank-`r` cross-pass
        MessageGates, Softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`), normed embedding, untied `lm_head`.
      * Dynamic `eos_id` in `doc_boundaries` (supports custom `CopyTikTok` `V=32,768`).
  - Dual-Site O(1) Conditional Engram Memory (Cheng et al., 2026):
      * Placed strictly outside the 3x looped core (Prelude Layer `1` and Coda Layer `L-2`) -> zero loop FLOP multiplier.
      * Strictly causal, `<eos>`-isolated bigram + trigram multi-head prime hashing (`M=65537, K=4, d_h=128 -> d_eng=512`),
        context-dependent cosine scalar gate + 4-tap causal short conv + learned 1D residual scale.
      * Toggleable via `engram_layers=()` for exact 1-component ablation (`--engram 0|1`).
  - Verified Group D optimizations:
      * `build_doc_meta` (linear `repeat_interleave`, adapted from `sr-54/inkling-docmeta@6f05c06`).
      * `message_attn_res_all` (ordered FP32 in-place `add_`, adapted from `sr-55/inkling-message-mix@1919268`).
      * `score_head` (direct BF16 chunked scoring matmul, adapted from `sr-53/inkling-score-head@80824f6`).
      * FP32 cuBLAS SGEMM for `d_rel_proj_w` in `_InklingTritonAttn.backward`.
  - Compile-away 4-view `SurfaceEmbedding` (`lexical.py`), folded bit-exactly into `embed.weight` pre-SWA/export.
  - Supports both single-model (`_M`) and pure static K-model log-prob ensemble (`_EnsembleM`) via `load(out_dir, device)`.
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
from torch.utils.checkpoint import checkpoint as _grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

import lexical


DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/opt/start/tokenizer/tokenizer.json",
)

# True-Symmetry CopyTikTok pre-tokenizer (`PAT_TRUE_SYM`): isolates JSON escapes and whitespace cleanly
# so raw code tokens and JSON-escaped `<tool_call>` argument tokens share canonical subwords.
PAT_TRUE_SYM = (
    r"""\\[\\nrt"']"""
    r"""|(?i:'s|'t|'re|'ve|'m|'ll|'d)"""
    r"""|[^\r\n\p{L}\p{N}\\]?\p{L}+"""
    r"""|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{N}\\]+[\r\n]*"""
    r"""|\s*[\r\n]+"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
    r"""|\\"""
)

# Default `[C][30m]` config: 12 physical layers -> 24 logical visits (3 prelude + 3x6 core + 3 coda)
# Dense non-emb: ~231.4M physical / ~328.5M logical; Dual-Site O(1) Engram: ~69.2M; Embed+Head (V=32768): 67.1M.
CONFIG = dict(
    vocab=32768,
    bos_id=32766,
    eos_id=32767,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    seq_len=32768,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    sconv_kernel_size=4,
    qk_l2_clip_threshold=16.0,     # 2.0 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,
    full_attn_log_scale_n_floor=8192,
    full_attn_log_scale_alpha=0.1,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    engram_layers=(1, 10),
    engram_table_size=65537,       # prime bucket count per hash head
    engram_num_heads=4,            # 2 bigram + 2 trigram heads
    engram_head_dim=128,           # 4 * 128 = 512 concatenated dim per site
    eps=1e-6,
    grad_ckpt=False,
)


# ---------------------------------------------------------------------------------------------------- CopyTikTok
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets.

    Optionally compresses exact recurring train-fitted system prompt bodies into single vocabulary
    symbols (`sr-53/system-body-token`, `auto/171`: -0.00261 BPB and -39.8s faster on 8xH100).
    """

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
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
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self._single_str = [b.decode("utf-8", errors="replace") for b in pb]
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_native(self, text: str):
        """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy (Group D)."""
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special="all")
                if not prefix:
                    return tail
                return np.concatenate((np.asarray(prefix, dtype=tail.dtype), tail))
            except UnicodeEncodeError:
                pass
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        if len(ids) == 1:
            return self._single_str[int(ids[0])]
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
            "system_bodies": self.system_bodies,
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
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 byte-level string escaping homomorphism."""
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
    """Canonicalization table mapping JSON-escaped tokens and `cat -n` gutters to canonical raw tokens."""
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


# ---------------------------------------------------------------------------------------------------- Primitives
def rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), None, eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    scale = torch.clamp(threshold / (norm + 1e-6), max=1.0)
    return (xf * scale).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale_w: torch.Tensor, threshold: float) -> torch.Tensor:
    return l2_clip(x.float() * scale_w.float(), threshold).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap)


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, int]:
    """Per-document cu_seqlens for packed `[B, T]` windows using dynamic `eos_id` (new doc after each EOS)."""
    b, t = ids_2d.shape
    ends = torch.zeros(b, t, dtype=torch.bool, device=ids_2d.device)
    ends[:, -1] = True
    ends |= (ids_2d == int(eos_id))
    stops = torch.nonzero(ends.flatten(), as_tuple=False).flatten() + 1
    cu = torch.cat([stops.new_zeros(1), stops]).to(torch.int32)
    mx = int((cu[1:] - cu[:-1]).max().item()) if cu.numel() > 1 else 0
    return cu, mx


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Linear doc metadata (`sr-54/inkling-docmeta@6f05c06`) + within-doc `pos` for doc-isolated Engram & short convs."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    start, end = (v.contiguous() for v in bounds.unbind(1))
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same = [(pos[k:] >= k).float().unsqueeze(-1) for k in (1, 2, 3)]
    return start, end, pos, scale, *same


def static_sconv(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """4-tap causal depthwise short conv (`w` `[4, 1, C]`, tap 3 = current, taps 2,1,0 = lags 1,2,3) with `<eos>` isolation."""
    N, C = x.shape
    xf = x.float()
    wf = w.float().squeeze(1)   # [4, C]
    y = xf * wf[3]
    if N > 1:
        y = y.clone()
        y[1:] = y[1:] + (xf[:-1] * same1) * wf[2]
    if N > 2:
        y[2:] = y[2:] + (xf[:-2] * same2) * wf[1]
    if N > 3:
        y[3:] = y[3:] + (xf[:-3] * same3) * wf[0]
    return y.to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    h_in: torch.Tensor,
    w_static: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """4-tap causal short conv with input-conditioned per-head dynamic taps + static per-channel taps (full-attn K/V)."""
    N, C = x.shape
    hd = C // n_heads
    xf = x.float().view(N, n_heads, hd)
    ws = w_static.float().squeeze(1).view(4, n_heads, hd)
    wd = F.linear(h_in, w_proj.to(h_in.dtype)).float().view(N, n_heads, 4)   # [N, KV, 4]
    y = xf * (ws[3].unsqueeze(0) + wd[:, :, 3:4])
    if N > 1:
        y = y.clone()
        s1 = same1.unsqueeze(-1)
        y[1:] = y[1:] + (xf[:-1] * s1) * (ws[2].unsqueeze(0) + wd[1:, :, 2:3])
    if N > 2:
        s2 = same2.unsqueeze(-1)
        y[2:] = y[2:] + (xf[:-2] * s2) * (ws[1].unsqueeze(0) + wd[2:, :, 1:2])
    if N > 3:
        s3 = same3.unsqueeze(-1)
        y[3:] = y[3:] + (xf[:-3] * s3) * (ws[0].unsqueeze(0) + wd[3:, :, 0:1])
    return y.reshape(N, C).to(x.dtype)


# ------------------------------------------------------------------- Dual-Site O(1) Conditional Engram Memory
# Odd 64-bit mixing primes for collision-dispersed multi-head bigram + trigram hashing
_ENGRAM_P0, _ENGRAM_Q0 = 1000003, 1000033
_ENGRAM_P1, _ENGRAM_Q1 = 1000037, 1000039
_ENGRAM_P2, _ENGRAM_Q2, _ENGRAM_R2 = 1000081, 1000099, 1000117
_ENGRAM_P3, _ENGRAM_Q3, _ENGRAM_R3 = 1000121, 1000133, 1000151


@torch.no_grad()
def compute_engram_hashes(ids: torch.Tensor, pos: torch.Tensor, table_size: int) -> torch.Tensor:
    """Strictly causal, `<eos>`-isolated multi-head bigram + trigram slot indices `[N, 4]` into `[0, 4*M)`.

    Position `t` depends ONLY on `(ids[t], ids[t-1], ids[t-2])` within the same document (`pos >= 1`, `pos >= 2`),
    guaranteeing exact zero future leakage (`causal_check == 0.0`) and zero cross-document mixing.
    """
    N = ids.shape[0]
    M = int(table_size)
    t0 = ids.to(torch.int64)
    if N > 1:
        t1 = torch.roll(t0, shifts=1, dims=0)
        t1 = torch.where(pos >= 1, t1, torch.zeros_like(t1))
    else:
        t1 = torch.zeros_like(t0)
    if N > 2:
        t2 = torch.roll(t0, shifts=2, dims=0)
        t2 = torch.where(pos >= 2, t2, torch.zeros_like(t2))
    else:
        t2 = torch.zeros_like(t0)

    h0 = torch.remainder(t0 * _ENGRAM_P0 + t1 * _ENGRAM_Q0, M)
    h1 = torch.remainder(t0 * _ENGRAM_P1 + t1 * _ENGRAM_Q1, M) + M
    h2 = torch.remainder(t0 * _ENGRAM_P2 + t1 * _ENGRAM_Q2 + t2 * _ENGRAM_R2, M) + (2 * M)
    h3 = torch.remainder(t0 * _ENGRAM_P3 + t1 * _ENGRAM_Q3 + t2 * _ENGRAM_R3, M) + (3 * M)
    return torch.stack((h0, h1, h2, h3), dim=-1)


def _engram_fuse_fn(
    h: torch.Tensor,
    e_raw: torch.Tensor,
    w_kv: torch.Tensor,
    gate_bias: torch.Tensor,
    conv_w: torch.Tensor,
    conv_scale: torch.Tensor,
    out_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Context-gated O(1) Engram fusion: cosine RMSNorm gate + 4-tap `<eos>`-isolated causal conv + 1D residual scale."""
    D = h.shape[-1]
    kv = F.linear(e_raw, w_kv.to(h.dtype))
    k_e, v_e = kv.chunk(2, dim=-1)
    q_n = unweighted_rms_norm_f32(h, eps)
    k_n = unweighted_rms_norm_f32(k_e, eps)
    gate = torch.sigmoid((q_n * k_n).sum(dim=-1, keepdim=True) * (D ** -0.5) + gate_bias.float())
    v_tilde = (v_e.float() * gate).to(h.dtype)
    c_in = unweighted_rms_norm_f32(v_tilde, eps).to(h.dtype)
    c_out = F.silu(static_sconv(c_in, conv_w, same1, same2, same3).float())
    delta = (v_tilde.float() + c_out * conv_scale.float()) * out_scale.float()
    return (h.float() + delta).to(h.dtype), gate.detach().mean()


_ENGRAM_FUSE = _engram_fuse_fn


class CausalEngram(nn.Module):
    """Zero-FLOP O(1) Context-Gated Multi-Order Conditional Memory (Cheng et al., 2026).

    Parameter routing:
      - `table` (`[K*M, d_h]`): decoupled AdamW with strong `wd_engram` (prevents rare-ngram memorization).
      - `kv_proj.weight` (`[2*D, K*d_h]`): MuonH hypersphere (standard 2D projection).
      - `gate_bias`, `conv_w`, `conv_scale`, `out_scale`: Adam scalar/conv group (`wd=0`).
    """

    def __init__(self, hidden: int, table_size: int, num_heads: int, head_dim: int, sconv: int, eps: float):
        super().__init__()
        self.hidden = int(hidden)
        self.table_size = int(table_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.d_eng = self.num_heads * self.head_dim
        self.eps = float(eps)

        self.table = nn.Parameter(torch.empty(self.num_heads * self.table_size, self.head_dim))
        self.kv_proj = nn.Linear(self.d_eng, 2 * self.hidden, bias=False)
        self.gate_bias = nn.Parameter(torch.full((1,), -1.0))
        self.conv_w = nn.Parameter(torch.zeros(sconv, 1, self.hidden))
        self.conv_scale = nn.Parameter(torch.full((self.hidden,), 0.05))
        self.out_scale = nn.Parameter(torch.full((self.hidden,), 0.05))
        self.last_gate_mean = 0.0

    def forward(
        self,
        h: torch.Tensor,
        eng_hashes: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        drop_p: float = 0.0,
    ) -> torch.Tensor:
        N = h.shape[0]
        e_raw = F.embedding(eng_hashes, self.table).reshape(N, self.d_eng).to(h.dtype)
        if self.training and drop_p > 0.0:
            e_raw = F.dropout(e_raw, p=drop_p, training=True)
        h_out, g_mean = _ENGRAM_FUSE(
            h, e_raw, self.kv_proj.weight, self.gate_bias,
            self.conv_w, self.conv_scale, self.out_scale,
            same1, same2, same3, self.eps,
        )
        self.last_gate_mean = g_mean
        return h_out


# ----------------------------------------------------------------------- Fused In-Kernel Rel-Lag Triton Attention
# Incorporates sr-72/d-inkling-attn@e741461 (eliminates dense [N, H, 1024] rel tensor: -1.07 GB/visit)
# + sr-13/sr-68 SSA dominance fix in `_inkling_attn_bwd_dq_kernel` + Hopper `NUM_WARPS=8` (fwd STACK: 0).
if _HAS_TRITON:
    @triton.jit
    def _tile_bias(
        r, P_ptr, m0, n0,
        REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(
            Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        r = tl.load(
            R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(
                K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :],
                mask=mask_n[:, None], other=0.0,
            )
            v = tl.load(
                V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :],
                mask=mask_n[:, None], other=0.0,
            )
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
        tl.store(
            OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (acc / l_i[:, None]).to(q.dtype),
            mask=mask_m[:, None],
        )
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(
            Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        do = tl.load(
            DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        r = tl.load(
            R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
            mask=mask_m[:, None], other=0.0,
        )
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
            k = tl.load(
                K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :],
                mask=mask_n[:, None], other=0.0,
            )
            v = tl.load(
                V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :],
                mask=mask_n[:, None], other=0.0,
            )
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            # Single if/else preserves SSA dominance for `pseg`/`pm` on CUDA SM90 TTIR.
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                dsb = tl.where(dist < REL, ds, 0.0)
                dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)
                dr += tl.dot(dt, tl.trans(pseg))
                dpseg = tl.dot(tl.trans(r.to(tl.float32)), dt)
                lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(
            DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (dq * sm_scale).to(q.dtype),
            mask=mask_m[:, None],
        )
        tl.store(
            DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
            dr.to(r.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(
            K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        )
        v = tl.load(
            V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            mask=mask_n[:, None], other=0.0,
        )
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
            for g in range(0, GQA):  # rolled GQA: cuts sm_90 dkv spill 2048B -> 24B (sr-59 / sr-72@46e506c8)
                h = pid_kv * GQA + g
                q = tl.load(
                    Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :],
                    mask=mask_m[:, None], other=0.0,
                )
                do = tl.load(
                    DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :],
                    mask=mask_m[:, None], other=0.0,
                )
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(
                        R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :],
                        mask=mask_m[:, None], other=0.0,
                    )
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(
            DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            (dk * sm_scale).to(k.dtype),
            mask=mask_n[:, None],
        )
        tl.store(
            DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            dv.to(v.dtype),
            mask=mask_n[:, None],
        )


def _attn_block_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int = 64, BN: int = 64):
    """Precompute `kv_lo[q_block]` and `q_hi[kv_block]` once per forward."""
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


class _InklingTritonAttn(torch.autograd.Function):
    """Fused in-kernel rel-lag Triton attention (`sr-72@46e506c8` + `sr-59`: fwd 64x64w8 0B spill, bwd 32x64w8 <=24B spill)."""

    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
        kv_lo_fwd, kv_lo_bwd, q_hi_bwd, is_sliding: bool, window: int, rel_ext: int,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        A = _InklingTritonAttn
        BM_f, BN_f, NW_f, NST_f = A.FWD_TILE
        BM_b, BN_b, NW_b, NST_b = A.BWD_TILE
        if kv_lo_fwd is None:
            kv_lo_fwd, _ = _attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM_f, BN_f)
        if kv_lo_bwd is None or q_hi_bwd is None:
            kv_lo_bwd, q_hi_bwd = _attn_block_bounds(doc_start, doc_end, N, is_sliding, window, BM_b, BN_b)
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _inkling_attn_fwd_kernel[(triton.cdiv(N, BM_f), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM_f, BN=BN_f, LAGW=triton.next_power_of_2(BM_f + BN_f), num_warps=NW_f, num_stages=NST_f,
        )
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd)
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = (BM_b, BN_b, NW_b, NST_b)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        NS = _InklingTritonAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(s_dtype)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _inkling_attn_bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common,
        )
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks, None, None, None, None, None, None, None, None


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch fallback for CPU tests & verification."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
# Fused Triton Block Attention Residuals (`sr-71/d-inkling-attnres@79121b06`, sm_90 verified: fwd STACK=0, bwd STACK<=16).
if _HAS_TRITON:
    @triton.jit
    def _ar_col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _ar_pick(T, k):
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
            sk = _ar_pick(S, k)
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
            acc0 = _ar_col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _ar_col(pr, cw, KP + NB)[:, None] * x
                acc2 = _ar_col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _ar_col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _ar_col(pr, cw, KP + k)[:, None] * x
                    acc2 += _ar_col(pr, cw, 2 * KP + k)[:, None] * x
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
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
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
                ds0 = _ar_col(ds, cw, NB)
                dx = _ar_col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _ar_col(ds, cw, KP + NB)
                    ds2 = _ar_col(ds, cw, 2 * KP + NB)
                    dx += _ar_col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _ar_col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _ar_col(ds, cw, k)
                    dx = _ar_col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _ar_col(ds, cw, KP + k)
                        ds2 = _ar_col(ds, cw, 2 * KP + k)
                        dx += _ar_col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _ar_col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _ar_pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)


class _BlockAttnRes(torch.autograd.Function):
    FWD_CFG = (8, 64, 4)
    BWD_CFG = (8, 64, 4)
    BWD_TILES = 16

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
        bn, bd, nw = _BlockAttnRes.FWD_CFG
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
        bn, bd, nw = _BlockAttnRes.BWD_CFG
        tiles = _BlockAttnRes.BWD_TILES
        grid = triton.cdiv(N, bn * tiles)
        d_blocks = tuple(torch.empty_like(b) for b in blocks)
        d_partial = torch.empty_like(partial)
        dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
        _ar_bwd_kernel[(grid,)](
            tuple(blocks) or (partial,), partial, qw, g, rstd, probs,
            d_blocks or (d_partial,), d_partial, dq_part,
            N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w,
            BLOCK_N=bn, BLOCK_D=bd, TILES=tiles, num_warps=nw,
        )
        dq = (dq_part.sum(0) * scale).reshape(qshape).to(qw.dtype)
        return (dq, d_partial, None, *d_blocks)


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


def _block_attn_res_dispatch(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    if (
        _HAS_TRITON
        and partial.is_cuda
        and partial.numel() > 0
        and len({b.dtype for b in normed_blocks}) <= 1
    ):
        out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
        return out[0] if query.ndim == 1 else out.unbind(0)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Ordered FP32 in-place message AttnRes (`sr-55/inkling-message-mix@1919268`)."""
    n, d = prev_hidden.shape
    layers, q, _ = queries.shape
    p = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p]
    proj = queries.float().reshape(layers * q, d) * (d ** -0.5)
    scores = torch.stack([F.linear(s.float(), proj) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, :1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(layers, q, n, d)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_dispatch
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
            h, m,
            self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight,
            self.eps,
        )


# ------------------------------------------------------------------------------------------ Block stages
def _sliding_attn_pre(
    q_in, k_in, v_in,
    wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
    wsink, wrel, rel_scale,
    same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int,
    qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in, k_in, v_in,
    wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj,
    wsink, wrel, rel_scale,
    log_scale, same1, same2, same3,
    H: int, KV: int, hd: int, d_rel: int,
    qk_clip: float, rel_clip: float, eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w,
    same1, same2, same3, gate_cap: float, up_cap: float, eps: float,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _ENGRAM_FUSE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _ENGRAM_FUSE = torch.compile(_engram_fuse_fn, **kw)


def uncompile_blocks():
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _ENGRAM_FUSE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _ENGRAM_FUSE = _engram_fuse_fn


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

        # Optional O(1) Causal Engram site (strictly outside the 3x looped core)
        engram_layers = tuple(int(x) for x in c.get("engram_layers", ()))
        if layer_idx in engram_layers:
            assert not self.is_loop_layer, f"Engram site {layer_idx} must be outside looped core [{c['loop_start']}..{c['loop_end']})"
            self.engram = CausalEngram(
                hidden=D,
                table_size=c["engram_table_size"],
                num_heads=c["engram_num_heads"],
                head_dim=c["engram_head_dim"],
                sconv=sconv,
                eps=self.eps,
            )
        else:
            self.engram = None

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
        mlp_drop: float = 0.0,
        engram_drop: float = 0.0,
    ):
        (
            doc_start, doc_end, log_scale, same1, same2, same3, eng_hashes,
            kv_lo_sl_f, kv_lo_sl_b, q_hi_sl_b, kv_lo_fu_f, kv_lo_fu_b, q_hi_fu_b,
        ) = meta
        dtype = hidden_states.dtype

        if self.engram is not None and eng_hashes is not None:
            hidden_states = self.engram(hidden_states, eng_hashes, same1, same2, same3, drop_p=engram_drop)

        block_residual = hidden_states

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
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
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
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if _HAS_TRITON and q.is_cuda and self.d_rel >= 16 and (self.d_rel & (self.d_rel - 1)) == 0:
            kv_f, kv_b, qh_b = (kv_lo_sl_f, kv_lo_sl_b, q_hi_sl_b) if self.is_sliding else (kv_lo_fu_f, kv_lo_fu_b, q_hi_fu_b)
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, kv_f, kv_b, qh_b, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.training and mlp_drop > 0.0:
            a_f32 = F.dropout(a_f32, p=mlp_drop, training=True)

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
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        )
        if self.training and mlp_drop > 0.0:
            m_f32 = F.dropout(m_f32, p=mlp_drop, training=True)
        return (residual + m_f32).to(dtype), normed_br


class EngramInkling2(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(c)
        self.c["engram_layers"] = tuple(int(x) for x in self.c.get("engram_layers", ()))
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

        self.surface_rows = None
        self.emb_drop = 0.0
        self.mlp_drop = 0.0
        self.engram_drop = 0.0
        self.use_grad_ckpt = bool(self.c.get("grad_ckpt", False))
        self.grad_ckpt_mode = "all" if self.use_grad_ckpt else str(self.c.get("grad_ckpt_mode", "off"))

    def set_dropout(self, emb_drop: float = 0.0, mlp_drop: float = 0.0, engram_drop: float = 0.0):
        self.emb_drop = float(emb_drop)
        self.mlp_drop = float(mlp_drop)
        self.engram_drop = float(engram_drop)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is None:
            return self.embed(ids)
        return lexical.embed(ids, self.embed.weight, self.surface_rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            self.embed.weight.copy_(lexical.fold_weight(self.embed.weight, self.surface_rows))
            self.surface_rows = None

    @torch.no_grad()
    def folded_embed_weight(self) -> torch.Tensor:
        if self.surface_rows is None:
            return self.embed.weight.detach().clone()
        return lexical.fold_weight(self.embed.weight, self.surface_rows)

    def init_weights(self, seed: int = 0):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        D = self.c["hidden"]
        sconv = self.c["sconv_kernel_size"]

        def tn(shape, std):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=std, a=-2.0 * std, b=2.0 * std, generator=g)
            return t

        with torch.no_grad():
            self.embed.weight.copy_(tn(self.embed.weight.shape, 1.0 / math.sqrt(D)))
            self.lm_head.weight.copy_(tn(self.lm_head.weight.shape, 1.0 / math.sqrt(D)))
            self.embed_norm.fill_(1.0)
            self.norm.fill_(1.0)
            self.message_queries.zero_()
            self.final_input_query.zero_()

            for blk in self.layers:
                if blk.attn_res_query is not None:
                    blk.attn_res_query.zero_()
                blk.mlp_res_query.zero_()
                if blk.is_sliding:
                    blk.input_layernorm.fill_(1.0)
                else:
                    blk.q_input_layernorm.fill_(1.0)
                    blk.k_input_layernorm.fill_(1.0)
                    blk.v_input_layernorm.fill_(1.0)
                blk.post_attention_layernorm.fill_(1.0)
                blk.q_scale.fill_(1.0)
                blk.rel_scale.fill_(1.0)

                sconv_init = torch.zeros(sconv, 1, 1)
                sconv_init[-1] = 1.0
                if blk.is_sliding:
                    blk.k_sconv.copy_(sconv_init.expand_as(blk.k_sconv))
                    blk.v_sconv.copy_(sconv_init.expand_as(blk.v_sconv))
                else:
                    blk.k_sconv_static.copy_(sconv_init.expand_as(blk.k_sconv_static))
                    blk.v_sconv_static.copy_(sconv_init.expand_as(blk.v_sconv_static))
                blk.post_attn_sconv.copy_(sconv_init.expand_as(blk.post_attn_sconv))
                blk.post_mlp_sconv.copy_(sconv_init.expand_as(blk.post_mlp_sconv))

                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        m.weight.copy_(tn(m.weight.shape, 1.0 / math.sqrt(m.weight.shape[1])))

                if blk.engram is not None:
                    eng = blk.engram
                    eng.table.copy_(tn(eng.table.shape, 0.02))
                    eng.kv_proj.weight.copy_(tn(eng.kv_proj.weight.shape, 1.0 / math.sqrt(eng.d_eng)))
                    eng.gate_bias.fill_(-1.0)
                    eng.conv_w.copy_(sconv_init.expand_as(eng.conv_w))
                    eng.conv_scale.fill_(0.05)
                    eng.out_scale.fill_(0.05)

    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        emb_head = self.embed.weight.numel() + self.lm_head.weight.numel()
        engram_p = sum(
            p.numel() for blk in self.layers if blk.engram is not None for p in blk.engram.parameters()
        )
        non_emb = total - emb_head
        dense_non_emb = non_emb - engram_p
        ls, le, npass = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        core_p = sum(p.numel() for i in range(ls, le) for p in self.layers[i].parameters())
        logical_dense = dense_non_emb + max(0, npass - 1) * core_p
        return dict(
            total=total,
            embed_plus_head=emb_head,
            dense_non_embed=dense_non_emb,
            logical_dense=logical_dense,
            engram=engram_p,
            non_embed=non_emb,
        )

    def engram_telemetry(self) -> dict:
        out = {}
        for blk in self.layers:
            if blk.engram is not None:
                g = blk.engram.last_gate_mean
                gv = float(g.item()) if isinstance(g, torch.Tensor) else float(g)
                s_rms = float(torch.linalg.vector_norm(blk.engram.out_scale.detach().float()).item() / math.sqrt(self.c["hidden"]))
                out[f"L{blk.layer_idx}_gate"] = round(gv, 4)
                out[f"L{blk.layer_idx}_scale"] = round(s_rms, 4)
        return out

    def _run_block(self, blk: Block, h: torch.Tensor, blocks: list[torch.Tensor], msgs, meta):
        do_ckpt = (
            self.grad_ckpt_mode == "all"
            or self.use_grad_ckpt
            or (self.grad_ckpt_mode == "loop" and blk.is_loop_layer)
        )
        if do_ckpt and self.training and h.requires_grad:
            # Checkpoint block activations cleanly; `blocks` length is small (<= 8)
            n_b = len(blocks)
            has_m = msgs is not None
            m_tensors = tuple(msgs) if has_m else ()

            def _fn(h_in, *rest):
                b_list = list(rest[:n_b])
                m_arg = rest[n_b:] if has_m else None
                out_h, nbr = blk(h_in, b_list, m_arg, meta, self.mlp_drop, self.engram_drop)
                if nbr is None:
                    return out_h
                return out_h, nbr

            res = _grad_ckpt(_fn, h, *blocks, *m_tensors, use_reentrant=False, preserve_rng_state=True)
            if blk.is_block_boundary:
                return res[0], res[1]
            return res, None
        return blk(h, blocks, msgs, meta, self.mlp_drop, self.engram_drop)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0) -> torch.Tensor:
        N = ids.shape[0]
        doc_start, doc_end, pos, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["full_attn_log_scale_n_floor"], self.c["full_attn_log_scale_alpha"]
        )
        eng_hashes = compute_engram_hashes(ids, pos, self.c["engram_table_size"]) if self.c["engram_layers"] else None
        if _HAS_TRITON and ids.is_cuda and N > 0:
            bf, bnf = _InklingTritonAttn.FWD_TILE[0], _InklingTritonAttn.FWD_TILE[1]
            bb, bnb = _InklingTritonAttn.BWD_TILE[0], _InklingTritonAttn.BWD_TILE[1]
            kv_lo_sl_f, _ = _attn_block_bounds(doc_start, doc_end, N, True, self.c["sliding_window_size"], bf, bnf)
            kv_lo_sl_b, q_hi_sl_b = _attn_block_bounds(doc_start, doc_end, N, True, self.c["sliding_window_size"], bb, bnb)
            kv_lo_fu_f, _ = _attn_block_bounds(doc_start, doc_end, N, False, self.c["sliding_window_size"], bf, bnf)
            kv_lo_fu_b, q_hi_fu_b = _attn_block_bounds(doc_start, doc_end, N, False, self.c["sliding_window_size"], bb, bnb)
        else:
            kv_lo_sl_f = kv_lo_sl_b = q_hi_sl_b = kv_lo_fu_f = kv_lo_fu_b = q_hi_fu_b = None
        meta = (
            doc_start, doc_end, log_scale, same1, same2, same3, eng_hashes,
            kv_lo_sl_f, kv_lo_sl_b, q_hi_sl_b, kv_lo_fu_f, kv_lo_fu_b, q_hi_fu_b,
        )

        h = rms_norm_f32(self.embed_tokens(ids), self.embed_norm, self.c["eps"]).to(torch.bfloat16)
        if self.training and self.emb_drop > 0.0:
            h = F.dropout(h, p=self.emb_drop, training=True)

        ls, le, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        n_loop = le - ls

        blocks: list[torch.Tensor] = []
        for i in range(0, ls):
            h, nbr = self._run_block(self.layers[i], h, blocks, None, meta)
            if nbr is not None:
                blocks = [*blocks, nbr]

        prev_blocks = None
        prev_hidden = None
        for p in range(n_passes):
            if p == 0:
                pass_msgs = None
            else:
                pass_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, self.c["eps"])
            pass_blocks = list(blocks)
            pass_h = h
            for offset in range(n_loop):
                layer_idx = ls + offset
                msgs_l = None if pass_msgs is None else pass_msgs[offset].unbind(0)
                pass_h, nbr = self._run_block(self.layers[layer_idx], pass_h, pass_blocks, msgs_l, meta)
                if nbr is not None:
                    pass_blocks = [*pass_blocks, nbr]
            prev_blocks = pass_blocks
            prev_hidden = pass_h

        blocks = prev_blocks
        h = prev_hidden
        for i in range(le, len(self.layers)):
            h, nbr = self._run_block(self.layers[i], h, blocks, None, meta)
            if nbr is not None:
                blocks = [*blocks, nbr]

        h_final = _BLOCK_AR(blocks, h, self.final_input_query, self.c["eps"])
        return rms_norm_f32(h_final, self.norm, self.c["eps"]).to(torch.bfloat16)


# --------------------------------------------------------------------------------------------- Direct BF16 Scoring Head
@torch.no_grad()
def score_head(h: torch.Tensor, weight: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Direct BF16 chunked lm_head scoring (`sr-53/inkling-score-head@80824f6`): 2x smaller output, bitwise exact BPB."""
    W = weight.to(torch.bfloat16)
    if h.shape[0] <= chunk:
        return h @ W.t()
    out = h.new_empty(h.shape[0], W.shape[0])
    for i in range(0, h.shape[0], chunk):
        out[i:i + chunk] = h[i:i + chunk] @ W.t()
    return out


# --------------------------------------------------------------------------------------------- nanotb.score contract
class _M:
    """Single pure-trunk static causal scorer (`test_time_adaptation = False`)."""

    test_time_adaptation = False

    def __init__(self, m: EngramInkling2, tok: CopyTikTok, device):
        self.m = m.eval()
        self.tok = tok
        self.device = device
        self.context = int(m.c["seq_len"])
        self.seq_len = self.context
        self.bos_id = int(tok.bos_id)
        self.eos_id = int(tok.eos_id)
        self._W_bf16 = m.lm_head.weight.detach().to(torch.bfloat16).contiguous()

    def eval(self):
        self.m.eval()
        return self

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, ids) -> str:
        return self.tok.decode(ids)

    decode = detokenize

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids) -> torch.Tensor:
        if isinstance(ids, torch.Tensor):
            t = ids.to(device=self.device, dtype=torch.long)
        else:
            t = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        squeeze_b = False
        if t.dim() == 1:
            t = t.unsqueeze(0)
            squeeze_b = True
        B, T = int(t.shape[0]), int(t.shape[1])
        V = int(self.m.c["vocab"])
        if B == 0 or T == 0:
            out = torch.empty((B, T, V), dtype=torch.bfloat16, device=self.device)
            return out[0] if squeeze_b else out
        cu, mx = doc_boundaries(t, self.eos_id)
        h = self.m.hidden(t.reshape(-1), cu, mx)
        out = score_head(h, self._W_bf16, chunk=4096).view(B, T, V)
        return out[0] if squeeze_b else out


class _EnsembleM:
    """Pure static K-model hybrid arithmetic/geometric log-probability ensemble (`test_time_adaptation = False`)."""

    test_time_adaptation = False

    def __init__(
        self,
        models: list[EngramInkling2],
        weights: list[float],
        tok: CopyTikTok,
        device,
        beta_geo: float = 0.0,
        temp: float = 1.0,
    ):
        self.models = [m.eval() for m in models]
        w_sum = sum(float(w) for w in weights)
        self.weights = [max(float(w) / w_sum, 1e-12) for w in weights]
        self.log_weights = [math.log(w) for w in self.weights]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.temp = max(1e-3, float(temp))
        self.tok = tok
        self.device = device
        self.context = min(int(m.c["seq_len"]) for m in self.models)
        self.seq_len = self.context
        self.bos_id = int(tok.bos_id)
        self.eos_id = int(tok.eos_id)
        self._Ws = [m.lm_head.weight.detach().to(torch.bfloat16).contiguous() for m in self.models]

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, ids) -> str:
        return self.tok.decode(ids)

    decode = detokenize

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids) -> torch.Tensor:
        if isinstance(ids, torch.Tensor):
            t = ids.to(device=self.device, dtype=torch.long)
        else:
            t = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        squeeze_b = False
        if t.dim() == 1:
            t = t.unsqueeze(0)
            squeeze_b = True
        B, T = int(t.shape[0]), int(t.shape[1])
        N = B * T
        V = int(self.models[0].c["vocab"])
        if N == 0:
            out = torch.empty((B, T, V), dtype=torch.float32, device=self.device)
            return out[0] if squeeze_b else out
        cu, mx = doc_boundaries(t, self.eos_id)
        flat = t.reshape(-1)
        hs = [m.hidden(flat, cu, mx) for m in self.models]
        chunk = 4096
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        need_lin = self.beta_geo < 1.0 - 1e-7
        need_geo = self.beta_geo > 1e-7
        log_1mb = math.log(max(1.0 - self.beta_geo, 1e-12)) if (need_lin and need_geo) else 0.0
        log_b = math.log(max(self.beta_geo, 1e-12)) if (need_lin and need_geo) else 0.0
        inv_temp = 1.0 / self.temp
        use_temp = abs(self.temp - 1.0) > 1e-5
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            acc_lin = None
            acc_geo = None
            for h, W, w, lw in zip(hs, self._Ws, self.weights, self.log_weights):
                lg = (h[i:j] @ W.t()).float()
                lp = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
                if need_lin:
                    lpw = lp + lw
                    acc_lin = lpw if acc_lin is None else torch.logaddexp(acc_lin, lpw)
                if need_geo:
                    lpg = lp * w
                    acc_geo = lpg if acc_geo is None else (acc_geo + lpg)
            if need_geo:
                acc_geo = acc_geo - torch.logsumexp(acc_geo, dim=-1, keepdim=True)
            if not need_geo:
                comb = acc_lin
            elif not need_lin:
                comb = acc_geo
            else:
                comb = torch.logaddexp(acc_lin + log_1mb, acc_geo + log_b)
            if use_temp:
                comb = comb * inv_temp
                comb = comb - torch.logsumexp(comb, dim=-1, keepdim=True)
            out[i:j] = comb
        out = out.view(B, T, V)
        return out[0] if squeeze_b else out


def _load_one(cfg: dict, pt_path: str, device) -> EngramInkling2:
    c = dict(CONFIG)
    c.update(cfg)
    c["grad_ckpt"] = False
    m = EngramInkling2(c).to(device)
    sd = torch.load(pt_path, map_location=device, weights_only=True)
    m.load_state_dict(sd, strict=True)
    # Pre-cast only BF16-consumed trunk weights on CUDA at immutable scorer load (sr-53/d93bcf6).
    if torch.device(device).type == "cuda":
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, nn.Linear):
                    mod.weight.data = mod.weight.data.to(torch.bfloat16).contiguous()
            for blk in m.layers:
                if blk.engram is not None:
                    blk.engram.table.data = blk.engram.table.data.to(torch.bfloat16).contiguous()
    m.eval()
    return m


def load(out_dir: str, device):
    tok_path = os.path.join(out_dir, "copy_tokenizer.json")
    if not os.path.isfile(tok_path):
        raise FileNotFoundError(f"Missing copy_tokenizer.json in {out_dir}")
    tok = CopyTikTok.load(tok_path)

    ens_path = os.path.join(out_dir, "ensemble_manifest.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        models = []
        weights = []
        for mem in man["members"]:
            m = _load_one(mem["config"], os.path.join(out_dir, mem["weights"]), device)
            models.append(m)
            weights.append(float(mem.get("weight", 1.0)))
        return _EnsembleM(
            models,
            weights,
            tok,
            device,
            beta_geo=float(man.get("beta_geo", 0.0)),
            temp=float(man.get("temp", 1.0)),
        )

    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    m = _load_one(cfg, os.path.join(out_dir, "model.pt"), device)
    return _M(m, tok, device)
