"""Scaled Inkling 2 Mini (dense looped trunk, D=1024, 12 physical -> 24 logical visits) + IsoHomoCopyTikTok (V=32,768).

Group A (`sr-52/inkling2-d3kernels-eq3349`):
  Scaled full-width Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) + Group D H100 exact-equivalence
  kernels (`inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`) on the pure static CopyTikTok + Role-Weighted
  FusedDenseBF16CE + ToolCallMTP + ZeRO-1 NorMuonH + Hyperball-SWA stack, with zero external lookup bonuses or
  test-time-adaptation modules (`ASSIGNMENTS.md` Rule 1).

Scaled D=1024 Inkling 2 Mini Architecture:
  - Looped decoder: 12 physical layers = 3 prelude (0..2, 1x) + 6 middle core (3..8, 3x shared) + 3 coda (9..11, 1x)
    = 24 logical visits per token (2.0x physical depth, matching official 6 + 3*12 + 6 = 48).
  - Hybrid 5:1 sliding/full causal attention: layers 5 and 11 run full 32K document-masked causal attention (4 logical
    visits); the remaining 10 physical layers run 1,024-token sliding-window causal attention (20 logical visits).
  - Full-width GQA (H=16, KV=4, hd=64, H*hd = 1,024 = D): learned Q scale + L2 clip (2*sqrt(64) = 16.0, plus log-position
    scaling above 8,192 on full layers), <eos>-isolated 4-tap causal short conv (static on sliding K/V, dynamic + static
    on full K/V) + L2 clip on K + unweighted RMSNorm on V, input-conditioned relative lag bias (d_rel=16, L2 clip 8.0,
    rel_extent=1,024; no RoPE), per-token attention sink, sigmoid output gate, and post-attn/post-MLP static short convs.
  - Block Attention Residuals (block size 3 -> 4 blocks = 1 + 2 + 1) + cross-pass rank-32 message gates (q, k, v, mlp).
  - Dense Softcapped SwiGLU FFN (inter=3,072, gate_cap=4.0, up_cap=25.0); normed token embedding; untied lm_head.
  - Parameters at V=32,768: 231.37M physical (164.26M non-embedding + 67.11M embed & head) -> 328.52M logical non-emb.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import base64
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import inkling_dyn_sconv as _inkling_sconv
try:
    import inkling_attnres_v2 as _AR2
except ImportError:
    _AR2 = None
import lexical as LEX
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
from inkling_static_sconv import static_sconv

try:
    import triton
    import triton.language as tl
    from inkling_attn_fourier import inkling_attn_fourier
    from inkling_attn_fused import InklingAttnFused, _block_bounds as _sl_block_bounds, inkling_attn_fused
    from inkling_attnres import block_attn_res as _fused_block_attn_res
    from inkling_msg_gate import msg_gate_fused, msg_gate_rms_norm, sliding_qkv_msg_gate_norm
    from inkling_split_band_attn import SplitBandInklingAttn, inkling_split_band_attn
    _HAS_TRITON = True
except ImportError:
    inkling_attn_fourier = None
    InklingAttnFused = None
    _sl_block_bounds = None
    inkling_attn_fused = None
    _fused_block_attn_res = None
    msg_gate_fused = None
    msg_gate_rms_norm = None
    sliding_qkv_msg_gate_norm = None
    SplitBandInklingAttn = None
    inkling_split_band_attn = None
    _HAS_TRITON = False


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def precompute_sliding_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, n_toks: int, window: int, need_bwd: bool):
    """Precompute sliding tile bounds once per packed sequence and seed `doc_start._sr48_pack` for SplitBand Full-32K."""
    BM_f, BN_f, _, _ = InklingAttnFused.FWD_TILE
    sl_fwd, _ = _sl_block_bounds(doc_start, doc_end, n_toks, True, window, BM_f, BN_f)
    if need_bwd:
        BM_b, BN_b, _, _ = InklingAttnFused.BWD_TILE
        sl_bwd = _sl_block_bounds(doc_start, doc_end, n_toks, True, window, BM_b, BN_b)
        kv_lo_bwd, q_hi_bwd = sl_bwd
    else:
        sl_bwd = None
        kv_lo_bwd, q_hi_bwd = None, None
    pack = {}
    near_key = ("near", window, need_bwd, SplitBandInklingAttn.FWD_TILE[:2], SplitBandInklingAttn.BWD_TILE[:2])
    pack[near_key] = (sl_fwd, kv_lo_bwd, q_hi_bwd)
    doc_start._sr48_pack = pack
    doc_start._split_band_pack = {}
    return (sl_fwd, sl_bwd)

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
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
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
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
    fourier_rel_near=0,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=True,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    split_checkpoint_loop=True,
    ckpt_every=1,
    emb_drop=0.0,
    use_head_bias=False,
    use_smear=False,
    use_sublayer_scale=False,
    attn_out_scale_init=1.0,
    mlp_out_scale_init=1.0,
    mlp_down_radius=1.0,
    use_canon_q=False,
    use_canon_mlp=False,
    ngram_orders=(),
    ngram_heads=2,
    ngram_rows=32768,
    ngram_dim=128,
    ngram_inject="source",
    ngram_init_std=0.02,
    ngram_prime_offset=0,
    full_attn_offset=5,
    lexmix_mode="none",
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    logit_softcap="none",
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok) & Transducer / Role Tables
# ==============================================================================
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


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
        system_bodies: dict = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                ps[idx] = s
                char_len[idx] = len(s)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")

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
        if self.system_bodies:
            prefix, rest = self._split_system(text)
            if prefix:
                return prefix + self._enc.encode(rest, allowed_special="all")
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        nt = max(1, int(num_threads))
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=nt, allowed_special="all")
        split = [self._split_system(t) for t in texts]
        encoded = self._enc.encode_batch([rest for _, rest in split], num_threads=nt, allowed_special="all")
        return [prefix + ids if prefix else ids for (prefix, _), ids in zip(split, encoded)]

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        ps = self.ps
        if n == 1:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                return s0
        elif n == 2:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                s1 = ps[int(ids[1])]
                if s1 is not None:
                    return s0 + s1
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
            "system_bodies": self.system_bodies,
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
            system_bodies={str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()},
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
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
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


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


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


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated; `static_sconv` imported from `inkling_static_sconv`)
# ==============================================================================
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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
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


# ==============================================================================
# Triton FlashAttention with Input-Conditioned Relative Lag Bias + Sinks + GQA
# ==============================================================================
if _HAS_TRITON:
    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, SINKS_ptr,
        DOC_START_ptr,
        OUT_ptr, LSE_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        H: tl.constexpr,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        s_ptrs = SINKS_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        m_i = tl.load(s_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        lse = m_i + tl.log(l_i)
        out = acc / l_i[:, None]

        out_ptrs = OUT_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        lse_ptrs = LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_drel_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_START_ptr,
        DQ_ptr, DREL_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)

        lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        dq_acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            has_rel = start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1
            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta_m[:, None])

            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.store(dr_ptrs, ds, mask=in_rel)

            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_ptrs = DQ_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, (dq_acc * sm_scale).to(q.dtype), mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_END_ptr,
        DK_ptr, DV_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HD)
        mask_n = offs_n < N

        de_n = tl.load(DOC_END_ptr + offs_n, mask=mask_n, other=0)
        if IS_SLIDING:
            row_max = tl.where(mask_n, tl.minimum(de_n, offs_n + WINDOW), 0)
            q_end_tok = tl.max(row_max, axis=0)
        else:
            q_end_tok = tl.max(de_n, axis=0)
        q_end_tok = tl.minimum(N, q_end_tok)
        m_block_start = pid_n * BLOCK_N

        k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        k_max_idx = (pid_n + 1) * BLOCK_N - 1
        for start_m in range(m_block_start, q_end_tok, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_end_tok
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            has_rel = start_m < k_max_idx + REL_EXTENT

            for g in tl.static_range(0, GQA_GROUPS):
                h = pid_kv * GQA_GROUPS + g
                q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)
                delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if has_rel:
                    in_rel = valid & (dist < REL_EXTENT)
                    d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_clamp
                    rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                    qk = qk + rel_b

                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])

                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_ptrs = DK_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        dv_ptrs = DV_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        tl.store(dk_ptrs, (dk_acc * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(v.dtype), mask=mask_n[:, None])


class _InklingTritonAttn(torch.autograd.Function):
    """Fused Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias, and sinks."""

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()

        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N, BLOCK_M), H)
        _inkling_attn_fwd_kernel[grid](
            q, k, v, rel_logits, sinks_f,
            doc_start,
            out, lse,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            sinks_f.stride(0),
            N,
            sm_scale,
            H=H, GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        ctx.save_for_backward(q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end)
        ctx.is_sliding = is_sliding
        ctx.window = window
        ctx.rel_ext = rel_ext
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5
        do = dout.to(q.dtype).contiguous()

        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sinks_f.dtype)

        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()
        d_rel_logits = torch.zeros((N, H, ctx.rel_ext), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BLOCK_M, BLOCK_N = 64, 64
        _inkling_attn_bwd_dq_drel_kernel[(triton.cdiv(N, BLOCK_M), H)](
            q, k, v, rel_logits, do, lse, delta,
            doc_start,
            dq, d_rel_logits,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_N), KV)](
            q, k, v, rel_logits, do, lse, delta,
            doc_end,
            dk, dv,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        # Direct cuBLAS TF32/SGEMM reductions replacing generic torch.einsum
        dr_2d = d_rel_logits.view(N * H, ctx.rel_ext)
        rs_2d = rel_states.float().reshape(N * H, -1)
        d_rel_states = torch.mm(dr_2d, rel_proj_w.float()).view_as(rel_states).to(rel_states.dtype)
        d_rel_proj_w = torch.mm(dr_2d.t(), rs_2d).to(rel_proj_w.dtype)
        del d_rel_logits, dr_2d, rs_2d
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks, None, None, None, None, None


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
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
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


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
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
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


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


_BLOCK_AR = _fused_block_attn_res if _HAS_TRITON else _block_attn_res_impl
_MSG_GATE = msg_gate_fused if _HAS_TRITON else _msg_gate_fn
dynamic_sconv = _inkling_sconv.dynamic_sconv


_NGRAM_MULTIPLIERS = (
    1315423911,
    2654435761,
    805459861,
    1640531527,
    97531,
    2246822519,
    3266489917,
    668265263,
)


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _distinct_primes_below(bound: int, count: int) -> list:
    out = []
    cand = max(2, int(bound))
    while len(out) < count:
        if _is_prime_int(cand):
            out.append(cand)
        cand -= 1
    return out


class CausalNgramMemory(nn.Module):
    """`<eos>`-isolated causal hashed multi-order n-gram input memory (`Hydra`, `NextTransformer` #1).

    Strictly causal and document-isolated via `doc_start`: at position `i`, lag `k` reads `ids[i - k]`
    iff `i - doc_start[i] >= k`, else `pad_id = vocab_size`, guaranteeing `0.0` cross-document leakage
    and `0.0` stateless/causal score diff.
    """

    def __init__(self, vocab_size: int, orders: tuple, num_heads: int, num_rows: int, embed_dim: int, prime_offset: int = 0):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(vocab_size)
        self.orders = tuple(int(o) for o in orders)
        self.num_heads = int(num_heads)
        self.embed_dim = int(embed_dim)
        assert self.embed_dim % self.num_heads == 0
        self.head_dim = self.embed_dim // self.num_heads
        total_tables = len(self.orders) * self.num_heads
        p_off = max(0, int(prime_offset))
        primes = _distinct_primes_below(int(num_rows), total_tables + p_off)[p_off:]
        self.table_sizes = tuple(primes)
        self.tables = nn.ModuleList([nn.Embedding(p, self.head_dim) for p in self.table_sizes])

    @property
    def output_dim(self) -> int:
        return len(self.orders) * self.embed_dim

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return ids.new_empty((0, self.output_dim), dtype=torch.bfloat16)
        max_o = max(self.orders)
        pos = torch.arange(N, device=ids.device, dtype=torch.int64)
        ds64 = doc_start.to(torch.int64)
        lags = [ids.to(torch.int64)]
        for k in range(1, max_o):
            shifted = F.pad(lags[0][:-k], (k, 0), value=self.pad_id)
            lags.append(torch.where((pos - ds64) >= k, shifted, self.pad_id))

        outs = []
        t_idx = 0
        for order in self.orders:
            for h in range(self.num_heads):
                mod = self.table_sizes[t_idx]
                acc = torch.zeros_like(lags[0])
                for k in range(order):
                    mult = _NGRAM_MULTIPLIERS[(k + 2 * h + 3 * order) % len(_NGRAM_MULTIPLIERS)] % mod
                    acc = (acc + lags[k] * mult) % mod
                outs.append(self.tables[t_idx](acc))
                t_idx += 1
        return torch.cat(outs, dim=-1)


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


_SQRT5 = math.sqrt(5.0)


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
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
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_canon_w is not None:
        q_raw = (static_sconv(q_raw, q_canon_w, same1, same2, same3).float() * _SQRT5).to(q_raw.dtype)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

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


def _sliding_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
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
    gd: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_canon_w is not None:
        q_raw = (static_sconv(q_raw, q_canon_w, same1, same2, same3).float() * _SQRT5).to(q_raw.dtype)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    ve = F.linear(x0, wve.to(torch.bfloat16))
    g = torch.sigmoid(F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())).unsqueeze(-1)
    v_mix = (2.0 * (1.0 - g) * v_raw.view(N, KV, hd).float() + 2.0 * g * ve.view(N, KV, hd).float()).to(v_in.dtype).view(N, KV * hd)
    v_conv = static_sconv(v_mix, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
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
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_canon_w is not None:
        q_raw = (static_sconv(q_raw, q_canon_w, same1, same2, same3).float() * _SQRT5).to(q_raw.dtype)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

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


def _full_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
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
    gd: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if q_canon_w is not None:
        q_raw = (static_sconv(q_raw, q_canon_w, same1, same2, same3).float() * _SQRT5).to(q_raw.dtype)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    ve = F.linear(x0, wve.to(torch.bfloat16))
    g = torch.sigmoid(F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())).unsqueeze(-1)
    v_mix = (2.0 * (1.0 - g) * v_raw.view(N, KV, hd).float() + 2.0 * g * ve.view(N, KV, hd).float()).to(v_in.dtype).view(N, KV * hd)
    v_conv = dynamic_sconv(v_mix, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    pa_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    if pa_scale is not None:
        out = out * pa_scale.float()
    return out


def _mlp_core_and_sconv(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    mlp_canon_w,
    pm_sconv_w: torch.Tensor,
    pm_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    if mlp_canon_w is not None:
        act = (static_sconv(act, mlp_canon_w, same1, same2, same3).float() * _SQRT5).to(act.dtype)
    out = F.linear(act, wd.to(torch.bfloat16))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale is not None:
        res = res * pm_scale.float()
    return res


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    mlp_canon_w,
    pm_sconv_w: torch.Tensor,
    pm_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    return _mlp_core_and_sconv(
        h, wg, wu, wd, mlp_canon_w, pm_sconv_w, pm_scale, same1, same2, same3, gate_cap, up_cap
    )


_SLIDE_PRE = _sliding_attn_pre
_SLIDE_PRE_LEX = _sliding_attn_pre_lex
_FULL_PRE = _full_attn_pre
_FULL_PRE_LEX = _full_attn_pre_lex
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_core_and_sconv


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; Triton/custom_op kernels run directly."""
    global _SLIDE_PRE, _SLIDE_PRE_LEX, _FULL_PRE, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    try:
        import torch._dynamo as _dyn
        _dyn.config.cache_size_limit = max(64, int(getattr(_dyn.config, "cache_size_limit", 8)))
        if hasattr(_dyn.config, "recompile_limit"):
            _dyn.config.recompile_limit = max(64, int(_dyn.config.recompile_limit))
        if hasattr(_dyn.config, "accumulated_cache_size_limit"):
            _dyn.config.accumulated_cache_size_limit = max(256, int(_dyn.config.accumulated_cache_size_limit))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _SLIDE_PRE_LEX = torch.compile(_sliding_attn_pre_lex, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _FULL_PRE_LEX = torch.compile(_full_attn_pre_lex, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_core_and_sconv, **kw)
    if not _HAS_TRITON:
        _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    """Restore all compiled block hooks back to eager+Triton callables."""
    global _SLIDE_PRE, _SLIDE_PRE_LEX, _FULL_PRE, _FULL_PRE_LEX, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _SLIDE_PRE_LEX = _sliding_attn_pre_lex
    _FULL_PRE = _full_attn_pre
    _FULL_PRE_LEX = _full_attn_pre_lex
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_core_and_sconv
    _MSG_GATE = msg_gate_fused if _HAS_TRITON else _msg_gate_fn


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_off = int(c.get("full_attn_offset", 5)) % 6
        self.is_sliding = ((layer_idx % 6) != full_off)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        has_source0 = bool(c.get("ngram_orders", ())) and str(c.get("ngram_inject", "source")) == "source"
        if layer_idx > 0 or has_source0:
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
        if c.get("use_canon_q", False):
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_canon", None)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        lm_mode = str(c.get("lexmix_mode", "none"))
        if lm_mode == "boundary8":
            self.has_lexmix = ((layer_idx + 1) % 3 == 0)
        elif lm_mode == "full":
            self.has_lexmix = (not self.is_sliding)
        elif lm_mode == "all":
            self.has_lexmix = True
        else:
            self.has_lexmix = False
        if self.has_lexmix:
            self.lexmix_gd = min(int(c.get("lexmix_gate_dim", 32)), D)
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.lexmix_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), float(c.get("lexmix_gate_bias", -1.5))))
        else:
            self.lexmix_gd = 0
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)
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
        if c.get("use_sublayer_scale", False):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_out_scale_init", 1.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_out_scale_init", 1.0))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        if c.get("use_canon_mlp", False):
            self.mlp_canon = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_canon", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
        if messages is None:
            qm = km = vm = mm = None
        else:
            qm, km, vm, mm = messages
        q_in, q, k, v, rel_states, sinks = _block_pre(
            self, hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3, x0
        )
        attn_out = _block_attn(
            self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl
        )
        return _block_post(self, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3)


def _block_pre(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, qm, km, vm, log_scale, same1, same2, same3, x0=None):
    dtype = hidden_states.dtype
    if blk.is_sliding:
        if qm is None and _AR2 is not None:
            q_in = k_in = v_in = _AR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            if qm is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            elif _HAS_TRITON:
                q_in, k_in, v_in = sliding_qkv_msg_gate_norm(
                    h_in, qm, km, vm, blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate,
                    blk.input_layernorm, blk.eps, out_dtype=dtype,
                )
            else:
                q_in = rms_norm_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps).to(dtype)
                k_in = rms_norm_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps).to(dtype)
                v_in = rms_norm_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps).to(dtype)
        if blk.has_lexmix:
            q, k, v, rel_states, sinks = _SLIDE_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale, blk.q_canon,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.lexmix_gd, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale, blk.q_canon,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
    else:
        if qm is None and _AR2 is not None:
            q_in, k_in, v_in = _AR2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm,
                blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if qm is None:
                q_in = rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
                k_in = rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
                v_in = rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
            elif _HAS_TRITON:
                q_in = msg_gate_rms_norm(qh, qm, blk.q_msg_gate, blk.q_input_layernorm, blk.eps, out_dtype=dtype)
                k_in = msg_gate_rms_norm(kh, km, blk.k_msg_gate, blk.k_input_layernorm, blk.eps, out_dtype=dtype)
                v_in = msg_gate_rms_norm(vh, vm, blk.v_msg_gate, blk.v_input_layernorm, blk.eps, out_dtype=dtype)
            else:
                q_in = rms_norm_f32(blk.q_msg_gate(qh, qm), blk.q_input_layernorm, blk.eps).to(dtype)
                k_in = rms_norm_f32(blk.k_msg_gate(kh, km), blk.k_input_layernorm, blk.eps).to(dtype)
                v_in = rms_norm_f32(blk.v_msg_gate(vh, vm), blk.v_input_layernorm, blk.eps).to(dtype)
        if blk.has_lexmix:
            q, k, v, rel_states, sinks = _FULL_PRE_LEX(
                q_in, k_in, v_in, x0,
                blk.q_proj.weight, blk.q_scale, blk.q_canon,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.ve_proj.weight, blk.ve_gate_1d, blk.ve_bias_1d,
                blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.lexmix_gd, blk.qk_clip, blk.rel_clip, blk.eps,
            )
        else:
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                blk.q_proj.weight, blk.q_scale, blk.q_canon,
                blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
                blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
                blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
                log_scale, same1, same2, same3,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            )
    return q_in, q, k, v, rel_states, sinks


def _block_attn(blk: Block, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl):
    use_fourier = (blk.fourier_rel_near > 0) and (blk.fourier_rel_near < blk.rel_ext)
    if _use_triton_kernels(q):
        if use_fourier and inkling_attn_fourier is not None:
            return inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                blk.fourier_rel_near, blk.fourier_rel_freqs,
            )
        if blk.is_sliding:
            return inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, True, blk.window, blk.rel_ext, bounds_sl,
            )
        return inkling_split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, False, blk.window, blk.rel_ext,
        )
    w_rel = (
        _projected_rel_proj(blk.rel_proj.weight, blk.fourier_rel_near, blk.fourier_rel_freqs)
        if use_fourier
        else blk.rel_proj.weight
    )
    return inkling_attn_ref(
        q, k, v, rel_states, w_rel, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _block_post(blk: Block, attn_out, q_in, block_residual, normed_blocks: list, mm, same1, same2, same3):
    dtype = block_residual.dtype
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, blk.post_attn_scale, same1, same2, same3,
    )
    if blk.is_block_boundary:
        if _AR2 is not None:
            normed_br = _AR2.unweighted_rms_norm_bf16(block_residual, blk.eps, dtype)
        else:
            normed_br = unweighted_rms_norm_f32(block_residual, blk.eps).to(dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    if mm is None and _AR2 is not None:
        h_mlp = _AR2.block_attn_res_rms_norm(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
        )
        m_f32 = _MLP_POST_NORMED(
            h_mlp, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.mlp_canon, blk.post_mlp_sconv, blk.post_mlp_scale,
            same1, same2, same3, blk.gate_cap, blk.up_cap,
        )
    else:
        m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        if mm is not None and _HAS_TRITON:
            h_mlp = msg_gate_rms_norm(
                m_in, mm, blk.mlp_msg_gate, blk.post_attention_layernorm, blk.eps, out_dtype=torch.bfloat16
            )
            m_f32 = _MLP_POST_NORMED(
                h_mlp, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.mlp_canon, blk.post_mlp_sconv, blk.post_mlp_scale,
                same1, same2, same3, blk.gate_cap, blk.up_cap,
            )
        else:
            if mm is not None:
                m_in = blk.mlp_msg_gate(m_in, mm)
            m_f32 = _MLP_POST(
                m_in, blk.post_attention_layernorm,
                blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.mlp_canon, blk.post_mlp_sconv, blk.post_mlp_scale,
                same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            )
    return (residual + m_f32).to(dtype), normed_br


def split_checkpoint_block(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None):
    """Split loop checkpointing (`sr-71/d-inkling-ckpt`, `nanotb/311`): checkpoints `_block_pre` and `_block_post`
    while keeping `_block_attn`'s saved `(q, k, v, rel_states, sinks, out, lse)`, cutting attention fwds/step 42 -> 24
    with 0.0 bitwise diff across all losses and gradients.
    """
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
    if messages is None:
        qm = km = vm = mm = None
    else:
        qm, km, vm, mm = messages
    q_in, q, k, v, rel_states, sinks = grad_ckpt(
        _block_pre, blk, hidden_states, normed_blocks, qm, km, vm, log_scale, same1, same2, same3, x0,
        use_reentrant=False,
    )
    attn_out = _block_attn(
        blk, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, bounds_sl, bounds_fl
    )
    return grad_ckpt(
        _block_post, blk, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3,
        use_reentrant=False,
    )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        self.c["ngram_orders"] = tuple(int(o) for o in self.c.get("ngram_orders", ()))
        assert int(self.c["loop_num_passes"]) >= 1
        if int(self.c["loop_num_passes"]) > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.c.get("use_smear", False):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        if self.c["ngram_orders"]:
            self.ngram_mem = CausalNgramMemory(
                self.c["vocab"],
                self.c["ngram_orders"],
                int(self.c.get("ngram_heads", 2)),
                int(self.c.get("ngram_rows", 32768)),
                int(self.c.get("ngram_dim", 128)),
                prime_offset=int(self.c.get("ngram_prime_offset", 0)),
            )
            self.ngram_proj = nn.Linear(self.ngram_mem.output_dim, D, bias=False)
            self.extra_emb_params = [t.weight for t in self.ngram_mem.tables]
            self.extra_muon_params = [self.ngram_proj.weight]
        else:
            self.ngram_mem = None
            self.ngram_proj = None
            self.extra_emb_params = []
            self.extra_muon_params = []
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        if self.c.get("use_head_bias", False):
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.head_bias = None
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def enable_head_bias(self):
        if self.head_bias is None:
            self.register_buffer(
                "head_bias",
                torch.zeros(self.c["vocab"], dtype=torch.float32, device=self.embed.weight.device),
            )

    @torch.no_grad()
    def set_surface_rows(self, rows, zero_non_owner: bool = True, head_rows=None):
        if rows is not None and rows.numel() > 0:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)
            if zero_non_owner:
                LEX.zero_non_owner_(self.embed.weight, self.surface_rows)
        else:
            self.surface_rows = None
        if head_rows is not None and head_rows.numel() > 0:
            self.head_surface_rows = head_rows.to(device=self.lm_head.weight.device, dtype=torch.long)
            if zero_non_owner:
                LEX.zero_non_owner_(self.lm_head.weight, self.head_surface_rows)
        else:
            self.head_surface_rows = None

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
        self.surface_rows = None
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
        self.head_surface_rows = None

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        z_head = tn(self.lm_head.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.head_bias is not None:
            self.head_bias.zero_()

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        a_init = float(self.c.get("attn_out_scale_init", 1.0))
        m_init = float(self.c.get("mlp_out_scale_init", 1.0))
        down_rad = float(self.c.get("mlp_down_radius", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_rad != 1.0:
                blk.down_proj.weight.mul_(down_rad)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.q_canon is not None:
                blk.q_canon.zero_()
            if blk.mlp_canon is not None:
                blk.mlp_canon.zero_()
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(a_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(m_init)
            if blk.ve_gate_1d is not None:
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(float(self.c.get("lexmix_gate_bias", -1.5)))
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

        if self.ngram_mem is not None:
            ng_std = float(self.c.get("ngram_init_std", 0.02))
            for t in self.ngram_mem.tables:
                t.weight.copy_(tn(t.weight.shape) * ng_std)
            self.ngram_proj.weight.copy_(tn(self.ngram_proj.weight.shape) / math.sqrt(self.ngram_proj.weight.shape[1]))

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel() + sum(p.numel() for p in self.extra_emb_params)
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
        if n_passes > 1:
            mq_n = self.message_queries.numel() if self.message_queries is not None else 0
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            logical_non_emb = (non_emb - msg_gate_params - mq_n) + (n_passes - 1) * (loop_layer_params + mq_n)
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            return LEX.embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _use_triton_kernels(ids):
            doc_start._split_band_pack = {}
            _f_near = int(self.c.get("fourier_rel_near", 0))
            if _f_near > 0 and _f_near < int(self.c["rel_extent"]) and inkling_attn_fourier is not None:
                bounds_sl = None
            else:
                bounds_sl = precompute_sliding_bounds(
                    doc_start, doc_end, n_toks, int(self.c["sliding_window_size"]), torch.is_grad_enabled()
                )
            bounds_fl = None
        else:
            bounds_sl = None
            bounds_fl = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl)

        x_emb = self.embed_tokens(ids)
        normed_blocks: list = []
        if self.ngram_mem is not None:
            raw_ng = self.ngram_mem(ids, doc_start)
            ng_norm = _AR2.unweighted_rms_norm_bf16(raw_ng, eps, torch.bfloat16) if _AR2 is not None else unweighted_rms_norm_f32(raw_ng, eps).to(torch.bfloat16)
            mem = F.linear(ng_norm, self.ngram_proj.weight.to(torch.bfloat16))
            if str(self.c.get("ngram_inject", "source")) == "embed":
                x_emb = x_emb.float() + mem.float()
            else:
                normed_blocks = [_AR2.unweighted_rms_norm_bf16(mem, eps, torch.bfloat16) if _AR2 is not None else unweighted_rms_norm_f32(mem, eps).to(torch.bfloat16)]

        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = _AR2.rms_norm_bf16(x_emb, self.embed_norm, eps, torch.bfloat16) if _AR2 is not None else rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        if self.smear_proj is not None and n_toks > 1:
            hf = hidden_states.float()
            prev_h = F.pad(hf[:-1] * same1, (0, 0, 1, 0))
            g_sm = 0.20 * torch.sigmoid((hf * self.smear_proj.float()).sum(dim=-1, keepdim=True) + self.smear_bias.float())
            hidden_states = (hf + g_sm * (prev_h - hf)).to(torch.bfloat16)

        x0 = hidden_states
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_checkpoint_loop", True))

        if n_passes <= 1:
            ckpt_every = max(1, int(self.c.get("ckpt_every", 1)))
            for li, blk in enumerate(self.layers):
                if use_ckpt and (li % ckpt_every == 0):
                    if use_split_ckpt:
                        new_h, nbr = split_checkpoint_block(blk, hidden_states, normed_blocks, None, meta, x0)
                    else:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_split_ckpt:
                    new_h, nbr = split_checkpoint_block(blk, hidden_states, normed_blocks, None, meta, x0)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_split_ckpt:
                        new_h, nbr = split_checkpoint_block(blk, hidden_states, normed_blocks, msgs_i, meta, x0)
                    elif use_ckpt:
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, x0, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        if _AR2 is not None:
            return _AR2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_cast = None
        self._head_cast_key = None
        self._head_bias_cast = None
        self._head_bias_cast_key = None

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
        w = self.model.lm_head.weight
        hs = self.model.head_surface_rows
        if hs is not None and hs.numel() > 0:
            key = (w.data_ptr(), w._version, h.dtype, hs.data_ptr(), hs._version)
            if self._head_cast_key != key:
                w_fold = w.detach().clone()
                LEX.fold_surface_rows_(w_fold, hs)
                self._head_cast = w_fold.to(h.dtype)
                self._head_cast_key = key
            W = self._head_cast
        elif w.dtype == h.dtype:
            W = w
        else:
            key = (w.data_ptr(), w._version, h.dtype)
            if self._head_cast_key != key:
                self._head_cast = w.to(h.dtype)
                self._head_cast_key = key
            W = self._head_cast
        hb = self.model.head_bias
        sc_name = str(self.model.c.get("logit_softcap", "none")).lower()
        if sc_name in ("tanh30", "asym23"):
            raw = F.linear(h, W).float()
            if sc_name == "tanh30":
                z = 30.0 * torch.tanh(raw * (1.0 / 30.0))
            else:
                z = 23.0 * torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
            if hb is not None:
                z = z + hb.float()
            return z.to(h.dtype).view(B, T, -1)
        if hb is not None:
            if hb.dtype == h.dtype:
                B_vec = hb
            else:
                bkey = (hb.data_ptr(), hb._version, h.dtype)
                if self._head_bias_cast_key != bkey:
                    self._head_bias_cast = hb.to(h.dtype)
                    self._head_bias_cast_key = bkey
                B_vec = self._head_bias_cast
            return F.linear(h, W, B_vec).view(B, T, -1)
        return F.linear(h, W).view(B, T, -1)


@torch.no_grad()
def prepare_bf16_eval(model: Inkling2Mini):
    """Pre-casts immutable BF16-only trunk Linear weights once on dedicated static eval scorer (`0.00e+00` diff)."""
    if model.training:
        return model
    targets = []
    if getattr(model, "ngram_proj", None) is not None:
        targets.append(model.ngram_proj)
    for b in model.layers:
        targets.extend(
            getattr(b, k)
            for k in (
                "q_proj", "k_proj", "v_proj", "sink_proj", "rel_linear",
                "o_gate_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            )
        )
        if getattr(b, "ve_proj", None) is not None:
            targets.append(b.ve_proj)
        if not b.is_sliding:
            targets.extend((b.k_sconv_proj, b.v_sconv_proj))
        if b.is_loop_layer:
            targets.extend(
                getattr(b, k).down_proj for k in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate")
            )
    for m in targets:
        if isinstance(m, nn.Linear) and m.bias is None and m.weight.dtype == torch.float32:
            m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=False)
    return model


def load(out_dir: str, device, num_passes=None):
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

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v) and (v.device != dev or v.dtype != torch.float32 or not v.is_contiguous()):
            sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    if dev.type == "cuda":
        prepare_bf16_eval(model)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
