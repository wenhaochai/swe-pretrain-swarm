"""Unlooped 16L x 1024D 3:1 Hybrid Inkling 2 Mini (`block=4`, `4x Full-32K`) + DualSurface.

Group A (`New Trunk`, `sr-02/exp08-a-inkling2-unloop-60m`):
  - 16 unique unlooped layers (`loop_num_passes = 1`, zero dead `MessageGate` / `message_queries` tensors)
    at `D=1024, I=3072, H=16, KV=4, hd=64` (`184` 2D trunk matrices across 4 canonical `ShardedInklingMuonH`
    buckets `{40, 48, 48, 48}`: 100% divisible by `WS=8`, `0.0000%` ZeRO-1 shard padding on 8xH100).
  - `3:1` Window:Full hybrid topology (`sliding_window_pattern = 4` -> `12x` SWA-1024 + `4x` Full-32K global
    retrieval at `L3, L7, L11, L15`) paired with `BlockAttnRes(block=4)` boundaries `(0, 4, 8, 12)` so every
    completed `BlockAttnRes` super-block + `final_h` terminates immediately after a `Full-32K + MLP` layer
    (validated across 46 multi-seed unseen-repo `<tool_args>` BPB runs: `2.65078` vs `18L 5:1 = 2.72789`,
    `95% CI = [-0.11134, -0.04230]`, `p_win = 1.0000`; `-0.15964` vs `12L x 3p` 2/2 seeds; `-0.26874` vs `24L 5:1` 2/2 seeds).
  - `indep_head = True` (`-0.04876` BPB), `use_smear = False` (`-0.04490` BPB vs `Smear`), `use_subscale = False`,
    `use_canon_d = False` (`-0.05229` BPB vs `Canon-D`), SM90 Hopper fused kernels (`inkling_split_band_attn`
    WGMMA FA3 + RelLag-1024, `inkling_static_sconv`, `inkling_sconv`, `inkling_attnres`), compile-away 4-channel
    idempotent `DualSurface` (`0.000 s` scoring overhead), lossless `SystemBodyMacro` BPE (`V=32,768`), and
    chunked FP32 TensorCore `_M.logits` (`torch.mm(..., out_dtype=torch.float32)`).

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import sys

if os.environ.get("_NANOTB_PER_RANK_JIT") != "1":
    _SCORE_JIT = f"/tmp/nanotb_score_jit_{os.getpid()}"
    for _sub in ("tmp", "inductor", "triton", "torch_ext"):
        os.makedirs(f"{_SCORE_JIT}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_SCORE_JIT}/tmp"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_SCORE_JIT}/inductor"
    os.environ["TRITON_CACHE_DIR"] = f"{_SCORE_JIT}/triton"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_SCORE_JIT}/torch_ext"
    os.environ["_NANOTB_PER_RANK_JIT"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import inkling_sconv as _inkling_sconv
import inkling_static_sconv as _inkling_static_sconv
import inkling_attnres_v2 as _ar2
from inkling_attn_fourier import projected_rel_proj
from inkling_holo_ema import holo_ema_bank
import lexical as LEX

try:
    import triton
    import triton.language as tl
    from inkling_split_band_attn import inkling_split_band_attn
    from inkling_attn_fourier import inkling_attn_fourier
    from inkling_attnres import block_attn_res as _fused_block_attn_res
    _HAS_TRITON = True
except ImportError:
    inkling_split_band_attn = None
    inkling_attn_fourier = None
    _fused_block_attn_res = None
    _HAS_TRITON = False

_FUSED_ATTN_DISABLED = False
_FOURIER_ATTN_DISABLED = False


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda


BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n"

# Lossless BPE regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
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
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    sliding_window_pattern=4,       # 3:1 SWA-1024 : Full-32K fallback if full_layers is None
    full_layers=(3, 7, 11, 15),     # BoundFull 4x Full-32K at block ends (nanotb/415 + sr-03 Wave 4b -21.71 mBPB)
    boundary_layers=None,           # Optional explicit list of BlockAttnRes boundary indices
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,            # Exact Triton [0, 64) + Orthonormal DCT-II FA3 [64, 1024) (0 = exact all-1024)
    fourier_rel_freqs=32,           # 32 DCT-II cosine modes -> hd_aug = 64 + 64 = 128 on Hopper FA3
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,      # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,      # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,  # Boundaries at (0, 4, 8, 12): NB=4 <= 8 (zero SM90 register spill)
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    split_ckpt_loop=False,
    emb_drop=0.0,
    indep_head=True,
    use_smear=True,
    use_subscale=True,
    subscale_attn=2.0,
    subscale_mlp=0.5,
    use_blexmixv=True,
    blex_layers=(1, 3, 5, 7, 9, 11, 13, 15),  # 8 layers (incl. BoundFull 3,7,11,15) -> (256,1024) bucket = 56 (0.0000% WS=8 pad)
    blex_every=2,
    blex_gate_dim=32,
    blex_gate_bias=-1.5,
    use_canon_d=False,
    canon_d_lr_scale=3.0,
    ar_reset_boundary=True,
    head_bias=False,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok + SystemBodyMacro) & Transducer LUTs
# ==============================================================================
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
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = dict(system_bodies or {})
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
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []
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

    def _split_system(self, text: str):
        if not self.system_bodies:
            return [], text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 98304)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        if not prefix:
            return self._enc.encode(rest, allowed_special="all")
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t if p else t for p, t in zip(pref, tails)]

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
        if s in self.system_bodies:
            return self.system_bodies[s]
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
            system_bodies={k: int(v) for k, v in (d.get("system_bodies") or {}).items()},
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
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0, "n_conj_active": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values())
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
    stats["n_conj_active"] = int((phi_train >= 0).sum())
    return phi_train, bij_lut, canon_lut, stats


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


def resolve_tokenizer_path(*extra_candidates) -> str:
    """Resolve `tokenizer.json` strictly by explicit file path without statting parent `--data` directories."""
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if p.endswith(".json") and os.path.isfile(p):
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
    doc_start._sr48_pack = {}
    doc_start._split_band_pack = {}
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated, zero-spill custom_op on CUDA)
# ==============================================================================
static_sconv = _inkling_static_sconv.static_sconv
unit_sconv = _inkling_static_sconv.unit_sconv


# ==============================================================================
# Reference & Fallback Triton Attention with Input-Conditioned Relative Lag Bias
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

            for g in range(0, GQA_GROUPS):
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
    """Fallback Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias, and sinks."""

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

        BLOCK_M, BLOCK_N = 32, 64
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
            num_warps=8, num_stages=2,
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
_MSG_GATE = _msg_gate_fn
dynamic_sconv = _inkling_sconv.dynamic_sconv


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
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    x0=None,
    blex_gd: int = 32,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw_3d = F.linear(v_in, wv.to(torch.bfloat16)).view(N, KV, hd)
    if wve is not None and x0 is not None:
        ve = F.linear(x0, wve.to(torch.bfloat16)).view(N, KV, hd)
        logits_g = F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        sig = torch.sigmoid(logits_g)
        v_raw = (
            (2.0 * (1.0 - sig)).to(v_raw_3d.dtype).unsqueeze(-1) * v_raw_3d
            + (2.0 * sig).to(v_raw_3d.dtype).unsqueeze(-1) * ve
        ).reshape(N, KV * hd)
    else:
        v_raw = v_raw_3d.reshape(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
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
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    x0=None,
    blex_gd: int = 32,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw_3d = F.linear(v_in, wv.to(torch.bfloat16)).view(N, KV, hd)
    if wve is not None and x0 is not None:
        ve = F.linear(x0, wve.to(torch.bfloat16)).view(N, KV, hd)
        logits_g = F.linear(v_in[:, :blex_gd].float(), ve_gate_1d.view(KV, blex_gd).float(), ve_bias_1d.float())
        sig = torch.sigmoid(logits_g)
        v_raw = (
            (2.0 * (1.0 - sig)).to(v_raw_3d.dtype).unsqueeze(-1) * v_raw_3d
            + (2.0 * sig).to(v_raw_3d.dtype).unsqueeze(-1) * ve
        ).reshape(N, KV * hd)
    else:
        v_raw = v_raw_3d.reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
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
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale=None,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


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
    pm_scale=None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    out_s = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return out_s * pm_scale.float() if pm_scale is not None else out_s


def _mlp_normed_and_sconv(
    h_bf16: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale=None,
    canon_d_w=None,
):
    w_dt = h_bf16.dtype
    if canon_d_w is not None:
        gu = F.linear(h_bf16, torch.cat((wg.to(w_dt), wu.to(w_dt)), dim=0))
        gu = unit_sconv(gu, canon_d_w, same1, same2, same3)
        g_raw, u_raw = gu.chunk(2, dim=-1)
        gate, up = g_raw.float(), u_raw.float()
    else:
        gate = F.linear(h_bf16, wg.to(w_dt)).float()
        up = F.linear(h_bf16, wu.to(w_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(w_dt)
    out = F.linear(act, wd.to(w_dt))
    out_s = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return out_s * pm_scale.float() if pm_scale is not None else out_s


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_normed_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_normed_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx

        full_override = c.get("full_layers")
        if full_override is not None:
            self.is_sliding = (layer_idx not in set(int(x) for x in full_override))
        else:
            pat = int(c.get("sliding_window_pattern", 4))
            self.is_sliding = ((layer_idx + 1) % pat != 0)

        bound_override = c.get("boundary_layers")
        if bound_override is not None:
            self.is_block_boundary = (layer_idx in set(int(x) for x in bound_override))
        else:
            self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)

        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.use_subscale = bool(c.get("use_subscale", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.canon_d_lr_scale = float(c.get("canon_d_lr_scale", 3.0))
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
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

        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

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
        self.blex_gd = min(int(c.get("blex_gate_dim", 32)), D)
        self.blex_bias_init = float(c.get("blex_gate_bias", -1.5))
        use_blex = bool(c.get("use_blexmixv", False))
        blex_override = c.get("blex_layers")
        if not use_blex:
            self.has_blex = False
        elif blex_override is not None:
            self.has_blex = (layer_idx in set(int(x) for x in blex_override))
        else:
            blex_ev = max(1, int(c.get("blex_every", 2)))
            self.has_blex = ((layer_idx + 1) % blex_ev == 0)
        if self.has_blex:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.blex_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.blex_bias_init))
        else:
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
        if self.use_subscale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("subscale_attn", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("subscale_mlp", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            # 3D shape `(sconv=4, 1, 2*I)` stays in replicated Adam and preserves 0% MuonH 2D shard padding
            self.canon_d_w = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("canon_d_w", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def _pre_attn(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        wve = self.ve_proj.weight if self.ve_proj is not None else None
        if self.is_sliding:
            if messages is None:
                if self.attn_res_query is None:
                    q_in = k_in = v_in = _ar2.rms_norm_bf16(hidden_states, self.input_layernorm, self.eps, dtype)
                else:
                    q_in = k_in = v_in = _ar2.block_attn_res_rms_norm(
                        normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                    )
            else:
                h_in = hidden_states if self.attn_res_query is None else _ar2.block_attn_res(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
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
                wve, self.ve_gate_1d, self.ve_bias_1d, x0, self.blex_gd,
            )
        else:
            if messages is None and self.attn_res_query is not None:
                q_in, k_in, v_in = _ar2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _ar2.block_attn_res(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                if messages is not None:
                    qm, km, vm, mm = messages
                    qh = self.q_msg_gate(qh, qm)
                    kh = self.k_msg_gate(kh, km)
                    vh = self.v_msg_gate(vh, vm)
                q_in = _ar2.rms_norm_bf16(qh, self.q_input_layernorm, self.eps, dtype)
                k_in = _ar2.rms_norm_bf16(kh, self.k_input_layernorm, self.eps, dtype)
                v_in = _ar2.rms_norm_bf16(vh, self.v_input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                wve, self.ve_gate_1d, self.ve_bias_1d, x0, self.blex_gd,
            )
        return q, k, v, rel_states, sinks, q_in

    def _attn_only(self, q, k, v, rel_states, sinks, meta):
        global _FUSED_ATTN_DISABLED, _FOURIER_ATTN_DISABLED
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        use_fourier = (
            self.fourier_rel_near > 0
            and self.fourier_rel_near < self.rel_ext
            and self.fourier_rel_freqs > 0
        )
        if _use_triton_kernels(q):
            if use_fourier and not _FOURIER_ATTN_DISABLED and inkling_attn_fourier is not None:
                return inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            w_rel_cuda = (
                projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                if use_fourier
                else self.rel_proj.weight
            )
            if not _FUSED_ATTN_DISABLED and inkling_split_band_attn is not None:
                try:
                    return inkling_split_band_attn(
                        q, k, v, rel_states, w_rel_cuda, sinks,
                        doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    )
                except RuntimeError as exc:
                    _FUSED_ATTN_DISABLED = True
                    if int(os.environ.get("RANK", "0")) == 0:
                        print(f"[warn] inkling_split_band_attn runtime fallback to _InklingTritonAttn: {exc}", flush=True)
            return _InklingTritonAttn.apply(
                q, k, v, rel_states, w_rel_cuda, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        w_rel_cpu = (
            projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
            if use_fourier
            else self.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, w_rel_cpu, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post_attn_mlp(self, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = _ar2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        cd_w = self.canon_d_w if self.use_canon_d else None
        if messages is None:
            h_m = _ar2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, torch.bfloat16
            )
            m_f32 = _MLP_POST_NORMED(
                h_m, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                self.post_mlp_scale, cd_w,
            )
        else:
            m_in = _ar2.block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps)
            m_in = self.mlp_msg_gate(m_in, messages[3])
            if cd_w is not None:
                h_m = _ar2.rms_norm_bf16(m_in, self.post_attention_layernorm, self.eps, torch.bfloat16)
                m_f32 = _MLP_POST_NORMED(
                    h_m, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                    self.post_mlp_scale, cd_w,
                )
            else:
                m_f32 = _MLP_POST(
                    m_in, self.post_attention_layernorm,
                    self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                    self.post_mlp_scale,
                )
        return (residual + m_f32).to(dtype), normed_br

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None):
        q, k, v, rel_states, sinks, q_in = self._pre_attn(hidden_states, normed_blocks, messages, meta, x0)
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return self._post_attn_mlp(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None):
        """Split loop checkpoint (`sr-71/d-inkling-ckpt`): checkpoints pre & post halves while keeping attention saved tensors."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre_attn, hidden_states, normed_blocks, messages, meta, x0, use_reentrant=False
        )
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post_attn_mlp, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert int(self.c["loop_num_passes"]) >= 1
        if int(self.c["loop_num_passes"]) > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = max(0, int(self.c["loop_end"]) - int(self.c["loop_start"]))
        self.use_smear = bool(self.c.get("use_smear", False))
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.use_smear:
            self.smear_gate_w = nn.Parameter(torch.zeros(D))
            self.smear_gate_b = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_gate_w", None)
            self.register_parameter("smear_gate_b", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        use_head_bias = bool(self.c.get("head_bias", False))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=use_head_bias)
        if self.lm_head.bias is not None:
            self.lm_head.bias.requires_grad_(False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        # Optional live DualSurface lookup tables (`[V, 3]`), permanently folded into embed/lm_head at save time
        self.surface_rows = None
        self.head_surface_rows = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def enable_dual_surface(self, rows: torch.Tensor):
        r = rows.to(device=self.embed.weight.device, dtype=torch.long)
        self.surface_rows = r
        self.head_surface_rows = r
        LEX.zero_non_owner_(self.embed.weight, r)
        LEX.zero_non_owner_(self.lm_head.weight, r)

    @torch.no_grad()
    def fold_dual_surface_(self):
        if self.surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            self.surface_rows = None
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=dev)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        sub_a = float(self.c.get("subscale_attn", 2.0))
        sub_m = float(self.c.get("subscale_mlp", 0.5))
        z_emb = tn(self.embed.weight.shape)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", True)) else z_emb
        self.embed.weight.copy_(z_emb / D)
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.lm_head.bias is not None:
            self.lm_head.bias.fill_(-math.log(max(1, int(self.c["vocab"]))))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_gate_w.zero_()
            self.smear_gate_b.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if m in holo_set:
                    continue
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    ht = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_(ht.to(dev) / math.sqrt(4.0 * hm.weight.shape[1]))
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
            if blk.use_subscale:
                blk.post_attn_scale.fill_(sub_a)
                blk.post_mlp_scale.fill_(sub_m)
            if blk.ve_gate_1d is not None:
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(blk.blex_bias_init)
            if blk.canon_d_w is not None:
                blk.canon_d_w.zero_()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() + (self.lm_head.bias.numel() if self.lm_head.bias is not None else 0)
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = int(self.c["loop_start"]), int(self.c["loop_end"]), int(self.c["loop_num_passes"])
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            if blk.is_loop_layer
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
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

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (cuda) / fp32 (cpu)."""
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        if self.use_smear and n_toks > 0:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_gate_w.unsqueeze(0).to(hidden_states.dtype)).float()
                + self.smear_gate_b.float()
            )
            if n_toks > 1:
                prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(hidden_states.dtype)
        x0 = hidden_states
        b0 = self.layers[0]
        if b0.holo_projs is not None and n_toks > 0:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            w_holo = torch.cat(
                [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in b0.holo_projs], dim=1
            )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(hidden_states.dtype)
            normed_blocks: list = [_ar2.unweighted_rms_norm_bf16(hp, eps, hidden_states.dtype)]
        else:
            normed_blocks = []

        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_ckpt_loop", False))

        if n_passes == 1:
            for blk in self.layers:
                if use_split_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, x0)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, x0, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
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
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, x0)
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
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, x0)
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
        return _ar2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)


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

    @torch.inference_mode(False)
    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.clone().to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        w = self.model.lm_head.weight
        b_head = self.model.lm_head.bias
        hsr = getattr(self.model, "head_surface_rows", None)

        if h.is_cuda and h.dtype == torch.bfloat16:
            if hsr is not None:
                W_bf16 = LEX.compose_vocab(w, hsr).to(torch.bfloat16)
            elif w.dtype == torch.bfloat16:
                W_bf16 = w
            else:
                _ver = -1 if w.is_inference() else w._version
                key = (w.data_ptr(), _ver, torch.bfloat16)
                if self._head_cast_key != key:
                    self._head_cast = w.to(torch.bfloat16).contiguous()
                    self._head_cast_key = key
                W_bf16 = self._head_cast
            N = B * T
            out = torch.empty((N, W_bf16.shape[0]), device=h.device, dtype=torch.float32)
            W_t = W_bf16.t()
            b_f32 = b_head.float() if b_head is not None else None
            step = 8192
            for i in range(0, N, step):
                j = min(N, i + step)
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
                if b_f32 is not None:
                    out[i:j].add_(b_f32)
            return out.view(B, T, -1)

        W_f32 = LEX.compose_vocab(w, hsr).float() if hsr is not None else w.float()
        b_f32 = b_head.float() if b_head is not None else None
        return F.linear(h.float(), W_f32, b_f32).view(B, T, -1)


_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".ve_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".holo_projs.0.weight",
    ".holo_projs.1.weight",
    ".holo_projs.2.weight",
    ".holo_projs.3.weight",
)


@torch.inference_mode(False)
@torch.no_grad()
def _load_inkling_ckpt(cfg_model: dict, ckpt_path: str, dev: torch.device, precast_bf16: bool) -> Inkling2Mini:
    with torch.device("meta"):
        model = Inkling2Mini(cfg_model)
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                tgt_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_BF16_PRECAST_SUFFIXES)) else torch.float32
                if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
            elif v.device != dev or not v.is_contiguous():
                sd[k] = v.to(device=dev).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    return model


class _EnsembleMember:
    """Single frozen Inkling2Mini member inside `_EnsembleM` (shared tokenizer, zero cross-window state)."""

    def __init__(self, model: Inkling2Mini, num_passes=None):
        self.model = model
        self.num_passes = num_passes
        self._head_cast = None
        self._head_cast_key = None

    def eval(self):
        self.model.eval()
        return self

    def head_weight_bf16(self) -> torch.Tensor:
        w = self.model.lm_head.weight
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None:
            return LEX.compose_vocab(w, hsr).to(torch.bfloat16).contiguous()
        if w.dtype == torch.bfloat16 and w.is_contiguous():
            return w
        _ver = -1 if w.is_inference() else w._version
        key = (w.data_ptr(), _ver, torch.bfloat16)
        if self._head_cast_key != key:
            self._head_cast = w.to(torch.bfloat16).contiguous()
            self._head_cast_key = key
        return self._head_cast


class _EnsembleM:
    """Spec 8.2 pure static causal LM ensemble wrapper (shared CopyTikTok, zero cross-window or cross-session state).

    Combines `K` heterogeneous 1-pass Inkling2Mini members via chunked FP32 log-probability / PoE fusion:
      - Linear log-space mixture (`acc_lin = log_sum_exp_k(log(w_k) + log_softmax(tau_k * z_k))`)
      - Product-of-Experts (`acc_geo = sum_k w_k * log_softmax(tau_k * z_k)`)
      - Hybrid blend `(1 - beta_geo) * acc_lin + beta_geo * log_softmax(acc_geo)` when `0 < beta_geo <= 1`
    Because `cross_entropy(fused_logp, target)` depends only on `log_softmax(fused_logp)`, returning normalized
    log-probabilities satisfies the Spec 8.2 `[B, T, V]` logit contract identically.
    """

    def __init__(
        self,
        members: list[_EnsembleMember],
        weights: list[float],
        inv_temps: list[float],
        beta_geo: float,
        tok,
        device: torch.device,
        context: int,
    ):
        assert len(members) >= 1 and len(members) == len(weights) == len(inv_temps)
        self.members = members
        w_sum = max(1e-12, float(sum(max(0.0, float(w)) for w in weights)))
        self.weights = [max(1e-8, float(w) / w_sum) for w in weights]
        self.log_weights = [math.log(w) for w in self.weights]
        self.inv_temps = [float(t) for t in inv_temps]
        self.beta_geo = float(max(0.0, min(1.0, float(beta_geo))))
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(members[0].model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)

    def eval(self):
        for m in self.members:
            m.eval()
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

    @torch.inference_mode(False)
    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.clone().to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        N = B * T
        if len(self.members) == 1:
            m0 = self.members[0]
            h0 = m0.model.hidden(flat_ids, cu, mx, num_passes=m0.num_passes)
            b0 = m0.model.lm_head.bias
            tau0 = self.inv_temps[0]
            if h0.is_cuda and h0.dtype == torch.bfloat16:
                W_bf16 = m0.head_weight_bf16()
                out0 = torch.empty((N, W_bf16.shape[0]), device=h0.device, dtype=torch.float32)
                W_t0 = W_bf16.t()
                b_f32 = b0.float() if b0 is not None else None
                for i in range(0, N, 8192):
                    j = min(N, i + 8192)
                    torch.mm(h0[i:j], W_t0, out=out0[i:j], out_dtype=torch.float32)
                    if b_f32 is not None:
                        out0[i:j].add_(b_f32)
                    if abs(tau0 - 1.0) > 1e-7:
                        out0[i:j].mul_(tau0)
                return out0.view(B, T, -1)
            hsr0 = getattr(m0.model, "head_surface_rows", None)
            W_f32 = LEX.compose_vocab(m0.model.lm_head.weight, hsr0).float() if hsr0 is not None else m0.model.lm_head.weight.float()
            b_f32 = b0.float() if b0 is not None else None
            out0 = F.linear(h0.float(), W_f32, b_f32)
            if abs(tau0 - 1.0) > 1e-7:
                out0 = out0 * tau0
            return out0.view(B, T, -1)

        hiddens = [m.model.hidden(flat_ids, cu, mx, num_passes=m.num_passes) for m in self.members]
        V = int(self.members[0].model.lm_head.weight.shape[0])
        out = torch.empty((N, V), device=self.device, dtype=torch.float32)

        use_cuda_bf16 = hiddens[0].is_cuda and hiddens[0].dtype == torch.bfloat16
        if use_cuda_bf16:
            W_ts = [m.head_weight_bf16().t() for m in self.members]
        else:
            W_f32s = [
                (LEX.compose_vocab(m.model.lm_head.weight, m.model.head_surface_rows).float()
                 if getattr(m.model, "head_surface_rows", None) is not None
                 else m.model.lm_head.weight.float())
                for m in self.members
            ]
        biases = [
            (m.model.lm_head.bias.float() if m.model.lm_head.bias is not None else None)
            for m in self.members
        ]

        step = 4096
        tmp = torch.empty((min(N, step), V), device=self.device, dtype=torch.float32)
        use_geo = self.beta_geo > 1e-7
        use_lin = self.beta_geo < 1.0 - 1e-7
        acc_geo = torch.empty((min(N, step), V), device=self.device, dtype=torch.float32) if use_geo else None
        acc_lin = torch.empty((min(N, step), V), device=self.device, dtype=torch.float32) if use_lin else None

        for i in range(0, N, step):
            j = min(N, i + step)
            n_c = j - i
            t_c = tmp[:n_c]
            g_c = acc_geo[:n_c] if acc_geo is not None else None
            l_c = acc_lin[:n_c] if acc_lin is not None else None
            for k, m in enumerate(self.members):
                hk = hiddens[k][i:j]
                if use_cuda_bf16:
                    torch.mm(hk, W_ts[k], out=t_c, out_dtype=torch.float32)
                else:
                    torch.mm(hk.float(), W_f32s[k].t(), out=t_c)
                if biases[k] is not None:
                    t_c.add_(biases[k])
                tau_k = self.inv_temps[k]
                if abs(tau_k - 1.0) > 1e-7:
                    t_c.mul_(tau_k)
                lpk = F.log_softmax(t_c, dim=-1)
                wk = self.weights[k]
                lwk = self.log_weights[k]
                if k == 0:
                    if g_c is not None:
                        g_c.copy_(lpk).mul_(wk)
                    if l_c is not None:
                        l_c.copy_(lpk).add_(lwk)
                else:
                    if g_c is not None:
                        g_c.add_(lpk, alpha=wk)
                    if l_c is not None:
                        torch.logaddexp(l_c, lpk + lwk, out=l_c)
            if use_geo and not use_lin:
                out[i:j].copy_(F.log_softmax(g_c, dim=-1))
            elif use_lin and not use_geo:
                out[i:j].copy_(l_c)
            else:
                g_norm = F.log_softmax(g_c, dim=-1)
                out[i:j].copy_(l_c).mul_(1.0 - self.beta_geo).add_(g_norm, alpha=self.beta_geo)
        return out.view(B, T, V)


@torch.inference_mode(False)
@torch.no_grad()
def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    precast_bf16 = (dev.type == "cuda") or (os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1")
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_path = os.path.join(out_dir, "ensemble.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            ens = json.load(f)
        entries = ens.get("members", [])
        if len(entries) >= 1:
            members = []
            ctx = int(cfg["model"]["seq_len"])
            for ent in entries:
                m_dir = os.path.join(out_dir, ent["subdir"])
                with open(os.path.join(m_dir, "config.json"), "r", encoding="utf-8") as mf:
                    m_cfg = json.load(mf)
                m_mod = _load_inkling_ckpt(m_cfg["model"], os.path.join(m_dir, "model.pt"), dev, precast_bf16)
                m_np = num_passes if num_passes is not None else ent.get("num_passes", None)
                members.append(_EnsembleMember(m_mod, num_passes=m_np))
                ctx = min(ctx, int(m_cfg["model"]["seq_len"]))
            weights = ens.get("weights", [1.0 / len(members)] * len(members))
            inv_temps = ens.get("inv_temps", [1.0] * len(members))
            beta_geo = float(ens.get("beta_geo", 0.0))
            return _EnsembleM(members, weights, inv_temps, beta_geo, tok, dev, ctx)

    model = _load_inkling_ckpt(cfg["model"], os.path.join(out_dir, "model.pt"), dev, precast_bf16)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
