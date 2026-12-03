"""Pure-Static Unlooped `16L x 1-pass` Inkling 2 Mini (`D=1024`, 16 unique physical layers, 4x 3:1 cycles) + SM90 FA3-NoPE + Untied `ve_embed` + `AtomBridge` + 2-D Triton Short-Conv + `DualSurface`.

Group B (`sr-44/exp18-b60m-inkling1p-16l-fa3nope-epochgate-ust15`):
  - Architecture: Official Thinking Machines Lab Inkling 2 Mini unlooped trunk (`/opt/start/arch/inkling_2_mini`,
    Apache-2.0) at `D=1024, I=3072, layers=16, H=16, KV=4, hd=64, sconv=4, loop_num_passes=1`, `3:1` Full-32K
    (`full_attn_every=4, full_attn_offset=3`, `n_layers_per_attn_res_block=4`, `0.00%` MuonH bucket padding, `ckpt=0`).
  - Attention (`attn_mode="fa3_rope"`): Native SM90 FlashAttention-3 varlen with Partial-RoPE (`rope_dim_sliding=32`,
    `theta=10000.0`) on SWA-1024 layers and `100% NoPE` (`rope_dim_full=0`) + Inkling `log_scaling` on Full-32K
    layers, plus untied `ve_embed` (`ve_num_slots=4`, 1-to-1 with 4 AttnRes blocks, gated into V) and `<eos>`-isolated
    `{t-1, t-2, t}` `AtomBridge` in `[32:64]` NoPE subspace. Falls back cleanly to PyTorch `_FA2VarlenFallback`
    (CUDA) or `_cpu_varlen_causal_attn` (CPU). Also preserves `attn_mode="rel_bias"` (Group D `InklingAttnFused`).
  - SM90 Kernels:
      1. Native SM90 FlashAttention-3 varlen (`kernels-community/flash-attn3`, v1)
      2. Fused 2-D Triton `inkling_sconv.{static_sconv, dynamic_sconv}` (`0` atomics, deterministic reduction)
      3. Fused SM90 Triton `inkling_attnres.block_attn_res`
  - Pure-static trunk only (`Rule 1`: zero copy/pointer/suffix/cache/TTA heads; `budget.json = {"test_time_adaptation": false}`).
  - Compile-away `DualSurface` (`InSurface` + `SurfHead`) folds bit-exactly (`diff = 0.0`) into `embed.weight` and
    `lm_head.weight` before checkpoint save (`0.000 s` scoring overhead), with meta-device `M.load(..., assign=True)`,
    CUDA-only BF16 trunk precast, isolated `_THIS_DIR` import guard, and FP32 Tensor-Core `torch.mm(..., out_dtype=torch.float32)` scoring logits.
"""
import base64
import inspect
import json
import math
import os
import re
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import lexical as LEX
from short_decode import decode as _short_decode
import inkling_sconv as _INK_SCONV

try:
    import triton  # noqa: F401
    import inkling_attnres as _INK_AR
    from inkling_attn_fused import InklingAttnFused as _InklingTritonAttn
    _InklingTritonAttn.SPLIT_FAR = True
    _HAS_TRITON = True
except ImportError:
    _INK_AR = None
    _InklingTritonAttn = None
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok:
#   1. `[\r\n]+ *\p{N}{1,6}\t` collapses interior `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens.
#   2. Homomorphic RFC-8259 single/double JSON escape & newline+indent isolation.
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
)

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
EOT_TOKEN = "<|eot_id|>"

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
    full_attn_every=4,
    full_attn_offset=0,
    attn_mode="fa3_rope",
    rope_dim_sliding=32,
    rope_dim_full=0,
    rope_theta_sliding=10000.0,
    rope_theta_full=500000.0,
    use_ve=False,
    ve_num_slots=4,
    ve_gate_dim=32,
    ve_gate_bias_init=-2.0,
    ve_init_std=0.25,
    use_atom_bridge=False,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=0,
    emb_drop=0.0,
    use_smear=True,
    indep_head=False,
    use_sublayer_scale=True,
    post_attn_scale_init=2.0,
    post_mlp_scale_init=0.5,
    use_dense_ve=False,
    use_lexmix=False,
    use_q_canon=False,
    use_canon_d=False,
    use_xsa_full=False,
    learn_head_bias=False,
)


# --------------------------------------------------------------------------------------------- CopyTikTok + SystemBodyMacro
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets
    and runtime-discovered whole-system-body macro tokens (`SystemBodyMacro`)."""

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
        ps = [None] * self.vocab_size
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                ps[idx] = s
                char_len[idx] = len(s)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.ps = ps
        self.char_len = char_len
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []

    def _split_system(self, text: str):
        if not self.system_bodies:
            return None
        start = text.find(SYSTEM_HEADER)
        if start < 0 or start > 64:
            return None
        body_start = start + len(SYSTEM_HEADER)
        end = text.find(EOT_TOKEN, body_start)
        if end < 0:
            return None
        macro_id = self.system_bodies.get(text[body_start:end])
        if macro_id is None:
            return None
        return text[:start], macro_id, text[end:]

    def encode(self, text: str) -> list:
        hit = self._split_system(text)
        if hit is None:
            return self._enc.encode(text, allowed_special="all")
        prefix, macro_id, suffix = hit
        prefix_ids = self._enc.encode(prefix, allowed_special="all") if prefix else []
        return prefix_ids + self._header_ids + [macro_id] + self._enc.encode(suffix, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        nt = max(1, int(num_threads))
        if not self.system_bodies or not texts:
            return self._enc.encode_batch(texts, num_threads=nt, allowed_special="all")
        hits = [self._split_system(t) for t in texts]
        if not any(h is not None for h in hits):
            return self._enc.encode_batch(texts, num_threads=nt, allowed_special="all")
        pieces = []
        layout = []
        for idx, hit in enumerate(hits):
            if hit is None:
                layout.append((0, len(pieces), 0, 0))
                pieces.append(texts[idx])
            else:
                prefix, macro_id, suffix = hit
                p_slot = -1
                if prefix:
                    p_slot = len(pieces)
                    pieces.append(prefix)
                s_slot = len(pieces)
                pieces.append(suffix)
                layout.append((1, p_slot, macro_id, s_slot))
        enc_pieces = self._enc.encode_batch(pieces, num_threads=nt, allowed_special="all")
        hdr = self._header_ids
        out = [None] * len(texts)
        for idx, (kind, a, b, c) in enumerate(layout):
            if kind == 0:
                out[idx] = enc_pieces[a]
            else:
                pre_ids = enc_pieces[a] if a >= 0 else []
                out[idx] = pre_ids + hdr + [b] + enc_pieces[c]
        return out

    decode = _short_decode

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
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T]).
    Strictly causal: every element at index t depends only on ids_2d[:, :t]."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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


_ROPE_CACHE: dict = {}


def get_rope_table(max_len: int, head_dim: int, theta: float, device: torch.device):
    alloc_T = max(int(max_len), 32768)
    key = (device.type, device.index if device.type == "cuda" else -1, int(head_dim), float(theta))
    cached = _ROPE_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= alloc_T:
        return cached
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(alloc_T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    pair = (emb.cos().contiguous(), emb.sin().contiguous())
    _ROPE_CACHE[key] = pair
    return pair


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if cos is None or sin is None:
        return x
    r_dim = cos.shape[-1]
    if r_dim <= 0:
        return x
    d = r_dim // 2
    if r_dim == x.shape[-1]:
        xf = x.float()
        rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
        return (xf * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    xr = x[..., :r_dim].float()
    rot = torch.cat([-xr[..., d:], xr[..., :d]], dim=-1)
    x_rot = (xr * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    return torch.cat([x_rot, x[..., r_dim:]], dim=-1)


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, doc_pos, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    if n_tokens == 0:
        z_f = idx.new_zeros((0,), dtype=torch.float32)
        z_m = idx.new_zeros((0, 1), dtype=torch.float32)
        return idx, idx, idx, z_f, z_m, z_m, z_m
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        doc_pos = idx
        same1 = idx.new_ones((max(0, n_tokens - 1), 1), dtype=torch.float32)
        same2 = idx.new_ones((max(0, n_tokens - 2), 1), dtype=torch.float32)
        same3 = idx.new_ones((max(0, n_tokens - 3), 1), dtype=torch.float32)
    else:
        seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = idx - doc_start
        same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
        same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
        same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    return doc_start, doc_end, doc_pos, log_scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- causal short convs
static_sconv = _INK_SCONV.static_sconv
dynamic_sconv = _INK_SCONV.dynamic_sconv
verify_sconv = _INK_SCONV.verify_sconv


def unit_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + unscaled unit residual `x + conv(x)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return (y + xf).to(x.dtype)


def _build_atom_pack(
    ve_slot: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, eps: float
) -> torch.Tensor:
    """Build `<eos>`-isolated `[5, N, KV, 16]` BF16 `(a0, a_{t-1}, b0, b_{t-1}, b_{t-2})` token-identity anchors."""
    N = ve_slot.shape[0]
    a0 = unweighted_rms_norm_f32(ve_slot[..., 32:48], eps).to(torch.bfloat16)
    b0 = unweighted_rms_norm_f32(ve_slot[..., 48:64], eps).to(torch.bfloat16)
    if N > 1:
        s1 = same1[:, :, None].to(torch.bfloat16)
        a_m1 = F.pad(a0[:-1] * s1, (0, 0, 0, 0, 1, 0))
        b_m1 = F.pad(b0[:-1] * s1, (0, 0, 0, 0, 1, 0))
    else:
        a_m1 = torch.zeros_like(a0)
        b_m1 = torch.zeros_like(b0)
    if N > 2:
        s2 = same2[:, :, None].to(torch.bfloat16)
        b_m2 = F.pad(b0[:-2] * s2, (0, 0, 0, 0, 2, 0))
    else:
        b_m2 = torch.zeros_like(b0)
    return torch.stack((a0, a_m1, b0, b_m1, b_m2), dim=0)


# --------------------------------------------------------------------------------------------- SM90 FA3 Varlen Attention
_FA3_CAPS: dict = {}


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int, KV: int, hd: int):
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_CAPS[key] = (None, False, False)
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "/root/.cache/huggingface",
                    "/opt/cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win_arg = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            glob_ok, win_ok = False, False
            try:
                o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
                o = o[0] if isinstance(o, tuple) else o
                torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                glob_ok = True
            except Exception:
                glob_ok = False
            if glob_ok and has_win_arg:
                try:
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(32, 0))
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    win_ok = True
                except Exception:
                    win_ok = False
        _FA3_CAPS[key] = (mod if glob_ok else None, glob_ok, win_ok)
    except Exception:
        _FA3_CAPS[key] = (None, False, False)
    return _FA3_CAPS[key]


class _FA2VarlenFallback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int, window: int):
        wl = int(window - 1) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        ctx.wl = wl
        ctx.wr = wr
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out, lse, dq, dk, dv,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, None, None,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _cpu_varlen_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, window: int):
    """Exact f32-accumulated varlen causal + sliding-window attention fallback for CPU preflight and CPU scoring."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    enable_gqa = q.shape[1] != k.shape[1]
    outs = []
    idx64 = torch.arange(64, device=q.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            q_idx = (t0 + idx64)[:, None]
            k0 = max(0, t0 - window + 1) if window > 0 else 0
            k_idx = torch.arange(k0, t1, device=q.device)[None, :]
            dist = q_idx - k_idx
            mask = dist >= 0
            if window > 0:
                mask = mask & (dist < window)
            ot = F.scaled_dot_product_attention(
                qs[:, :, t0:t1], ks[:, :, k0:t1], vs[:, :, k0:t1],
                attn_mask=mask, enable_gqa=enable_gqa,
            )
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


def _fa3_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window: int,
):
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if q.is_cuda:
        H, KV, hd = q.shape[1], k.shape[1], q.shape[2]
        fa3_mod, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
        if window > 0:
            if fa3_mod is not None and win_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(int(window - 1), 0),
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        else:
            if fa3_mod is not None and glob_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        return _EnsureContigGrad.apply(_FA2VarlenFallback.apply(q, k, v, cu_seqlens, int(max_seqlen), int(window)))
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, int(window))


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


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    """Reference `Inkling2LoopBlockAttentionResidual` (used on CPU or non-64-multiple toy unit-test widths)."""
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


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    """Group D (`sr-71/d-inkling-fast`): fused SM90 Triton `_BlockAttnRes` on CUDA with automatic CPU/toy fallback."""
    nq = 1 if query.ndim == 1 else query.shape[0]
    if (
        _HAS_TRITON
        and _INK_AR is not None
        and partial.is_cuda
        and partial.numel() > 0
        and nq in (1, 3)
        and (partial.shape[-1] % 64 == 0)
    ):
        return _INK_AR.block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (computed once per pass)."""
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
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
_SQRT5 = math.sqrt(5.0)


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
    x0: torch.Tensor = None,
    w_ve: torch.Tensor = None,
    ve_gate: torch.Tensor = None,
    q_sconv_w: torch.Tensor = None,
    same_qkv_in: bool = False,
    w_qkvrs_packed: torch.Tensor = None,
    kv_sconv_packed: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = torch.bfloat16
    if same_qkv_in:
        dq = H * hd
        dkv = KV * hd
        ds = H
        if w_qkvrs_packed is not None and w_qkvrs_packed.dtype == dt:
            w_all = w_qkvrs_packed
        else:
            w_all = torch.cat(
                (wq.to(dt), wk.to(dt), wv.to(dt), wsink.to(dt), wrel.to(dt)),
                dim=0,
            )
        all_out = F.linear(q_in, w_all)
        q_lin = all_out[:, :dq]
        kv_raw = all_out[:, dq:dq + 2 * dkv]
        sinks = all_out[:, dq + 2 * dkv:dq + 2 * dkv + ds].float()
        rel_raw = all_out[:, dq + 2 * dkv + ds:].view(N, H, d_rel)
        if q_sconv_w is not None:
            q_lin = unit_sconv(q_lin, q_sconv_w, same1, same2, same3)
        q = scaled_l2_clip(q_lin.view(N, H, hd), q_scale.view(H, hd), qk_clip)
        if w_ve is not None and x0 is not None and ve_gate is not None:
            k_raw = kv_raw[:, :dkv]
            v_raw = kv_raw[:, dkv:]
            k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
            ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
            g_ve = torch.tanh(F.linear(v_in, ve_gate.squeeze(0).to(dt)).float()).unsqueeze(-1)
            v_raw = (v_raw.float().view(N, KV, hd) + g_ve * ve_val).reshape(N, dkv).to(v_raw.dtype)
            v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        else:
            w_kv_sc = kv_sconv_packed if kv_sconv_packed is not None else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
            kv_conv = static_sconv(kv_raw, w_kv_sc, same1, same2, same3)
            k_conv = kv_conv[:, :dkv].view(N, KV, hd)
            v_conv = kv_conv[:, dkv:].view(N, KV, hd)
        k = l2_clip(k_conv, qk_clip)
        v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_lin = F.linear(q_in, wq.to(dt))
    if q_sconv_w is not None:
        q_lin = unit_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if w_ve is not None and x0 is not None and ve_gate is not None:
        ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
        g_ve = torch.tanh(F.linear(v_in, ve_gate.squeeze(0).to(dt)).float()).unsqueeze(-1)
        v_raw = (v_raw.float().view(N, KV, hd) + g_ve * ve_val).reshape(N, KV * hd).to(v_raw.dtype)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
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
    x0: torch.Tensor = None,
    w_ve: torch.Tensor = None,
    ve_gate: torch.Tensor = None,
    q_sconv_w: torch.Tensor = None,
    w_qsr_packed: torch.Tensor = None,
    ve_gate_1d: torch.Tensor = None,
    ve_bias_1d: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = torch.bfloat16
    dq = H * hd
    ds = H
    ls = log_scale[:, None, None]
    if w_qsr_packed is not None and w_qsr_packed.dtype == dt:
        w_qsr = w_qsr_packed
    else:
        w_qsr = torch.cat((wq.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
    qsr_out = F.linear(q_in, w_qsr)
    q_lin = qsr_out[:, :dq]
    sinks = qsr_out[:, dq:dq + ds].float()
    rel_raw = qsr_out[:, dq + ds:].view(N, H, d_rel)
    if q_sconv_w is not None:
        q_lin = unit_sconv(q_lin, q_sconv_w, same1, same2, same3)
    q_raw = q_lin.view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if w_ve is not None and x0 is not None:
        if ve_gate_1d is not None and ve_bias_1d is not None:
            gd = ve_gate_1d.numel() // KV
            ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd)
            sig = torch.sigmoid(
                F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
            )
            g_ve = (2.0 * sig).to(v_raw.dtype).unsqueeze(-1)
            g_vr = (2.0 * (1.0 - sig)).to(v_raw.dtype).unsqueeze(-1)
            v_raw = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve_val).reshape(N, KV * hd)
        elif ve_gate is not None:
            ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
            g_ve = torch.tanh(F.linear(v_in, ve_gate.squeeze(0).to(dt)).float()).unsqueeze(-1)
            v_raw = (v_raw.float().view(N, KV, hd) + g_ve * ve_val).reshape(N, KV * hd).to(v_raw.dtype)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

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
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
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
    cg_w: torch.Tensor = None,
    cu_w: torch.Tensor = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    w_gu = torch.cat((wg.to(torch.bfloat16), wu.to(torch.bfloat16)), dim=0)
    gate_lin, up_lin = F.linear(h, w_gu).chunk(2, dim=-1)
    if cg_w is not None and cu_w is not None:
        gate = unit_sconv(gate_lin, cg_w, same1, same2, same3).float()
        up = unit_sconv(up_lin, cu_w, same1, same2, same3).float()
    else:
        gate = gate_lin.float()
        up = up_lin.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _apply_atom_bridge_qk(
    q_raw: torch.Tensor,
    k_conv: torch.Tensor,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    H: int,
    KV: int,
):
    if atom_pack is None or atom_q_vp is None or atom_k_vp is None:
        return q_raw, k_conv
    N = q_raw.shape[0]
    G = H // KV
    a0, a_m1, b0, b_m1, b_m2 = atom_pack.float().unbind(0)
    aq = atom_q_vp.float().view(1, KV, G, 3, 1)
    dq_a = (aq[..., 0, :] * a0.unsqueeze(2)).reshape(N, H, 16)
    dq_b = (aq[..., 1, :] * b_m1.unsqueeze(2) + aq[..., 2, :] * b0.unsqueeze(2)).reshape(N, H, 16)
    q_out = torch.cat(
        (
            q_raw[..., :32],
            (q_raw[..., 32:48].float() + dq_a).to(q_raw.dtype),
            (q_raw[..., 48:64].float() + dq_b).to(q_raw.dtype),
        ),
        dim=-1,
    )
    ak = atom_k_vp.float().view(1, KV, 4, 1)
    dk_a = ak[..., 0, :] * a_m1 + ak[..., 1, :] * a0
    dk_b = ak[..., 2, :] * b_m2 + ak[..., 3, :] * b0
    k_out = torch.cat(
        (
            k_conv[..., :32],
            (k_conv[..., 32:48].float() + dk_a).to(k_conv.dtype),
            (k_conv[..., 48:64].float() + dk_b).to(k_conv.dtype),
        ),
        dim=-1,
    )
    return q_out, k_out


def _sliding_attn_pre_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    cos,
    sin,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    ve_tok,
    ve_gw,
    ve_gb,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV)
    q = apply_rope(scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip), cos, sin)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    vf = unweighted_rms_norm_f32(v_conv, eps)
    if ve_tok is not None and ve_gw is not None and ve_gb is not None:
        g_logits = F.linear(v_in[:, :ve_gw.shape[1]].float(), ve_gw.float()) + ve_gb.float().squeeze(-1)
        ve_gate = 2.0 * torch.sigmoid(g_logits).unsqueeze(-1)
        vf = vf + ve_gate * ve_tok.float()
    v = vf.to(q_in.dtype)
    return q, k, v


def _full_attn_pre_rope(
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
    cos,
    sin,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    ve_tok,
    ve_gw,
    ve_gb,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
    x0=None,
    w_ve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV)
    q_clip = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    q = (apply_rope(q_clip, cos, sin).float() * ls).to(q_in.dtype)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    if w_ve is not None and x0 is not None and ve_gate_1d is not None and ve_bias_1d is not None:
        gd = ve_gate_1d.numel() // KV
        ve_val = F.linear(x0, w_ve.to(torch.bfloat16)).view(N, KV, hd)
        sig = torch.sigmoid(
            F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
        )
        g_ve = (2.0 * sig).to(v_raw.dtype).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(v_raw.dtype).unsqueeze(-1)
        v_raw = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve_val).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    vf = unweighted_rms_norm_f32(v_conv, eps)
    if ve_tok is not None and ve_gw is not None and ve_gb is not None:
        g_logits = F.linear(v_in[:, :ve_gw.shape[1]].float(), ve_gw.float()) + ve_gb.float().squeeze(-1)
        ve_gate = 2.0 * torch.sigmoid(g_logits).unsqueeze(-1)
        vf = vf + ve_gate * ve_tok.float()
    v = vf.to(q_in.dtype)
    return q, k, v


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_ROPE = _sliding_attn_pre_rope
_FULL_PRE_ROPE = _full_attn_pre_rope
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_IS_COMPILED = False


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; SM90 FA3/Triton attention & BlockAttnRes run directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _IS_COMPILED
    if _IS_COMPILED:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _SLIDE_PRE_ROPE = torch.compile(_sliding_attn_pre_rope, **kw)
    _FULL_PRE_ROPE = torch.compile(_full_attn_pre_rope, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _IS_COMPILED = True


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", full_every - 1)) % full_every
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx - full_offset) % full_every != 0)
        self.attn_mode = str(c.get("attn_mode", "fa3_rope")).lower()
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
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
        self.ve_gate_dim = min(int(c.get("ve_gate_dim", 32)), D)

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

        if self.use_ve:
            self.n_ve_passes = max(1, int(c["loop_num_passes"])) if self.is_loop_layer else 1
            self.ve_gate_w = nn.Parameter(torch.zeros(self.n_ve_passes, KV, self.ve_gate_dim))
            self.ve_gate_b = nn.Parameter(
                torch.full((self.n_ve_passes, KV, 1), float(c.get("ve_gate_bias_init", -2.0)))
            )
        else:
            self.n_ve_passes = 0
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.use_atom_bridge = bool(c.get("use_atom_bridge", False)) and self.use_ve and hd >= 64
        if self.use_atom_bridge:
            self.n_atom_passes = max(1, int(c["loop_num_passes"])) if self.is_loop_layer else 1
            self.atom_q = nn.Parameter(torch.zeros(self.n_atom_passes, H, 3, dtype=torch.float32))
            self.atom_k = nn.Parameter(torch.zeros(self.n_atom_passes, KV, 4, dtype=torch.float32))
        else:
            self.n_atom_passes = 0
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        if self.attn_mode == "fa3_rope":
            self.sink_proj = None
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None
        else:
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", False))
        self.post_attn_scale_init = float(c.get("post_attn_scale_init", 2.0))
        self.post_mlp_scale_init = float(c.get("post_mlp_scale_init", 0.5))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((1,), self.post_attn_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((1,), self.post_mlp_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.use_dense_ve = bool(c.get("use_dense_ve", False))
        self.use_lexmix = bool(c.get("use_lexmix", False)) and (not self.is_sliding)
        self.lexmix_gd = min(32, D)
        if self.use_lexmix:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.register_parameter("ve_gate", None)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.lexmix_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), -1.5))
        elif self.use_dense_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate = nn.Parameter(torch.zeros(1, KV, D))
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate", None)
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)

        self.use_q_canon = bool(c.get("use_q_canon", False))
        if self.use_q_canon:
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)

        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            self.mlp_gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.mlp_up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_gate_sconv", None)
            self.register_parameter("mlp_up_sconv", None)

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
        normed_blocks: list,
        messages,
        meta,
        pass_idx: int = 0,
        ve_tok=None,
        atom_pack=None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta[:7]
        x0 = meta[7] if len(meta) > 7 else None
        max_seqlen = int(meta[8]) if len(meta) > 8 else 0
        cos_s = meta[9] if len(meta) > 9 else None
        sin_s = meta[10] if len(meta) > 10 else None
        cos_f = meta[11] if len(meta) > 11 else None
        sin_f = meta[12] if len(meta) > 12 else None
        dtype = hidden_states.dtype
        block_residual = hidden_states
        w_ve = self.ve_proj.weight if self.ve_proj is not None else None
        ve_g = self.ve_gate

        if ve_tok is not None and self.ve_gate_w is not None and self.ve_gate_b is not None:
            vp = min(max(int(pass_idx), 0), self.n_ve_passes - 1) if self.is_loop_layer else 0
            ve_gw = self.ve_gate_w[vp]
            ve_gb = self.ve_gate_b[vp]
        else:
            ve_gw = ve_gb = None
        if atom_pack is not None and self.atom_q is not None and self.atom_k is not None:
            ap = min(max(int(pass_idx), 0), self.n_atom_passes - 1) if self.is_loop_layer else 0
            atom_q_vp = self.atom_q[ap]
            atom_k_vp = self.atom_k[ap]
        else:
            atom_q_vp = atom_k_vp = None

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
            if self.attn_mode == "fa3_rope":
                q, k, v = _SLIDE_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    cos_s, sin_s, same1, same2, same3,
                    ve_tok, ve_gw, ve_gb,
                    atom_pack, atom_q_vp, atom_k_vp,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0, w_ve, ve_g, self.q_sconv,
                    messages is None,
                    getattr(self, "_w_qkvrs_packed", None),
                    getattr(self, "_kv_sconv_packed", None),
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
            if self.attn_mode == "fa3_rope":
                q, k, v = _FULL_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    cos_f, sin_f, log_scale, same1, same2, same3,
                    ve_tok, ve_gw, ve_gb,
                    atom_pack, atom_q_vp, atom_k_vp,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                    x0, w_ve, self.ve_gate_1d, self.ve_bias_1d,
                )
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0, w_ve, ve_g, self.q_sconv,
                    getattr(self, "_w_qsr_packed", None),
                    self.ve_gate_1d,
                    self.ve_bias_1d,
                )

        if self.attn_mode == "fa3_rope":
            win_eff = int(self.window) if self.is_sliding else 0
            attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, int(max_seqlen), win_eff)
        elif (
            _HAS_TRITON
            and _InklingTritonAttn is not None
            and q.is_cuda
            and q.numel() > 0
            and q.dtype in (torch.bfloat16, torch.float16)
            and (self.hd & (self.hd - 1)) == 0
            and (self.d_rel & (self.d_rel - 1)) == 0
        ):
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        if self.use_xsa:
            g = self.H // self.KV
            y_g = attn_out.float().view(-1, self.KV, g, self.hd)
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
            attn_out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(attn_out).to(attn_out.dtype)

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()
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
            self.mlp_gate_sconv, self.mlp_up_sconv,
        )
        if self.post_mlp_scale is not None:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, _skip_init: bool = False):
        super().__init__()
        self.c = dict(CONFIG)
        if c is not None:
            self.c.update(c)
        n_passes = int(self.c["loop_num_passes"])
        assert n_passes >= 1
        if n_passes > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert (
                self.c["loop_end"] > self.c["loop_start"]
                and self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
            )
        D = self.c["hidden"]
        num_loop = max(0, self.c["loop_end"] - self.c["loop_start"])
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.use_smear = bool(self.c.get("use_smear", False))
        self.use_ve = bool(self.c.get("use_ve", True))
        self.ve_num_slots = max(1, int(self.c.get("ve_num_slots", 4)))
        self.embed = nn.Embedding(self.c["vocab"], D)
        if self.use_ve:
            self.ve_embed = nn.Embedding(
                self.c["vocab"],
                self.ve_num_slots * int(self.c["kv_heads"]) * int(self.c["head_dim"]),
            )
        else:
            self.ve_embed = None
        self.embed_norm = nn.Parameter(torch.ones(D))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if n_passes > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.learn_head_bias = bool(self.c.get("learn_head_bias", False))
        if self.learn_head_bias:
            self.head_bias = nn.Parameter(torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32), persistent=True)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        if not _skip_init:
            self.init_weights(1337)

    def mark_weights_dirty(self):
        pass

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        if dev.type == "meta":
            return
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        if self.ve_embed is not None:
            self.ve_embed.weight.copy_(tn(self.ve_embed.weight.shape) * float(self.c.get("ve_init_std", 0.25)))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        ve_b_init = float(self.c.get("ve_gate_bias_init", -2.0))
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
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
            if blk.ve_gate_b is not None:
                blk.ve_gate_b.fill_(ve_b_init)
            if blk.atom_q is not None and blk.atom_k is not None:
                blk.atom_q.zero_()
                blk.atom_k.zero_()
                G = blk.H // blk.KV
                aq_v = blk.atom_q.view(blk.n_atom_passes, blk.KV, G, 3)
                # Heads g in {0, 1}: 2-gram + 3-gram induction; g == 2 (when G >= 3): 1-token match; last g: pure semantic
                aq_v[:, :, 0, 0] = 0.35
                aq_v[:, :, 0, 1] = 0.25
                if G >= 2:
                    aq_v[:, :, 1, 0] = 0.35
                    aq_v[:, :, 1, 1] = 0.25
                if G >= 3:
                    aq_v[:, :, 2, 0] = 0.35
                blk.atom_k[:, :, 0] = 0.35
                blk.atom_k[:, :, 2] = 0.25
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            if blk.rel_scale is not None:
                blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(blk.post_attn_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(blk.post_mlp_scale_init)
            if blk.ve_gate is not None:
                blk.ve_gate.zero_()
            if blk.ve_gate_1d is not None:
                blk.ve_gate_1d.zero_()
            if blk.ve_bias_1d is not None:
                blk.ve_bias_1d.fill_(-1.5)
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
            if blk.mlp_gate_sconv is not None:
                blk.mlp_gate_sconv.zero_()
            if blk.mlp_up_sconv is not None:
                blk.mlp_up_sconv.zero_()
        if self.c.get("indep_head", True):
            self.lm_head.weight.copy_(tn(self.lm_head.weight.shape) / math.sqrt(D))

    def reset_parameters(self, seed: int = 1337):
        return self.init_weights(seed)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        ve_emb = self.ve_embed.weight.numel() if self.ve_embed is not None else 0
        head = self.lm_head.weight.numel()
        non_emb = total - emb - ve_emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
        if n_passes > 1 and self.message_queries is not None:
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_numel = self.message_queries.numel()
            logical_non_emb = (
                (non_emb - msg_gate_params - mq_numel)
                + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
            )
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb,
            ve_embed_params=ve_emb,
            lm_head_params=head,
            embed_plus_head_params=emb + ve_emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        if ids.numel() == 0:
            out_dt = torch.bfloat16 if ids.is_cuda else torch.float32
            return torch.empty((0, int(self.c["hidden"])), dtype=out_dt, device=ids.device)
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_tok = int(ids.numel())
        if max_seqlen <= 0 and cu_seqlens.numel() >= 2:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if n_tok > 0 else 0
        doc_start, doc_end, doc_pos, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_mode = str(self.c.get("attn_mode", "fa3_rope")).lower()
        if attn_mode == "fa3_rope":
            hd = int(self.c["head_dim"])
            th_s = float(self.c.get("rope_theta_sliding", 10000.0))
            th_f = float(self.c.get("rope_theta_full", 500000.0))
            r_dim_s = int(self.c.get("rope_dim_sliding", 32))
            r_dim_f = int(self.c.get("rope_dim_full", 0))
            t_cap = max(int(max_seqlen), int(self.c.get("seq_len", 32768)), 1)
            pos64 = doc_pos.long()
            if r_dim_s > 0:
                tab_cs_s = get_rope_table(t_cap, r_dim_s, th_s, ids.device)
                cos_s = tab_cs_s[0].index_select(0, pos64)
                sin_s = tab_cs_s[1].index_select(0, pos64)
            else:
                cos_s = sin_s = None
            if r_dim_f > 0:
                if r_dim_f == r_dim_s and abs(th_f - th_s) < 1e-6:
                    cos_f, sin_f = cos_s, sin_s
                else:
                    tab_cs_f = get_rope_table(t_cap, r_dim_f, th_f, ids.device)
                    cos_f = tab_cs_f[0].index_select(0, pos64)
                    sin_f = tab_cs_f[1].index_select(0, pos64)
            else:
                cos_f = sin_f = None
        else:
            cos_s = sin_s = cos_f = sin_f = None

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        x0 = hidden_states if (bool(self.c.get("use_dense_ve", False)) or bool(self.c.get("use_lexmix", False))) else None
        meta = (
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens,
            x0, int(max_seqlen), cos_s, sin_s, cos_f, sin_f,
        )
        if self.use_smear:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(hidden_states.dtype)).float()
                + self.smear_bias.float()
            )
            if ids.numel() > 1:
                has_prev = F.pad(same1, (0, 0, 1, 0))
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
                g_eff = g_sm * has_prev
                hidden_states = ((1.0 - g_eff) * hidden_states.float() + g_eff * prev_h).to(torch.bfloat16)
            else:
                hidden_states = (hidden_states.float() + 0.0 * g_sm).to(torch.bfloat16)

        if self.use_ve and self.ve_embed is not None:
            KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
            ve_slots = (
                F.embedding(ids, self.ve_embed.weight)
                .to(torch.bfloat16)
                .view(n_tok, self.ve_num_slots, KV, hd)
                .unbind(1)
            )
            if bool(self.c.get("use_atom_bridge", False)) and hd >= 64:
                atom_slots = tuple(_build_atom_pack(vs, same1, same2, eps) for vs in ve_slots)
            else:
                atom_slots = None
        else:
            ve_slots = None
            atom_slots = None

        normed_blocks: list = []

        n_layers = len(self.layers)
        blk_sz = max(1, int(self.c.get("n_layers_per_attn_res_block", 4)))
        ckpt_mode = int(self.c.get("checkpoint_loop", 0)) if torch.is_grad_enabled() else 0
        use_ckpt = (ckpt_mode > 0)
        if n_passes <= 1:
            if ckpt_mode >= 2:
                ls_eff, le_eff = 0, n_layers
            else:
                ls_eff = min(max(0, int(self.c.get("loop_start", 0))), n_layers)
                le_eff = min(max(ls_eff, int(self.c.get("loop_end", 0))), n_layers)
            for li, blk in enumerate(self.layers):
                s_idx = min(li // blk_sz, len(ve_slots) - 1) if ve_slots is not None else 0
                ve_t = ve_slots[s_idx] if ve_slots is not None else None
                at_p = atom_slots[s_idx] if atom_slots is not None else None
                if use_ckpt and (ls_eff <= li < le_eff):
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, 0, ve_t, at_p,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_t, at_p)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            ve_pre = ve_slots[0] if ve_slots is not None else None
            at_pre = atom_slots[0] if atom_slots is not None else None
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_pre, at_pre)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            s_p0 = min(1, len(ve_slots) - 1) if ve_slots is not None else 0
            ve_p0 = ve_slots[s_p0] if ve_slots is not None else None
            at_p0 = atom_slots[s_p0] if atom_slots is not None else None
            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, 0, ve_p0, at_p0,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_p0, at_p0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for pass_idx in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                s_pi = min(1 + pass_idx, len(ve_slots) - 1) if ve_slots is not None else 0
                ve_pi = ve_slots[s_pi] if ve_slots is not None else None
                at_pi = atom_slots[s_pi] if atom_slots is not None else None
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = grad_ckpt(
                            blk, hidden_states, normed_blocks, msgs_i, meta, pass_idx, ve_pi, at_pi,
                            use_reentrant=False, preserve_rng_state=False,
                        )
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, pass_idx, ve_pi, at_pi)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            ve_coda = ve_slots[-1] if ve_slots is not None else None
            at_coda = atom_slots[-1] if atom_slots is not None else None
            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_coda, at_coda)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)


MHGAU = Inkling2Mini


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
# ==============================================================================
class _M:
    """Stateless pure-static causal LM wrapper (`Rule 1`: zero cross-window state, zero TTA)."""

    def __init__(self, model: Inkling2Mini, tok, device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_t_cache = None
        self._w_t_key = None
        self._hb_cache = None
        self._hb_key = None
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        hsr = self.model.head_surface_rows
        has_hsr = (hsr is not None) and (hsr.numel() > 0)
        key = (dtype, W.device, W._version, hsr._version if has_hsr else -1, int(hsr.data_ptr()) if has_hsr else 0)
        if self._w_t_cache is None or self._w_t_key != key:
            W_eff = LEX.compose_vocab(W.detach(), hsr) if has_hsr else W.detach()
            self._w_t_cache = W_eff.to(dtype).t().contiguous()
            self._w_t_key = key
        return self._w_t_cache

    def _get_head_bias(self):
        hb = getattr(self.model, "head_bias", None)
        if hb is None or hb.numel() == 0:
            return None
        key = (hb.device, hb._version, int(hb.data_ptr()))
        if self._hb_key != key:
            hb_f = hb.detach().float()
            self._hb_cache = hb_f.view(1, -1) if bool(hb_f.any().item()) else None
            self._hb_key = key
        return self._hb_cache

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
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        W_t = self._get_head_t(h.dtype)
        hb = self._get_head_bias()
        out = torch.empty((B * T, W_t.shape[1]), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if h.is_cuda and h.dtype == torch.bfloat16:
                try:
                    torch.mm(h[:1], W_t, out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if hb is not None:
                out[i:j].add_(hb)
        return out.view(B, T, -1)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ckpt_path = os.path.join(out_dir, "model.pt")
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    if "head_bias" not in sd:
        sd["head_bias"] = torch.zeros(int(cfg["model"]["vocab"]), dtype=torch.float32, device=dev)
    try:
        with torch.device("meta"):
            model = Inkling2Mini(cfg["model"], _skip_init=True)
        model.load_state_dict(sd, assign=True)
        if any(p.is_meta for p in model.parameters()) or any(
            b is not None and b.is_meta for b in model.buffers()
        ):
            raise RuntimeError("meta tensor left after load_state_dict(assign=True)")
    except Exception:
        model = Inkling2Mini(cfg["model"]).to(dev)
        model.load_state_dict(sd, strict=True)
    model.eval()
    # Zero-diff CUDA inference optimization: pre-cast trunk nn.Linear weights that unconditionally
    # run `.to(torch.bfloat16)` in forward so scoring avoids 240 fp32->bf16 copies per window.
    if dev.type == "cuda":
        _BF16_TRUNK_PROJS = (
            "q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj",
            "sink_proj", "rel_linear", "gate_proj", "up_proj", "down_proj", "ve_proj",
        )
        for blk in model.layers:
            for pname in _BF16_TRUNK_PROJS:
                mod = getattr(blk, pname, None)
                if mod is not None and isinstance(mod, nn.Linear) and mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.attn_mode == "rel_bias" and blk.sink_proj is not None and blk.rel_linear is not None:
                if blk.is_sliding:
                    blk._w_qkvrs_packed = torch.cat(
                        (
                            blk.q_proj.weight.data,
                            blk.k_proj.weight.data,
                            blk.v_proj.weight.data,
                            blk.sink_proj.weight.data,
                            blk.rel_linear.weight.data,
                        ),
                        dim=0,
                    ).contiguous()
                    blk._kv_sconv_packed = torch.cat((blk.k_sconv.data, blk.v_sconv.data), dim=-1).contiguous()
                else:
                    blk._w_qsr_packed = torch.cat(
                        (
                            blk.q_proj.weight.data,
                            blk.sink_proj.weight.data,
                            blk.rel_linear.weight.data,
                        ),
                        dim=0,
                    ).contiguous()
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
