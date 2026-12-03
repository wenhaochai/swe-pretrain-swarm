"""Wide-16L Hopper-FA3 Hybrid Inkling 2 Mini (D=1280, 12x SWA-1024 Partial-RoPE + 4x Full-32K NoPE, MSAR-12 + HydraMem) + IsoHomoCopyTikTok (V=32,768).

Group A (`sr-08/exp12-inkling2-wide16-d1280-fa3rope-msar12-hydra-60m`):
  Faithful scaled unlooped Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) integrated with:
    1. Wide-16L (`D=1280, inter=3840, H=20/KV=5x64`, `0%` NorMuonH shard padding on 8 GPUs) Hopper SM90 WGMMA/TMA FlashAttention-3 (`attn_mode="fa3_rope"`):
       - 12 sliding-window (`W=1024`) layers with 50% Partial-RoPE (`rope_dim_sliding=32`, `theta=10000`),
       - 4 global `Full-32K` retrieval layers (`L3, L7, L11, L15`) with pure NoPE (`rope_dim_full=0`) + fused dynamic causal short-conv (`k=4`) on K/V,
       - Macro-aligned `BlockAttnRes(b=4)` at `[L0, L4, L8, L12]` (`align_full_boundaries=False, reset_boundary=True`, `NB <= 8`) + `BoundaryMSAR-12` (`inkling_msar12`),
       - `SublayerScale(2.0, 0.5)`, Pre-SwiGLU `x0_mlp_anchor(0.08)`, fused packed SM90 `Canon-D SwiGLU` (`inkling_canond_swiglu`), and Canonicalized `HydraMem(n={2,3})` (`QuietAdam`).
    2. Fused SM90 static causal short-conv (`inkling_static_sconv`, `k=4`), fused dynamic short-conv (`inkling_dyn_sconv`),
       and optional fallback `rel_bias` (`inkling_split_band_attn`).
    3. Zero-param proportional `ArgsOnly-LSE0(eps=0.20)` `<tool_args>` log-marginal `head_bias` buffer + pure static Spec 8.2 causal LM (`load(out_dir, device) -> _M`)
       with meta-device fast checkpoint load (`test_time_adaptation = False`).
"""
import base64
import contextlib
import inspect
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

import lexical as LEX
import inkling_canond_swiglu as _canond_swiglu_mod
import inkling_msar12 as _msar12_mod
from inkling_canon_mlp import canon_d_swiglu, canon_d_swiglu_gu
from inkling_fa3_attn import fa3_varlen_sink_attn
from inkling_holo_ema import holo_ema_bank

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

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
    hidden=1280,
    inter=3840,
    layers=16,
    heads=20,
    kv_heads=5,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    full_attn_every=4,
    full_attn_offset=3,
    align_full_boundaries=False,
    reset_boundary=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    x0_mlp_anchor=True,
    x0_mlp_init=0.08,
    n_layers_per_attn_res_block=4,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    indep_head_init=False,
    attn_mode="fa3_rope",
    rope_dim_sliding=32,
    rope_dim_full=0,
    rope_theta_sliding=10000.0,
    rope_theta_full=500000.0,
    use_canon_d=True,
    use_fused_canon_d=True,
    use_canon_ac=False,
    use_holo_ppm=False,
    holo_depth_source=False,
    use_boundary_msar=True,
    use_hydra_mem=True,
    hydra_ngram_ns=(2, 3),
    hydra_table_sizes=(4093, 4099),
    hydra_embed_dim=128,
    hydra_canon_ids=True,
    use_full_xsa=False,
    pack_attn_gate=True,
    use_blexmixv=False,
    use_x0_ve=False,
    use_atom_bridge=False,
    hydra_out_gate=False,
    logit_softcap_mode="none",
    fp32_head_epilogue=False,
    emb_drop=0.0,
    use_head_bias=True,
    use_smear=False,
    logits_fp32=False,
)

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok) & Transducer Conjugate Tables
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
        self.system_bodies = dict(system_bodies or {})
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

    def encode_to_numpy(self, text: str, allowed_special="all") -> np.ndarray:
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special=allowed_special)
                if not prefix:
                    return tail
                out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
                out[:len(prefix)] = prefix
                out[len(prefix):] = tail
                return out
            except UnicodeEncodeError:
                pass
        return np.asarray(prefix + self._enc.encode(rest, allowed_special=allowed_special), dtype=np.uint32)

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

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
            system_bodies={k: int(v) for k, v in (d.get("system_bodies") or {}).items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


CustomTikTok = CopyTikTok
ISO_HOMO_BPE_PAT = ISO_HOMO_COPY_BPE_PAT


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
# Norms, Activations & Document Indexing (Faithful Owner 7-Tuple Meta)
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
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated; patched by Group D kernels)
# ==============================================================================
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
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
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def unit_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Unit-residual 4-tap causal short conv `x + conv4(x)` (`0.0` step-0 identity at `w3 = 0`) for Canon-A / Canon-C."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y + xf).to(x.dtype)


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
    in_dt = torch.bfloat16 if x.is_cuda else x.dtype
    dyn_w = F.linear(dyn_in.to(in_dt), w_proj.to(in_dt)).float().view(N, num_heads, 1, 4)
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
# Triton & Reference Attention (Patched by `inkling_split_band_attn` on GPU)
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
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        d_rel_proj_w = torch.einsum("nhd,nhr->dr", d_rel_logits, rel_states.float()).to(rel_proj_w.dtype)
        del d_rel_logits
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
# Hopper SM90 FlashAttention-3 / FA2 / Exact CPU Varlen Partial-RoPE & NoPE
# ==============================================================================
_ROPE_CACHE: dict = {}
_FA3_CAPS: dict = {}


def get_rope_table(max_len: int, rope_dim: int, theta: float, device: torch.device):
    """Cached FP32 `(cos, sin)` tables of shape `[cap, 1, rope_dim // 2]` (`(None, None)` when `rope_dim <= 0`)."""
    if rope_dim <= 0:
        return None, None
    assert rope_dim % 2 == 0, f"rope_dim must be even, got {rope_dim}"
    cap = max(4096, 1 << max(0, int(max_len) - 1).bit_length())
    key = (device, int(rope_dim), float(theta))
    cached = _ROPE_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= cap:
        return cached
    half = rope_dim // 2
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(rope_dim)))
    pos = torch.arange(cap, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).unsqueeze(1).contiguous()
    sin = torch.sin(freqs).unsqueeze(1).contiguous()
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None) -> torch.Tensor:
    """Apply Partial-RoPE to the leading `2 * cos.shape[-1]` dims of `x` (`[N, H, hd]`) in FP32."""
    if cos is None or sin is None:
        return x
    rot = cos.shape[-1] * 2
    x_rot = x[..., :rot].float()
    x1 = x_rot[..., ::2]
    x2 = x_rot[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    rot_out = torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)
    if rot == x.shape[-1]:
        return rot_out
    return torch.cat((rot_out, x[..., rot:]), dim=-1)


def apply_rope_carrier(
    x: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    carrier: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Partial-RoPE with optional pre-RoPE Fourier lag `carrier` (`[1, KV, rot]`) in FP32."""
    if cos is None or sin is None:
        return x
    rot = cos.shape[-1] * 2
    x_rot = x[..., :rot].float()
    if carrier is not None:
        x_rot = x_rot + carrier.reshape(1, -1, rot).float()
    x1 = x_rot[..., ::2]
    x2 = x_rot[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    rot_out = torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)
    if rot == x.shape[-1]:
        return rot_out
    return torch.cat((rot_out, x[..., rot:]), dim=-1)


_ASYM_SC_ZERO = 23.0 / (1.0 + math.exp(-5.0 / 7.5))


def apply_logit_softcap(logits: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "asym_prebias":
        uf = logits.float()
        return (23.0 * torch.sigmoid((uf + 5.0) * (1.0 / 7.5)) - _ASYM_SC_ZERO).to(logits.dtype)
    return logits


def _mix_post_sconv_ve(
    v_conv: torch.Tensor,
    v_in: torch.Tensor,
    ve_i: torch.Tensor,
    ve_gate_w: torch.Tensor,
    ve_gate_b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    g_tok = torch.tanh(F.linear(v_in.float(), ve_gate_w[0].float())).unsqueeze(-1)
    g_ch = torch.tanh(ve_gate_b[0].float()).unsqueeze(0)
    ve_u = unweighted_rms_norm_f32(ve_i, eps).float()
    return (v_conv.float() + (g_tok + g_ch) * ve_u).to(v_conv.dtype)


def build_atom_pack(
    ve0: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    r0: int,
    eps: float,
):
    N, _KV, hd = ve0.shape
    rem = hd - r0
    qa = rem // 2
    qb = rem - qa
    a0 = unweighted_rms_norm_f32(ve0[:, :, r0 : r0 + qa], eps)
    b0 = unweighted_rms_norm_f32(ve0[:, :, r0 + qa : r0 + qa + qb], eps)
    if N > 1:
        m1 = same1.unsqueeze(-1).to(a0.dtype)
        a1 = F.pad(a0[:-1] * m1, (0, 0, 0, 0, 1, 0))
        b1 = F.pad(b0[:-1] * m1, (0, 0, 0, 0, 1, 0))
    else:
        a1 = torch.zeros_like(a0)
        b1 = torch.zeros_like(b0)
    if N > 2:
        m2 = same2.unsqueeze(-1).to(b0.dtype)
        b2 = F.pad(b0[:-2] * m2, (0, 0, 0, 0, 2, 0))
    else:
        b2 = torch.zeros_like(b0)
    return (r0, qa, qb, a0, a1, b0, b1, b2)


def _apply_atom_bridge_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    atom_pack: tuple,
    atom_q_vp: torch.Tensor,
    atom_k_vp: torch.Tensor,
):
    r0, qa, qb, a0, a1, b0, b1, b2 = atom_pack
    H, KV = q.shape[1], k.shape[1]
    G = H // KV
    qg = atom_q_vp.float()
    kg = atom_k_vp.float()
    if G > 1:
        a0_q = a0.float().repeat_interleave(G, dim=1)
        b0_q = b0.float().repeat_interleave(G, dim=1)
        b1_q = b1.float().repeat_interleave(G, dim=1)
    else:
        a0_q, b0_q, b1_q = a0.float(), b0.float(), b1.float()
    qa_add = qg[:, :, 0:1] * a0_q
    qb_add = qg[:, :, 1:2] * b0_q + qg[:, :, 2:3] * b1_q
    q_tail = torch.cat([qa_add, qb_add], dim=-1)
    q_out = torch.cat([q[..., :r0], (q[..., r0 : r0 + qa + qb].float() + q_tail).to(q.dtype)], dim=-1)

    ka_add = kg[:, :, 0:1] * a1.float() + kg[:, :, 1:2] * a0.float()
    kb_add = kg[:, :, 2:3] * b2.float() + kg[:, :, 3:4] * b1.float()
    k_tail = torch.cat([ka_add, kb_add], dim=-1)
    k_out = torch.cat([k[..., :r0], (k[..., r0 : r0 + qa + qb].float() + k_tail).to(k.dtype)], dim=-1)
    return q_out, k_out


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.contiguous()


def get_fa3_caps(H: int, KV: int, hd: int):
    """Offline-safe Hopper SM90 (`major == 9`) `kernels-community/flash-attn3` fwd+bwd capability probe."""
    if not torch.cuda.is_available():
        return None, False, False
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability(dev_idx)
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
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win_arg = "window_size" in sig.parameters
        dev = torch.device("cuda", dev_idx)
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
    """64-padded exact FP32-accumulated varlen causal + sliding-window attention (`causal_max_diff == 0.0`)."""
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
) -> torch.Tensor:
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
                    q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                    causal=True, window_size=(int(window - 1), 0),
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        else:
            if fa3_mod is not None and glob_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                    causal=True,
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        return _EnsureContigGrad.apply(_FA2VarlenFallback.apply(q, k, v, cu_seqlens, int(max_seqlen), int(window)))
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, int(window))


# ==============================================================================
# Block Attention Residual & Cross-Pass Message Gate (`sr-55` in-place `out.add_`)
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    """`Inkling2LoopBlockAttentionResidual` reference (overridden on GPU by `inkling_attnres.block_attn_res`)."""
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
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (`sr-55` in-place accumulation)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)) if not torch.is_grad_enabled() else (
            out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
        )
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    in_dt = torch.bfloat16 if h.is_cuda else h.dtype
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(in_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(in_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(in_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_impl
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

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


# ==============================================================================
# Block Pre/Post Sublayers & Looped Decoder
# ==============================================================================
def _blend_blexmixv(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wve: torch.Tensor,
    ve_gate: torch.Tensor,
    ve_bias: torch.Tensor,
    KV: int,
    hd: int,
) -> torch.Tensor:
    N = v_in.shape[0]
    in_dt = v_in.dtype
    g_dim = ve_gate.shape[-1]
    ve_raw = F.linear(x0, wve.to(in_dt))
    sig = torch.sigmoid(F.linear(v_in[:, :g_dim].float(), ve_gate[0].float(), ve_bias.float()))
    v_mix = (
        (2.0 * (1.0 - sig))[..., None] * v_raw.float().view(N, KV, hd)
        + (2.0 * sig)[..., None] * ve_raw.float().view(N, KV, hd)
    )
    return v_mix.reshape(N, KV * hd).to(in_dt)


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
    x0: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    pack_gemms: bool = True,
    canon_a_w: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    shared_qkv = (q_in is k_in) and (k_in is v_in)
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
        if shared_qkv:
            k_in = v_in = q_in
        else:
            k_in = unit_sconv(k_in, canon_a_w, same1, same2, same3)
            v_in = unit_sconv(v_in, canon_a_w, same1, same2, same3)
    if pack_gemms:
        qsr = F.linear(q_in, torch.cat((wq.to(in_dt), wsink.to(in_dt), wrel.to(in_dt)), dim=0))
        q_raw_2d, sinks_raw, rel_raw_2d = qsr.split((H * hd, H, H * d_rel), dim=-1)
        q = scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)
        sinks = sinks_raw.float()
        rel_states = scaled_l2_clip(rel_raw_2d.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
    else:
        q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
        q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        sinks = F.linear(q_in, wsink.to(in_dt)).float()
        rel_raw = F.linear(q_in, wrel.to(in_dt)).view(N, H, d_rel)
        rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)

    if pack_gemms and (k_in is v_in) and (wve is None):
        kv_raw = F.linear(k_in, torch.cat((wk.to(in_dt), wv.to(in_dt)), dim=0))
        k_raw, v_raw = kv_raw.chunk(2, dim=-1)
    else:
        k_raw = F.linear(k_in, wk.to(in_dt))
        v_raw = F.linear(v_in, wv.to(in_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    if wve is not None and x0 is not None and ve_gate is not None and ve_bias is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0, wve, ve_gate, ve_bias, KV, hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)
    return q, k, v, rel_states, sinks, q_in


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
    x0: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    pack_gemms: bool = True,
    canon_a_w: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
    ls = log_scale[:, None, None]
    if pack_gemms:
        qsr = F.linear(q_in, torch.cat((wq.to(in_dt), wsink.to(in_dt), wrel.to(in_dt)), dim=0))
        q_raw_2d, sinks_raw, rel_raw_2d = qsr.split((H * hd, H, H * d_rel), dim=-1)
        q = (scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
        sinks = sinks_raw.float()
        rel_states = (scaled_l2_clip(rel_raw_2d.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(in_dt)
    else:
        q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
        q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
        sinks = F.linear(q_in, wsink.to(in_dt)).float()
        rel_raw = F.linear(q_in, wrel.to(in_dt)).view(N, H, d_rel)
        rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(in_dt)

    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(in_dt))
    if wve is not None and x0 is not None and ve_gate is not None and ve_bias is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0, wve, ve_gate, ve_bias, KV, hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)
    return q, k, v, rel_states, sinks, q_in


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
    cos_sl: torch.Tensor | None,
    sin_sl: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
    x0: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    pack_gemms: bool = True,
    canon_a_w: torch.Tensor | None = None,
    wo_gate: torch.Tensor | None = None,
    wsink: torch.Tensor | None = None,
    k_carrier: torch.Tensor | None = None,
    ve_i: torch.Tensor | None = None,
    ve_gate_w: torch.Tensor | None = None,
    ve_gate_b: torch.Tensor | None = None,
    atom_pack: tuple | None = None,
    atom_q_vp: torch.Tensor | None = None,
    atom_k_vp: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    shared_qkv = (q_in is k_in) and (k_in is v_in)
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
        if shared_qkv:
            k_in = v_in = q_in
        else:
            k_in = unit_sconv(k_in, canon_a_w, same1, same2, same3)
            v_in = unit_sconv(v_in, canon_a_w, same1, same2, same3)
    o_gate_raw = None
    sinks = None
    if pack_gemms and shared_qkv:
        if wo_gate is not None and wsink is not None:
            qkvos = F.linear(
                q_in,
                torch.cat((wq.to(in_dt), wk.to(in_dt), wv.to(in_dt), wo_gate.to(in_dt), wsink.to(in_dt)), dim=0),
            )
            q_raw_2d, k_raw, v_raw, o_gate_raw, sinks_raw = qkvos.split((H * hd, KV * hd, KV * hd, H * hd, H), dim=-1)
            sinks = sinks_raw.float()
        elif wo_gate is not None:
            qkvo = F.linear(
                q_in,
                torch.cat((wq.to(in_dt), wk.to(in_dt), wv.to(in_dt), wo_gate.to(in_dt)), dim=0),
            )
            q_raw_2d, k_raw, v_raw, o_gate_raw = qkvo.split((H * hd, KV * hd, KV * hd, H * hd), dim=-1)
        elif wsink is not None:
            qkvs = F.linear(
                q_in,
                torch.cat((wq.to(in_dt), wk.to(in_dt), wv.to(in_dt), wsink.to(in_dt)), dim=0),
            )
            q_raw_2d, k_raw, v_raw, sinks_raw = qkvs.split((H * hd, KV * hd, KV * hd, H), dim=-1)
            sinks = sinks_raw.float()
        else:
            qkv = F.linear(q_in, torch.cat((wq.to(in_dt), wk.to(in_dt), wv.to(in_dt)), dim=0))
            q_raw_2d, k_raw, v_raw = qkv.split((H * hd, KV * hd, KV * hd), dim=-1)
    else:
        q_raw_2d = F.linear(q_in, wq.to(in_dt))
        k_raw = F.linear(k_in, wk.to(in_dt))
        v_raw = F.linear(v_in, wv.to(in_dt))
        if wsink is not None:
            sinks = F.linear(q_in, wsink.to(in_dt)).float()
    if wve is not None and x0 is not None and ve_gate is not None and ve_bias is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0, wve, ve_gate, ve_bias, KV, hd)
    if pack_gemms:
        kv_conv = static_sconv(
            torch.cat((k_raw, v_raw), dim=-1),
            torch.cat((k_sconv_w, v_sconv_w), dim=-1),
            same1, same2, same3,
        )
        k_conv_2d, v_conv_2d = kv_conv.chunk(2, dim=-1)
        k_conv = k_conv_2d.view(N, KV, hd)
        v_conv = v_conv_2d.view(N, KV, hd)
    else:
        k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
        v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_i is not None and ve_gate_w is not None and ve_gate_b is not None:
        v_conv = _mix_post_sconv_ve(v_conv, v_in, ve_i, ve_gate_w, ve_gate_b, eps)
    q = apply_rope(scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip), cos_sl, sin_sl)
    k = apply_rope_carrier(l2_clip(k_conv, qk_clip), cos_sl, sin_sl, k_carrier)
    if atom_pack is not None and atom_q_vp is not None and atom_k_vp is not None:
        q, k = _apply_atom_bridge_qk(q, k, atom_pack, atom_q_vp, atom_k_vp)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)
    return q, k, v, sinks, q_in, o_gate_raw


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
    cos_fl: torch.Tensor | None,
    sin_fl: torch.Tensor | None,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
    x0: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    canon_a_w: torch.Tensor | None = None,
    pack_gemms: bool = True,
    wo_gate: torch.Tensor | None = None,
    wsink: torch.Tensor | None = None,
    ve_i: torch.Tensor | None = None,
    ve_gate_w: torch.Tensor | None = None,
    ve_gate_b: torch.Tensor | None = None,
    atom_pack: tuple | None = None,
    atom_q_vp: torch.Tensor | None = None,
    atom_k_vp: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    if canon_a_w is not None:
        q_in = unit_sconv(q_in, canon_a_w, same1, same2, same3)
    ls = log_scale[:, None, None]
    o_gate_raw = None
    sinks = None
    if pack_gemms and wo_gate is not None and wsink is not None:
        qos = F.linear(q_in, torch.cat((wq.to(in_dt), wo_gate.to(in_dt), wsink.to(in_dt)), dim=0))
        q_raw_2d, o_gate_raw, sinks_raw = qos.split((H * hd, H * hd, H), dim=-1)
        q_raw = q_raw_2d.view(N, H, hd)
        sinks = sinks_raw.float()
    elif pack_gemms and wo_gate is not None:
        qo = F.linear(q_in, torch.cat((wq.to(in_dt), wo_gate.to(in_dt)), dim=0))
        q_raw_2d, o_gate_raw = qo.split((H * hd, H * hd), dim=-1)
        q_raw = q_raw_2d.view(N, H, hd)
        if wsink is not None:
            sinks = F.linear(q_in, wsink.to(in_dt)).float()
    elif pack_gemms and wsink is not None:
        qs = F.linear(q_in, torch.cat((wq.to(in_dt), wsink.to(in_dt)), dim=0))
        q_raw_2d, sinks_raw = qs.split((H * hd, H), dim=-1)
        q_raw = q_raw_2d.view(N, H, hd)
        sinks = sinks_raw.float()
    else:
        q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
        if wsink is not None:
            sinks = F.linear(q_in, wsink.to(in_dt)).float()
    q_clip = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
    q = apply_rope(q_clip, cos_fl, sin_fl)

    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos_fl, sin_fl)
    if atom_pack is not None and atom_q_vp is not None and atom_k_vp is not None:
        q, k = _apply_atom_bridge_qk(q, k, atom_pack, atom_q_vp, atom_k_vp)

    v_raw = F.linear(v_in, wv.to(in_dt))
    if wve is not None and x0 is not None and ve_gate is not None and ve_bias is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0, wve, ve_gate, ve_bias, KV, hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_i is not None and ve_gate_w is not None and ve_gate_b is not None:
        v_conv = _mix_post_sconv_ve(v_conv, v_in, ve_i, ve_gate_w, ve_gate_b, eps)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)
    return q, k, v, sinks, q_in, o_gate_raw


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor | None = None,
    o_gate_raw: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    gate = (
        torch.sigmoid(o_gate_raw.float())
        if o_gate_raw is not None
        else torch.sigmoid(F.linear(q_in, wo_gate.to(in_dt)).float())
    )
    gated = (attn_out.reshape(N, -1).float() * gate).to(in_dt)
    proj = F.linear(gated, wo.to(in_dt))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    if pa_scale is not None:
        out = out * pa_scale.float()
    return out


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    canon_d_w: torch.Tensor | None,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: torch.Tensor | None = None,
    pack_gemms: bool = True,
    canon_c_w: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    act_dt = torch.bfloat16 if mlp_in_f32.is_cuda else mlp_in_f32.dtype
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    if canon_c_w is not None:
        h = unit_sconv(h, canon_c_w, same1, same2, same3)
    if canon_d_w is not None:
        if canon_d_w.shape[0] == 4 and doc_start is not None:
            I = wg.shape[0]
            if pack_gemms:
                gu_raw = F.linear(h, torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0))
                act = _canond_swiglu_mod.canond_swiglu_packed(
                    gu_raw, canon_d_w[:, 0, :I], canon_d_w[:, 0, I:], doc_start, gate_cap, up_cap
                ).to(act_dt)
            else:
                g_raw = F.linear(h, wg.to(act_dt))
                u_raw = F.linear(h, wu.to(act_dt))
                act = _canond_swiglu_mod.canond_swiglu(
                    g_raw, u_raw, canon_d_w[:, 0, :I], canon_d_w[:, 0, I:], doc_start, gate_cap, up_cap
                ).to(act_dt)
        elif pack_gemms:
            gu = F.linear(h, torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0))
            act = canon_d_swiglu_gu(gu, canon_d_w, same1, same2, same3, gate_cap, up_cap).to(act_dt)
        else:
            gate = F.linear(h, wg.to(act_dt))
            up = F.linear(h, wu.to(act_dt))
            act = canon_d_swiglu(gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap).to(act_dt)
    else:
        if pack_gemms:
            gu = F.linear(h, torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0)).float()
            gate, up = gu.chunk(2, dim=-1)
        else:
            gate = F.linear(h, wg.to(act_dt)).float()
            up = F.linear(h, wu.to(act_dt)).float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale is not None:
        res = res * pm_scale.float()
    return res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_ROPE = _sliding_attn_pre_rope
_FULL_PRE_ROPE = _full_attn_pre_rope
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv

class _ModGlobalsProxy:
    """Proxy over `globals()` so `.patch(_SELF_MOD)` works even when `nanotb.score` loads `model.py` without inserting into `sys.modules`."""
    def __getattr__(self, k: str):
        try:
            return globals()[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v):
        globals()[k] = v


_SELF_MOD = _ModGlobalsProxy()

# Apply all Group D/A H100 exact-equivalence SM90 kernel patches before `compile_blocks()`
if _HAS_TRITON:
    import inkling_attnres as _inkling_attnres
    import inkling_dyn_sconv as _inkling_dyn_sconv
    import inkling_static_sconv as _inkling_static_sconv
    import inkling_split_band_attn as _inkling_split_band_attn
    import inkling_ckpt as _inkling_ckpt

    _BLOCK_AR = _inkling_attnres.block_attn_res
    _inkling_dyn_sconv.patch(_SELF_MOD)
    _inkling_static_sconv.patch(_SELF_MOD)
    _inkling_split_band_attn.patch(_SELF_MOD)
    _inkling_ckpt.patch(_SELF_MOD)
else:
    _inkling_ckpt = None


def patch_pre_only_ckpt():
    """Retains MLP (`_post`) activations and checkpoints only attention pre-projections (`_pre`) (`84.3%` fewer replay GEMMs)."""
    if _inkling_ckpt is not None:
        _inkling_ckpt.patch_pre_only(_SELF_MOD)


def patch_split_ckpt():
    """Checkpoints both `_pre` and `_post` around non-checkpointed attention."""
    if _inkling_ckpt is not None:
        _inkling_ckpt.patch(_SELF_MOD)


def unpatch_split_ckpt():
    """Restores standard full-block loop checkpointing if `run_peak_gpu_preflight` needs extra VRAM margin."""
    if _inkling_ckpt is not None:
        _inkling_ckpt.unpatch(_SELF_MOD)


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton/FA3 attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _SLIDE_PRE_ROPE = torch.compile(_sliding_attn_pre_rope, **kw)
    _FULL_PRE_ROPE = torch.compile(_full_attn_pre_rope, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def eager_blocks():
    """Temporarily run uncompiled block helpers during `@torch.no_grad()` mid-run eval & calibration,
    eliminating the `~10.5s` Inductor `grad_mode=False` specialization stall (`sr-01` `#f222cdd`).
    """
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _SLIDE_PRE_ROPE = _sliding_attn_pre_rope
    _FULL_PRE_ROPE = _full_attn_pre_rope
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", full_every - 1)) % full_every
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        if bool(c.get("align_full_boundaries", False)):
            self.is_block_boundary = (layer_idx == 0) or (not self.is_sliding)
        else:
            self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.reset_boundary = bool(c.get("reset_boundary", True))
        self.pack_gemms = bool(c.get("pack_gemms", True))
        self.pack_attn_gate = bool(c.get("pack_attn_gate", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))
        self.attn_out_scale_init = float(c.get("attn_out_scale_init", 2.0))
        self.mlp_out_scale_init = float(c.get("mlp_out_scale_init", 0.5))
        self.use_x0_mlp_anchor = bool(c.get("x0_mlp_anchor", False))
        self.x0_mlp_init = float(c.get("x0_mlp_init", 0.08))
        self.use_full_xsa = bool(c.get("use_full_xsa", False)) and (not self.is_sliding)
        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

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
        blk_sz = int(c["n_layers_per_attn_res_block"])
        ve_stride = max(1, blk_sz // 2) if blk_sz >= 4 else max(1, blk_sz)
        ve_rem = full_offset % ve_stride
        self.has_blexmixv = bool(c.get("use_blexmixv", False)) and (
            ((layer_idx % ve_stride) == ve_rem) or (not self.is_sliding)
        )
        if self.has_blexmixv:
            g_dim = min(32, max(8, D // 4))
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            # 3D `(1, KV, g_dim)` keeps `ve_gate` out of 2D MuonH and routes it to `fast_lr_scale` Adam
            self.ve_gate = nn.Parameter(torch.zeros(1, KV, g_dim))
            self.ve_bias = nn.Parameter(torch.full((KV,), -1.5))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate", None)
            self.register_parameter("ve_bias", None)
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
        self.attn_mode = str(c.get("attn_mode", "rel_bias"))
        self.is_fa3 = self.attn_mode in ("fa3_rope", "fa3_carrier")
        r_sl = int(c.get("rope_dim_sliding", hd // 2))
        if self.attn_mode == "fa3_rope":
            self.sink_proj = None
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None
            self.register_parameter("k_carrier", None)
        elif self.attn_mode == "fa3_carrier":
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None
            if self.is_sliding and r_sl > 0:
                self.k_carrier = nn.Parameter(torch.zeros(1, KV, r_sl))
            else:
                self.register_parameter("k_carrier", None)
        else:
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)
            self.register_parameter("k_carrier", None)
        self.use_x0_ve = bool(c.get("use_x0_ve", False))
        if self.use_x0_ve:
            self.w_ve = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, D))
            self.ve_gate_b = nn.Parameter(torch.zeros(1, KV, hd))
        else:
            self.w_ve = None
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)
        self.use_atom_bridge = bool(c.get("use_atom_bridge", False)) and self.use_x0_ve
        if self.use_atom_bridge:
            self.atom_q_vp = nn.Parameter(torch.zeros(1, H, 3))
            self.atom_k_vp = nn.Parameter(torch.zeros(1, KV, 4))
        else:
            self.register_parameter("atom_q_vp", None)
            self.register_parameter("atom_k_vp", None)
        if bool(c.get("use_canon_ac", False)):
            self.canon_a = nn.Parameter(torch.zeros(sconv, 1, D))
            self.canon_c = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("canon_a", None)
            self.register_parameter("canon_c", None)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.attn_out_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.mlp_out_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)
        if self.use_x0_mlp_anchor:
            self.x0_mlp_gate = nn.Parameter(torch.tensor([self.x0_mlp_init], dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gate", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        if bool(c.get("use_canon_d", False)):
            if bool(c.get("use_fused_canon_d", True)):
                self.canon_d = nn.Parameter(torch.zeros(4, 1, 2 * I))
            else:
                self.canon_d = nn.Parameter(torch.zeros(1, 3, 2 * I))
        else:
            self.register_parameter("canon_d", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward_pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        _doc_start, _doc_end, log_scale, same1, same2, same3, _cu_seqlens, x0, rope_meta = meta
        dtype = hidden_states.dtype
        wve = self.ve_proj.weight if self.has_blexmixv else None
        x0_ve = x0 if self.has_blexmixv else None
        wo_g = self.o_gate_proj.weight if (self.pack_gemms and self.pack_attn_gate) else None
        wsink_fa3 = self.sink_proj.weight if (self.attn_mode == "fa3_carrier" and self.sink_proj is not None) else None
        ve_all = rope_meta[5] if len(rope_meta) > 5 else None
        atom_pack = rope_meta[6] if (len(rope_meta) > 6 and self.use_atom_bridge) else None
        ve_i = ve_all[:, self.layer_idx] if (self.use_x0_ve and ve_all is not None) else None
        o_gate_raw = None

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            if self.is_fa3:
                _max_seqlen_eff, cos_sl, sin_sl, _cos_fl, _sin_fl = rope_meta[:5]
                q, k, v, sinks, q_in, o_gate_raw = _SLIDE_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    cos_sl, sin_sl,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                    x0_ve, wve, self.ve_gate, self.ve_bias, self.pack_gemms,
                    self.canon_a, wo_g, wsink_fa3, self.k_carrier,
                    ve_i, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                )
                rel_states = None
            else:
                q, k, v, rel_states, sinks, q_in = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0_ve, wve, self.ve_gate, self.ve_bias, self.pack_gemms,
                    self.canon_a,
                )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            if self.is_fa3:
                _max_seqlen_eff, _cos_sl, _sin_sl, cos_fl, sin_fl = rope_meta[:5]
                q, k, v, sinks, q_in, o_gate_raw = _FULL_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    cos_fl, sin_fl,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                    x0_ve, wve, self.ve_gate, self.ve_bias,
                    self.canon_a, self.pack_gemms, wo_g, wsink_fa3,
                    ve_i, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                )
                rel_states = None
            else:
                q, k, v, rel_states, sinks, q_in = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    x0_ve, wve, self.ve_gate, self.ve_bias, self.pack_gemms,
                    self.canon_a,
                )
        return q, k, v, rel_states, sinks, q_in, o_gate_raw

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _log_scale, _same1, _same2, _same3, cu_seqlens, _x0, rope_meta = meta
        if self.attn_mode == "fa3_rope":
            max_seqlen_eff = rope_meta[0]
            win_eff = int(self.window) if self.is_sliding else 0
            out = _fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen_eff, win_eff)
        elif self.attn_mode == "fa3_carrier":
            max_seqlen_eff = rope_meta[0]
            win_eff = int(self.window) if self.is_sliding else 0
            out = fa3_varlen_sink_attn(q, k, v, sinks, cu_seqlens, max_seqlen_eff, win_eff, _EnsureContigGrad.apply)
        elif _HAS_TRITON and q.is_cuda:
            out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_full_xsa and out.shape[0] > 0:
            N_t = out.shape[0]
            G_q = self.H // self.KV
            out_f = out.float().view(N_t, self.KV, G_q, self.hd)
            v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
            out = (out_f - (out_f * v_hat).sum(dim=-1, keepdim=True) * v_hat).view(N_t, self.H, self.hd).to(out.dtype)
        return out

    def forward_post(self, attn_out, q_in, o_gate_raw, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, _doc_end, _log_scale, same1, same2, same3, _cu_seqlens, x0, _rope_meta = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale, o_gate_raw,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.use_boundary_msar and self.msar_w12 is not None:
                u_msar = _msar12_mod.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            else:
                normed_br_msar = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            normed_br_msar = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        if self.x0_mlp_gate is not None and x0 is not None:
            m_in = m_in + self.x0_mlp_gate.float() * x0.float()
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.canon_d, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale, self.pack_gemms, self.canon_c, doc_start,
        )
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in, o_gate_raw = self.forward_pre(
            hidden_states, normed_blocks, messages, meta
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, o_gate_raw, hidden_states, normed_blocks, messages, meta)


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
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_weight = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_weight", None)
            self.register_parameter("smear_bias", None)
        self.use_hydra_mem = bool(self.c.get("use_hydra_mem", False))
        self.use_hydra_canon_ids = bool(self.c.get("hydra_canon_ids", True))
        self.use_hydra_out_gate = bool(self.c.get("hydra_out_gate", False)) and self.use_hydra_mem
        self.use_x0_ve = bool(self.c.get("use_x0_ve", False))
        self.use_atom_bridge = bool(self.c.get("use_atom_bridge", False)) and self.use_x0_ve
        self._eval_w_ve_cat = None
        V = int(self.c["vocab"])
        if self.use_hydra_mem:
            self.hydra_ngram_ns = tuple(int(n) for n in self.c.get("hydra_ngram_ns", (2, 3)))
            self.hydra_table_sizes = tuple(int(sz) for sz in self.c.get("hydra_table_sizes", (4093, 4099)))
            assert len(self.hydra_ngram_ns) == len(self.hydra_table_sizes)
            h_ed = int(self.c.get("hydra_embed_dim", 128))
            self.hydra_embeds = nn.ModuleList([nn.Embedding(sz, h_ed) for sz in self.hydra_table_sizes])
            self.hydra_proj = nn.Linear(len(self.hydra_ngram_ns) * h_ed, D, bias=False)
            self.hydra_gate = nn.Parameter(torch.zeros(D))
            if self.use_hydra_out_gate:
                self.hydra_gate_out = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("hydra_gate_out", None)
            self.register_buffer("hydra_id_map", torch.arange(V, dtype=torch.int32))
        else:
            self.hydra_ngram_ns = ()
            self.hydra_table_sizes = ()
            self.hydra_embeds = None
            self.hydra_proj = None
            self.register_parameter("hydra_gate", None)
            self.register_parameter("hydra_gate_out", None)
            self.register_buffer("hydra_id_map", None, persistent=False)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.use_holo_ppm = bool(self.c.get("use_holo_ppm", False))
        self.holo_depth_source = bool(self.c.get("holo_depth_source", False)) and self.use_holo_ppm
        if self.use_holo_ppm:
            self.layers[0].holo_proj = nn.Linear(4 * D, D, bias=False)
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("holo_gate", None)
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

        # Training-only compile-away DualSurface row tables (cleared to None after save-time fold)
        self.surface_rows = None
        self.in_surface_rows = None
        self.head_surface_rows = None
        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.head_bias = None

    def set_surface_rows(self, in_rows=None, head_rows=None):
        self.surface_rows = in_rows
        self.in_surface_rows = in_rows
        self.head_surface_rows = head_rows
        if in_rows is not None and not self.embed.weight.is_meta:
            LEX.zero_non_owner_(self.embed.weight.data, in_rows)
        if head_rows is not None and not self.lm_head.weight.is_meta:
            LEX.zero_non_owner_(self.lm_head.weight.data, head_rows)

    @torch.no_grad()
    def fold_surface_into_weights(self):
        if self.surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
        self.surface_rows = None
        self.in_surface_rows = None
        self.head_surface_rows = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def set_hydra_id_map(self, id_map_1d):
        if self.use_hydra_mem and self.hydra_id_map is not None and id_map_1d is not None:
            src = torch.as_tensor(id_map_1d, dtype=torch.int32, device=self.hydra_id_map.device)
            assert src.numel() == self.hydra_id_map.numel()
            self.hydra_id_map.copy_(src)

    def effective_lm_head_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        w = self.lm_head.weight
        if self.head_surface_rows is not None:
            w = LEX.compose_vocab(w, self.head_surface_rows)
        return w.to(dtype) if (dtype is not None and w.dtype != dtype) else w

    def _compute_hydra_mem(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        eps: float,
        act_dt: torch.dtype,
    ) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            z0 = torch.empty((0, int(self.c["hidden"])), device=ids.device, dtype=act_dt)
            return z0, z0.float()
        tok = (
            self.hydra_id_map.index_select(0, ids).to(torch.int64)
            if (self.use_hydra_canon_ids and self.hydra_id_map is not None)
            else ids.to(torch.int64)
        )
        v1 = F.pad(same1, (0, 0, 1, 0)) if N > 1 else torch.zeros((N, 1), device=ids.device, dtype=torch.float32)
        v2 = F.pad(same2, (0, 0, 2, 0)) if N > 2 else torch.zeros((N, 1), device=ids.device, dtype=torch.float32)
        v3 = F.pad(same3, (0, 0, 3, 0)) if N > 3 else torch.zeros((N, 1), device=ids.device, dtype=torch.float32)
        v1_i = v1.squeeze(-1).to(torch.int64)
        v2_i = v2.squeeze(-1).to(torch.int64)
        v3_i = v3.squeeze(-1).to(torch.int64)
        prev1 = (F.pad(tok[:-1], (1, 0)) * v1_i) if N > 1 else torch.zeros_like(tok)
        prev2 = (F.pad(tok[:-2], (2, 0)) * v2_i) if N > 2 else torch.zeros_like(tok)
        prev3 = (F.pad(tok[:-3], (3, 0)) * v3_i) if N > 3 else torch.zeros_like(tok)
        parts = []
        for n, sz, emb in zip(self.hydra_ngram_ns, self.hydra_table_sizes, self.hydra_embeds):
            if n == 2:
                h = ((tok * 1000003 + prev1 * 1000033) & 0x7FFFFFFFFFFFFFFF) % sz
                parts.append(emb(h).float() * v1)
            elif n == 3:
                h = ((tok * 1000003 + prev1 * 1000033 + prev2 * 1000037) & 0x7FFFFFFFFFFFFFFF) % sz
                parts.append(emb(h).float() * v2)
            elif n == 4:
                h = ((tok * 1000003 + prev1 * 1000033 + prev2 * 1000037 + prev3 * 1000039) & 0x7FFFFFFFFFFFFFFF) % sz
                parts.append(emb(h).float() * v3)
            else:
                raise ValueError(f"Unsupported hydra ngram order n={n}")
        mem_h = unweighted_rms_norm_f32(torch.cat(parts, dim=-1), eps).to(act_dt)
        mem_proj = F.linear(mem_h, self.hydra_proj.weight.to(act_dt))
        mem_norm = unweighted_rms_norm_f32(mem_proj, eps)
        mem_in = (mem_norm * torch.tanh(self.hydra_gate.float())).to(act_dt)
        return mem_in, mem_norm

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head_init", False)) else z_emb
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.surface_rows is not None:
            LEX.zero_non_owner_(self.embed.weight.data, self.surface_rows)
        if self.head_surface_rows is not None:
            LEX.zero_non_owner_(self.lm_head.weight.data, self.head_surface_rows)
        if self.head_bias is not None:
            self.head_bias.zero_()

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_weight.zero_()
            self.smear_bias.fill_(-2.0)
        if self.use_hydra_mem:
            g_hy = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 8803)
            for emb_hy in self.hydra_embeds:
                t_hy = torch.empty(emb_hy.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(t_hy, 0.0, 1.0, -3.0, 3.0, generator=g_hy)
                emb_hy.weight.copy_(t_hy * 0.02)
            t_hp = torch.empty(self.hydra_proj.weight.shape, device=self.embed.weight.device)
            nn.init.trunc_normal_(t_hp, 0.0, 1.0, -3.0, 3.0, generator=g_hy)
            self.hydra_proj.weight.copy_(t_hp / math.sqrt(self.hydra_proj.weight.shape[1]))
            self.hydra_gate.zero_()
            if self.hydra_gate_out is not None:
                self.hydra_gate_out.zero_()
            self.hydra_id_map.copy_(
                torch.arange(int(self.c["vocab"]), dtype=torch.int32, device=self.embed.weight.device)
            )
        if self.holo_gate is not None:
            self.holo_gate.zero_()
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        for li, blk in enumerate(self.layers):
            for m in blk.modules():
                if (
                    m is getattr(blk, "holo_proj", None)
                    or m is getattr(blk, "ve_proj", None)
                    or m is getattr(blk, "w_ve", None)
                    or (blk.attn_mode == "fa3_carrier" and m is getattr(blk, "sink_proj", None))
                ):
                    continue
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.canon_d is not None:
                blk.canon_d.zero_()
            if blk.canon_a is not None:
                blk.canon_a.zero_()
            if blk.canon_c is not None:
                blk.canon_c.zero_()
            if blk.k_carrier is not None:
                blk.k_carrier.zero_()
            if blk.attn_mode == "fa3_carrier" and blk.sink_proj is not None:
                g_sk = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 9800 + li)
                sk_tmp = torch.empty(blk.sink_proj.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(sk_tmp, 0.0, 1.0, -3.0, 3.0, generator=g_sk)
                blk.sink_proj.weight.copy_(sk_tmp / math.sqrt(blk.sink_proj.weight.shape[1]))
            if blk.use_x0_ve and blk.w_ve is not None:
                g_wve = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 9500 + li)
                wve_tmp = torch.empty(blk.w_ve.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(wve_tmp, 0.0, 1.0, -3.0, 3.0, generator=g_wve)
                blk.w_ve.weight.copy_(wve_tmp / math.sqrt(blk.w_ve.weight.shape[1]))
                blk.ve_gate_w.zero_()
                blk.ve_gate_b.zero_()
            if blk.use_atom_bridge and blk.atom_q_vp is not None and blk.atom_k_vp is not None:
                blk.atom_q_vp.fill_(0.35)
                blk.atom_k_vp.fill_(0.25)
            if blk.has_blexmixv and blk.ve_proj is not None:
                g_ve = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 9200 + li)
                ve_tmp = torch.empty(blk.ve_proj.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(ve_tmp, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                blk.ve_proj.weight.copy_(ve_tmp / math.sqrt(blk.ve_proj.weight.shape[1]))
                blk.ve_gate.zero_()
                blk.ve_bias.fill_(-1.5)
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
            if blk.rel_scale is not None:
                blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(blk.attn_out_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(blk.mlp_out_scale_init)
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.fill_(blk.x0_mlp_init)
            if blk.use_boundary_msar and blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, blk.msar_w12.shape[0]):
                    blk.msar_w12[r].fill_(0.5 ** r)

        if self.use_holo_ppm:
            gh = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 9091)
            hp_w = self.layers[0].holo_proj.weight
            tmp = torch.empty(hp_w.shape, device=hp_w.device)
            nn.init.trunc_normal_(tmp, 0.0, 1.0, -3.0, 3.0, generator=gh)
            hp_w.copy_(tmp / math.sqrt(hp_w.shape[1]))

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        hydra_emb_n = (
            sum(e.weight.numel() for e in self.hydra_embeds)
            if (self.use_hydra_mem and self.hydra_embeds is not None)
            else 0
        )
        emb = self.embed.weight.numel() + hydra_emb_n
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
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
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        n_toks = ids.numel()
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        max_seqlen_eff = (
            int(max_seqlen)
            if int(max_seqlen) > 0
            else (int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if n_toks > 0 else 0)
        )
        attn_mode_s = str(self.c.get("attn_mode", "rel_bias"))
        hd = int(self.c["head_dim"])
        r_sl = int(self.c.get("rope_dim_sliding", hd // 2))
        r_fl = int(self.c.get("rope_dim_full", 0))
        if attn_mode_s in ("fa3_rope", "fa3_carrier") and n_toks > 0:
            doc_pos = (torch.arange(n_toks, device=ids.device, dtype=torch.int64) - doc_start.long()).clamp_min(0)
            cos_sl, sin_sl = (None, None)
            if r_sl > 0:
                ct_sl, st_sl = get_rope_table(max(1, max_seqlen_eff), r_sl, float(self.c.get("rope_theta_sliding", 10000.0)), ids.device)
                cos_sl, sin_sl = ct_sl[doc_pos], st_sl[doc_pos]
            cos_fl, sin_fl = (None, None)
            if r_fl > 0:
                ct_fl, st_fl = get_rope_table(max(1, max_seqlen_eff), r_fl, float(self.c.get("rope_theta_full", 500000.0)), ids.device)
                cos_fl, sin_fl = ct_fl[doc_pos], st_fl[doc_pos]
            rope_base = (max_seqlen_eff, cos_sl, sin_sl, cos_fl, sin_fl)
        else:
            rope_base = (max_seqlen_eff, None, None, None, None)

        if self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        act_dt = torch.bfloat16 if x_emb.is_cuda else torch.float32
        x0 = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        hidden_states = x0
        ve_all = None
        atom_pack = None
        if self.use_x0_ve and n_toks > 0:
            KV = int(self.c["kv_heads"])
            if (not self.training) and (not torch.is_grad_enabled()):
                ve_key = (
                    tuple((b.w_ve.weight.data_ptr(), b.w_ve.weight._version) for b in self.layers),
                    act_dt,
                    x0.device,
                )
                if getattr(self, "_eval_w_ve_key", None) != ve_key or self._eval_w_ve_cat is None:
                    self._eval_w_ve_cat = torch.cat([b.w_ve.weight.to(act_dt) for b in self.layers], dim=0).contiguous()
                    self._eval_w_ve_key = ve_key
                w_ve_cat = self._eval_w_ve_cat
            else:
                self._eval_w_ve_cat = None
                self._eval_w_ve_key = None
                w_ve_cat = torch.cat([b.w_ve.weight.to(act_dt) for b in self.layers], dim=0)
            ve_all = F.linear(x0, w_ve_cat).view(n_toks, len(self.layers), KV, hd)
            if self.use_atom_bridge:
                r0_atom = max(r_sl, r_fl, hd // 2)
                atom_pack = build_atom_pack(ve_all[:, 0], same1, same2, r0_atom, eps)
        rope_meta = (*rope_base, ve_all, atom_pack)
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0, rope_meta)
        if self.use_smear and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() * self.smear_weight.float()).sum(-1, keepdim=True) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
        normed_blocks: list = []
        hydra_norm = None
        if self.use_hydra_mem:
            hydra_in, hydra_norm = self._compute_hydra_mem(ids, same1, same2, same3, eps, act_dt)
            normed_blocks.append(hydra_in)
        if self.use_holo_ppm:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            hp = F.linear(hb.to(act_dt), self.layers[0].holo_proj.weight.to(act_dt)).float()
            hidden_states = (hidden_states.float() + self.holo_gate.float() * hp).to(act_dt)
            if self.holo_depth_source:
                normed_blocks.append(unweighted_rms_norm_f32(hp, eps).to(act_dt))

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = (
                    [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
                )
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr, nbr_msar = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = (
                    [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
                )
            hidden_states = new_h

        skip_l0 = 2 if (loop_start < len(self.layers) and self.layers[loop_start].use_boundary_msar) else 1
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + skip_l0:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr, nbr_msar = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                else:
                    new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = (
                        [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
                    )
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = (
                    [*normed_blocks, nbr, nbr_msar] if nbr_msar is not None else [*normed_blocks, nbr]
                )
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        if self.use_hydra_out_gate and self.hydra_gate_out is not None and hydra_norm is not None:
            final_h = final_h.float() + hydra_norm.float() * torch.tanh(self.hydra_gate_out.float())
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return rms_norm_f32(final_h, self.norm, eps).to(out_dt)


# ==============================================================================
# Spec 8.2 Pure Static Inference Wrapper & Meta-Device Checkpoint Loader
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

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        lg_dt = torch.float32 if bool(self.model.c.get("logits_fp32", False)) else h.dtype
        if h.dtype != lg_dt:
            h = h.to(lg_dt)
        w = self.model.lm_head.weight
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None:
            W = LEX.compose_vocab(w, hsr).to(lg_dt)
        elif w.dtype == lg_dt:
            W = w
        else:
            key = (w.data_ptr(), w._version, lg_dt)
            if self._head_cast_key != key:
                self._head_cast = w.to(lg_dt)
                self._head_cast_key = key
            W = self._head_cast
        hb = getattr(self.model, "head_bias", None)
        sc_mode = str(self.model.c.get("logit_softcap_mode", "none"))
        fp32_epi = bool(self.model.c.get("fp32_head_epilogue", False))
        if sc_mode == "asym_prebias" or fp32_epi:
            uf = F.linear(h, W).float()
            if hb is not None:
                uf = uf + hb.float()
            if sc_mode == "asym_prebias":
                uf = 23.0 * torch.sigmoid((uf + 5.0) * (1.0 / 7.5)) - _ASYM_SC_ZERO
            return uf.view(B, T, -1)
        b_cast = hb.to(lg_dt) if hb is not None else None
        return F.linear(h, W, b_cast).view(B, T, -1)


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
        if torch.is_tensor(v):
            tgt_dt = torch.float32 if v.is_floating_point() else v.dtype
            if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    if dev.type == "cuda":
        # Score-time CUDA-only Linear BF16 precast (`sr-63@c577e13d`): restricted strictly to Linear weights
        # accessed via `.to(bfloat16)` in forward; excludes FP32 `rel_proj` and `lm_head` for 0.0 bitwise diff.
        _BF16_PRECAST_NAMES = (
            "q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj",
            "sink_proj", "rel_linear", "gate_proj", "up_proj", "down_proj",
            "ve_proj", "w_ve", "k_sconv_proj", "v_sconv_proj", "holo_proj",
        )
        for blk in model.layers:
            for attr in _BF16_PRECAST_NAMES:
                sub = getattr(blk, attr, None)
                if isinstance(sub, nn.Linear):
                    sub.weight.data = sub.weight.data.to(torch.bfloat16).contiguous()
        if isinstance(getattr(model, "hydra_proj", None), nn.Linear):
            model.hydra_proj.weight.data = model.hydra_proj.weight.data.to(torch.bfloat16).contiguous()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
