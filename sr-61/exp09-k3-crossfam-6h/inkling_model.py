"""Pure-Static 1-Pass Scaled Inkling 2 Mini (`18L x 1152D`) + Canonical-Surface HydraMem + Group D Stack + `CopyTikTok` + `DualSurface`.

Group C (Scale & Merge, `sr-61/exp08-inkling1x-hydra-60m`):
  - Unlooped 1-pass `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`, Apache-2.0) per the `15:40 / 16:10 / 17:00 UTC` directions:
      * 18 physical layers (`loop_num_passes=1`, zero dead cross-pass message params), 5:1 sliding-1024 / full-32K at L5, L11, L17.
      * Full-width 3:1 GQA (`H=18, KV=6, hd=64, H*hd = 1,152 = D`), learned Q scale + L2 clip (`2*sqrt(hd)`), `<eos>`-isolated 4-tap
        causal short conv (`inkling_static_sconv` + `inkling_sconv`), input-conditioned relative lag bias (`d_rel=16, rel_extent=1024`),
        per-token attention sink, sigmoid output gate, post-attn & post-MLP static short convs, Block Attention Residuals (`inkling_attnres_v2`),
        Pre-SwiGLU Canon-D, Token-Shift Smear, Untied Dense Value Embeddings, optional learnable per-channel SublayerScale, and softcapped SwiGLU FFN.
      * Canonical-Surface `<eos>`-isolated `{2,3}`-gram `HydraMem` prepended as `normed_blocks[0]` (read by every layer via BlockAttnRes).
  - Group D Zero-Atomic H100 Stack:
      1. `inkling_split_band_attn`: near-1024 Triton `rel_bias` + FA3 far-field LSE merge (eliminates 32K O(N^2) dense lag-bias overhead).
      2. `inkling_attnres_v2` (`sr-56`): deterministic FP32 partial-sum Block AttnRes + fused RMSNorm.
      3. `inkling_static_sconv` (`sr-54`) + `inkling_sconv` (`sr-71`): fused Triton static sconv / Canon-D + opaque dynamic sconv.
      4. Eval-time CUDA BF16 trunk precast (`0.0` parity diff) for fast 32K scoring.
  - Group B Pure-Static Compile-Away Stack: `CopyTikTok` (`SystemBodyMacro` + `short_decode`), `DualSurface` (`InSurface` + `SurfHead`),
    `<tool_args>`-only `logsumexp=0` bias prior (`Args-Bias LSE0`), and `BurstClamp-Affine` `effective_bias()`, all folding bit-exactly
    (`diff = 0.0`) into standard `embed.weight` and `lm_head` before checkpoint save (`0.000 s` scoring overhead, strictly stateless causal LM).
"""
import base64
import contextlib
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lexical as LEX
from short_decode import decode as _short_decode
import inkling_sconv as _inkling_sconv
import inkling_static_sconv as _inkling_static_sconv

import inkling_attnres_v2 as _inkling_ar2

try:
    import triton
    import triton.language as tl
    from inkling_split_band_attn import inkling_split_band_attn
    import inkling_attn_fused as _inkling_attn_fused
    import inkling_attn_fourier as _inkling_attn_fourier
    _HAS_TRITON = True
except ImportError:
    inkling_split_band_attn = None
    _inkling_attn_fused = None
    _inkling_attn_fourier = None
    _HAS_TRITON = False

try:
    from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
except ImportError:
    _projected_rel_proj = None


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_TRITON and t.is_cuda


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

_SYS_HEADER = "<|start_header_id|>system<|end_header_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1152,
    inter=3072,
    layers=18,
    heads=18,
    kv_heads=6,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=6,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    head_bias=True,
    disp_mode="pos_excess",
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    emb_drop=0.0,
    emb_sqrtD=False,
    use_smear=True,
    use_dense_ve=True,
    use_canon_d=True,
    use_q_canon=False,
    mlp_down_scale=1.0,
    use_packed_mlp=True,
    use_sublayer_scale=False,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    use_hydra_src=False,
    use_hydra_canon=False,
    hydra_primes=(16381, 16411, 32749, 32771, 24593, 49157),
    hydra_dim=64,
    use_lexsym=False,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok + SystemBodyMacro) & Transducers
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
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.char_len_np = np.asarray(char_len, dtype=np.int32)
        self._single_str = tuple(b.decode("utf-8", errors="replace") for b in pb)
        self._eot_id = self.special_tokens.get(_EOT_STR)
        if self.system_bodies and self._eot_id is not None:
            self._sys_hdr_ids = list(self._enc.encode(_SYS_HEADER, allowed_special="all"))
            self._bos_sys_hdr_ids = [self.bos_id] + self._sys_hdr_ids
            self._max_sys_body_chars = max(len(k) for k in self.system_bodies)
        else:
            self._sys_hdr_ids = []
            self._bos_sys_hdr_ids = []
            self._max_sys_body_chars = 0

    def _split_system(self, text: str):
        if not self.system_bodies or self._eot_id is None or not text:
            return (), text
        if text.startswith(_SYS_HEADER):
            b0 = len(_SYS_HEADER)
            pre = self._sys_hdr_ids
        elif text.startswith(_BOS_STR) and text.startswith(_SYS_HEADER, len(_BOS_STR)):
            b0 = len(_BOS_STR) + len(_SYS_HEADER)
            pre = self._bos_sys_hdr_ids
        else:
            return (), text
        eot = text.find(_EOT_STR, b0, b0 + self._max_sys_body_chars + 16)
        if eot <= b0:
            return (), text
        tid = self.system_bodies.get(text[b0:eot])
        if tid is None:
            return (), text
        return pre + [tid, int(self._eot_id)], text[eot + len(_EOT_STR):]

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        if not prefix:
            return self._enc.encode(text, allowed_special="all")
        return list(prefix) + (self._enc.encode(rest, allowed_special="all") if rest else [])

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        split = [self._split_system(t) for t in texts]
        tails = self._enc.encode_batch(
            [r for _, r in split], num_threads=max(1, int(num_threads)), allowed_special="all"
        )
        return [(list(p) + t) if p else t for (p, _), t in zip(split, tails)]

    decode = _short_decode

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def _encode_ids_u32(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special="all") if rest else np.empty(0, dtype=np.uint32)
                if not prefix:
                    return tail
                p_arr = np.asarray(prefix, dtype=np.uint32)
                return np.concatenate((p_arr, tail)) if tail.shape[0] > 0 else p_arr
            except UnicodeEncodeError:
                pass
        return np.asarray(self.encode(text), dtype=np.uint32)

    def token_offsets(self, text: str):
        if not text:
            return np.zeros((0, 2), dtype=np.int64)
        ids_arr = self._encode_ids_u32(text)
        n = int(ids_arr.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)
        cl = self.char_len_np[ids_arr]
        out = np.empty((n, 2), dtype=np.int64)
        if int(cl.min()) >= 0:
            np.cumsum(cl, dtype=np.int64, out=out[:, 1])
            out[0, 0] = 0
            if n > 1:
                out[1:, 0] = out[:-1, 1]
            return out
        pb = self.pb
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids_arr.tolist()):
            if not buf:
                c = int(cl[i])
                if c >= 0:
                    end = pos + c
                    out[i, 0] = pos
                    out[i, 1] = end
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            out[read:i + 1, 0] = pos
            out[read:i + 1, 1] = end
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            out[read:n, 0] = pos
            out[read:n, 1] = pos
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
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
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
    """Constructs FST-inspired conjugate & canonicalization tables over `CopyTikTok`:
      - `phi_train[V]` (`int64`): HomoConj-CE auxiliary target (`-1` if none).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`).
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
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


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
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
# Causal Short Convolutions (k = 4, <eos>-isolated) & Eager Reference Attention
# ==============================================================================
static_sconv = _inkling_static_sconv.static_sconv
canon_d = _inkling_static_sconv.canon_d
dynamic_sconv = _inkling_sconv.dynamic_sconv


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


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    return _inkling_ar2.block_attn_res(normed_blocks, partial, query, eps)


_BLOCK_AR_NORM = _inkling_ar2.block_attn_res_rms_norm
_BLOCK_AR_NORM_3WAY = _inkling_ar2.block_attn_res_rms_norm_3way
_RMS_NORM_BF16 = _inkling_ar2.rms_norm_bf16
_UNW_RMS_NORM_BF16 = _inkling_ar2.unweighted_rms_norm_bf16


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
    ve_i=None,
    ve_gate_w=None,
    canon_d_q=None,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if canon_d_q is not None:
        q_raw = canon_d(q_raw, canon_d_q, same1, same2, same3)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_i is not None and ve_gate_w is not None:
        vg = torch.tanh(F.linear(v_in, ve_gate_w.squeeze(1).to(torch.bfloat16)).float()).unsqueeze(-1)
        v_conv = (v_conv.float() + vg * ve_i.float()).to(v_conv.dtype)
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
    ve_i=None,
    ve_gate_w=None,
    canon_d_q=None,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16))
    if canon_d_q is not None:
        q_raw = canon_d(q_raw, canon_d_q, same1, same2, same3)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_i is not None and ve_gate_w is not None:
        vg = torch.tanh(F.linear(v_in, ve_gate_w.squeeze(1).to(torch.bfloat16)).float()).unsqueeze(-1)
        v_conv = (v_conv.float() + vg * ve_i.float()).to(v_conv.dtype)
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
    post_attn_scale=None,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    if post_attn_scale is not None:
        out = out * post_attn_scale.float()
    return out


class _GateUp(torch.autograd.Function):
    """Forward-only packed [wg; wu] GEMM with bitwise-exact separate BF16 backward (sr-54)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor):
        h_b = h.to(torch.bfloat16)
        wg_b = wg.to(torch.bfloat16)
        wu_b = wu.to(torch.bfloat16)
        ctx.save_for_backward(h_b, wg_b, wu_b)
        ctx.h_dtype = h.dtype
        ctx.wg_dtype = wg.dtype
        ctx.wu_dtype = wu.dtype
        gu = F.linear(h_b, torch.cat((wg_b, wu_b), dim=0))
        I = wg.shape[0]
        return gu[..., :I].contiguous(), gu[..., I:].contiguous()

    @staticmethod
    def backward(ctx, dg: torch.Tensor, du: torch.Tensor):
        h_b, wg_b, wu_b = ctx.saved_tensors
        dg_b = dg.to(torch.bfloat16)
        du_b = du.to(torch.bfloat16)
        dh = dwg = dwu = None
        if ctx.needs_input_grad[0]:
            dh = (torch.matmul(du_b, wu_b) + torch.matmul(dg_b, wg_b)).to(ctx.h_dtype)
        if ctx.needs_input_grad[1]:
            dwg = torch.matmul(dg_b.reshape(-1, wg_b.shape[0]).t(), h_b.reshape(-1, wg_b.shape[1])).to(ctx.wg_dtype)
        if ctx.needs_input_grad[2]:
            dwu = torch.matmul(du_b.reshape(-1, wu_b.shape[0]).t(), h_b.reshape(-1, wu_b.shape[1])).to(ctx.wu_dtype)
        return dh, dwg, dwu


def _mlp_and_sconv_normed(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    canon_d_g=None,
    canon_d_u=None,
    use_packed_mlp: bool = True,
    post_mlp_scale=None,
):
    if use_packed_mlp:
        gate_b, up_b = _GateUp.apply(h, wg, wu)
    else:
        gate_b = F.linear(h, wg.to(torch.bfloat16))
        up_b = F.linear(h, wu.to(torch.bfloat16))
    if canon_d_g is not None and canon_d_u is not None:
        gate_b = canon_d(gate_b, canon_d_g, same1, same2, same3)
        up_b = canon_d(up_b, canon_d_u, same1, same2, same3)
    gate = gate_b.float()
    up = up_b.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if post_mlp_scale is not None:
        res = res * post_mlp_scale.float()
    return res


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
    canon_d_g=None,
    canon_d_u=None,
    use_packed_mlp: bool = True,
    post_mlp_scale=None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    return _mlp_and_sconv_normed(
        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap,
        canon_d_g, canon_d_u, use_packed_mlp, post_mlp_scale,
    )


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_normed


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_normed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def disable_compile():
    """Restores eager uncompiled block helpers (safe for variable-length scoring/calibration)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_and_sconv_normed
    _MSG_GATE = _msg_gate_fn


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily switches Inkling block helpers to eager mode to avoid Inductor recompiles on variable shapes."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE)
    disable_compile()
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_layers = c.get("full_attn_layers", None)
        if full_layers is not None:
            self.is_sliding = (layer_idx not in set(int(x) for x in full_layers))
        else:
            swa_period = int(c.get("swa_period", 6))
            full_attn_mod = int(c.get("full_attn_mod", swa_period - 1)) if swa_period > 0 else -1
            self.is_sliding = ((layer_idx % swa_period) != full_attn_mod) if swa_period > 0 else False
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.fourier_sliding = bool(c.get("fourier_sliding", True))
        self.fourier_full = bool(c.get("fourier_full", True))
        self.use_fourier_attn = (
            self.fourier_rel_near > 0
            and (self.fourier_sliding if self.is_sliding else self.fourier_full)
        )
        self.qk_clip = float(c.get("qk_l2_clip_threshold", 2.0 * math.sqrt(hd)))
        self.rel_clip = float(c.get("rel_l2_clip_threshold", 2.0 * math.sqrt(d_rel)))
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_dense_ve = bool(c.get("use_dense_ve", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_q_canon = bool(c.get("use_q_canon", False))
        self.use_packed_mlp = bool(c.get("use_packed_mlp", True))
        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", False))
        self.attn_out_scale_init = float(c.get("attn_out_scale_init", 2.0))
        self.mlp_out_scale_init = float(c.get("mlp_out_scale_init", 0.5))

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
        if self.use_q_canon:
            self.canon_d_q = nn.Parameter(torch.zeros(3, 1, H * hd))
        else:
            self.register_parameter("canon_d_q", None)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.use_dense_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate = nn.Parameter(torch.zeros(KV, 1, D))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate", None)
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
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.attn_out_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.mlp_out_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            self.canon_d_gate = nn.Parameter(torch.zeros(3, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(3, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_i=None):
        q, k, v, rel_states, sinks, q_in = _ckpt_pre(self, hidden_states, normed_blocks, messages, meta, ve_i)
        attn_out = _ckpt_attn(self, q, k, v, rel_states, sinks, meta)
        return _ckpt_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta)


# ==============================================================================
# Split-Attention Checkpointing & Algebraic Split-Band Full-32K Attention (`sr-48`)
# ==============================================================================
def _ckpt_pre(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_i=None):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    if blk.is_sliding:
        if messages is None:
            q_in = k_in = v_in = _BLOCK_AR_NORM(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
            )
        else:
            h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = _RMS_NORM_BF16(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps, dtype)
            k_in = _RMS_NORM_BF16(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps, dtype)
            v_in = _RMS_NORM_BF16(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps, dtype)
        q, k, v, rel_states, sinks = _SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            ve_i, blk.ve_gate, blk.canon_d_q,
        )
    else:
        if messages is None:
            q_in, k_in, v_in = _BLOCK_AR_NORM_3WAY(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            qm, km, vm, mm = messages
            q_in = _RMS_NORM_BF16(blk.q_msg_gate(qh, qm), blk.q_input_layernorm, blk.eps, dtype)
            k_in = _RMS_NORM_BF16(blk.k_msg_gate(kh, km), blk.k_input_layernorm, blk.eps, dtype)
            v_in = _RMS_NORM_BF16(blk.v_msg_gate(vh, vm), blk.v_input_layernorm, blk.eps, dtype)
        q, k, v, rel_states, sinks = _FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            ve_i, blk.ve_gate, blk.canon_d_q,
        )
    return q, k, v, rel_states, sinks, q_in


def _ckpt_attn(blk: Block, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    if blk.use_fourier_attn:
        if _use_triton_kernels(q) and _inkling_attn_fourier is not None:
            return _inkling_attn_fourier.inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                near=blk.fourier_rel_near, nfreq=blk.fourier_rel_freqs,
            )
        rp_w = (
            _projected_rel_proj(
                blk.rel_proj.weight, blk.rel_ext, blk.window, blk.is_sliding,
                near=blk.fourier_rel_near, nfreq=blk.fourier_rel_freqs,
            )
            if _projected_rel_proj is not None
            else blk.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, rp_w, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if _use_triton_kernels(q):
        return inkling_split_band_attn(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _ckpt_post(blk: Block, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        normed_br = _UNW_RMS_NORM_BF16(block_residual, blk.eps, dtype)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    if messages is None:
        m_h = _BLOCK_AR_NORM(
            mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, torch.bfloat16
        )
        m_f32 = _MLP_POST_NORMED(
            m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap,
            blk.canon_d_gate, blk.canon_d_up, blk.use_packed_mlp, blk.post_mlp_scale,
        )
    else:
        m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
        m_in = blk.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            blk.canon_d_gate, blk.canon_d_up, blk.use_packed_mlp, blk.post_mlp_scale,
        )
    return (residual + m_f32).to(dtype), normed_br


def split_block(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve_i=None):
    """`checkpoint(pre) -> attention (kept) -> checkpoint(post)`: avoids replaying `_fwd_kernel` on looped visits."""
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _ckpt_pre, blk, hidden_states, normed_blocks, messages, meta, ve_i, use_reentrant=False
    )
    attn_out = _ckpt_attn(blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _ckpt_post, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


class HydraMem(nn.Module):
    """Strictly causal, <eos>-isolated canonical-surface {2,3,skip-2,4}-gram hashed memory for BlockAttnRes depth-0."""

    def __init__(self, hidden: int, eps: float, primes=(16381, 16411, 32749, 32771, 24593, 49157), hd: int = 64):
        super().__init__()
        self.primes = tuple(int(p) for p in primes)
        assert len(self.primes) in (4, 6), f"HydraMem expects 4 or 6 primes, got {self.primes}"
        self.hd = int(hd)
        self.eps = float(eps)
        self.tables = nn.ModuleList([nn.Embedding(p, self.hd) for p in self.primes])
        self.proj = nn.Linear(len(self.primes) * self.hd, int(hidden), bias=False)
        self.register_buffer("canon_lut", None, persistent=False)

    @torch.no_grad()
    def init_weights(self, g: torch.Generator, dev: torch.device):
        for t in self.tables:
            w = torch.empty(t.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(w, 0.0, 0.02, -0.06, 0.06, generator=g)
            t.weight.copy_(w.to(dev))
        self.proj.weight.zero_()

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        out_dtype: torch.dtype,
        same3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_toks = ids.numel()
        if self.canon_lut is not None and self.canon_lut.numel() > 0:
            c = self.canon_lut[ids.clamp(0, self.canon_lut.shape[0] - 1)]
        else:
            c = ids
        if n_toks > 1:
            s1 = F.pad(same1.squeeze(-1) > 0.5, (1, 0), value=False)
            c1 = torch.where(s1, F.pad(c[:-1], (1, 0), value=0), torch.zeros_like(c))
        else:
            c1 = torch.zeros_like(c)
        if n_toks > 2:
            s2 = F.pad(same2.squeeze(-1) > 0.5, (2, 0), value=False)
            c2 = torch.where(s2, F.pad(c[:-2], (2, 0), value=0), torch.zeros_like(c))
        else:
            c2 = torch.zeros_like(c)
        mask63 = 0x7FFFFFFFFFFFFFFF
        p = self.primes
        h0 = ((c * 1000003 + c1 * 1000033) & mask63) % p[0]
        h1 = ((c * 1000037 + c1 * 1000039) & mask63) % p[1]
        h2 = ((c * 1000081 + c1 * 1000099 + c2 * 1000117) & mask63) % p[2]
        h3 = ((c * 1000121 + c1 * 1000133 + c2 * 1000151) & mask63) % p[3]
        parts = [self.tables[0](h0), self.tables[1](h1), self.tables[2](h2), self.tables[3](h3)]
        if len(p) == 6:
            if n_toks > 3 and same3 is not None:
                s3 = F.pad(same3.squeeze(-1) > 0.5, (3, 0), value=False)
                c3 = torch.where(s3, F.pad(c[:-3], (3, 0), value=0), torch.zeros_like(c))
            else:
                c3 = torch.zeros_like(c)
            h4 = ((c * 1000159 + c2 * 1000171) & mask63) % p[4]
            h5 = ((c * 1000183 + c1 * 1000187 + c2 * 1000193 + c3 * 1000199) & mask63) % p[5]
            parts.append(self.tables[4](h4))
            parts.append(self.tables[5](h5))
        feats = torch.cat(parts, dim=-1)
        feats_n = unweighted_rms_norm_f32(feats, self.eps).to(torch.bfloat16)
        return F.linear(feats_n, self.proj.weight.to(torch.bfloat16)).to(out_dtype)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        if "mlp_dim" in self.c and "inter" not in c:
            self.c["inter"] = int(self.c["mlp_dim"])
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        self.use_dense_ve = bool(self.c.get("use_dense_ve", False))
        self.use_canon_d = bool(self.c.get("use_canon_d", False))
        self.use_hydra_src = bool(self.c.get("use_hydra_src", False))
        if self.use_hydra_src:
            self.hydra = HydraMem(
                D, self.c["eps"],
                primes=self.c.get("hydra_primes", (16381, 16411, 32749, 32771, 24593, 49157)),
                hd=int(self.c.get("hydra_dim", 64)),
            )
        else:
            self.hydra = None
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=bool(self.c.get("head_bias", False)))

        # Non-persistent compile-away buffers (excluded from state_dict(); folded into weights before save)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)
        self.disp_mode = str(self.c.get("disp_mode", "pos_excess"))
        self.priv_drop_p = 0.0
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True

    def effective_bias(self):
        b = self.lm_head.bias
        if b is None:
            return None
        g = self.disp_gate
        if g is None or g.numel() == 0:
            return b
        b_med = b.detach().median()
        diff = b - b_med
        if self.disp_mode == "full_center":
            return b_med + g * diff
        return b_med + g * torch.clamp(diff, min=0.0) + torch.clamp(diff, max=0.0)

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def disable_compile(self):
        disable_compile()

    @contextlib.contextmanager
    def uncompiled_blocks(self):
        with uncompiled_blocks():
            yield

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_hydra_canon_lut(self, canon_lut: torch.Tensor | None):
        if self.hydra is not None:
            if canon_lut is None:
                self.hydra.canon_lut = None
            else:
                self.hydra.canon_lut = canon_lut.to(device=self.embed.weight.device, dtype=torch.long).contiguous()

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        # `#33e57c7`: independent `embed` (`1/D` by default) and `lm_head` (`1/sqrt(D)`) draws; optional LexSym (`z_head = z_emb`)
        z_emb = tn(self.embed.weight.shape)
        z_head = z_emb if bool(self.c.get("use_lexsym", False)) else tn(self.lm_head.weight.shape)
        emb_denom = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z_emb / emb_denom)
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()
        if self.hydra is not None:
            hg = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
            self.hydra.init_weights(hg, dev)

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        mlp_down_scale = float(self.c.get("mlp_down_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if mlp_down_scale != 1.0:
                blk.down_proj.weight.mul_(mlp_down_scale)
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
            if blk.ve_gate is not None:
                blk.ve_gate.zero_()
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
            if blk.canon_d_up is not None:
                blk.canon_d_up.zero_()
            if blk.canon_d_q is not None:
                blk.canon_d_q.zero_()
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(blk.attn_out_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(blk.mlp_out_scale_init)
        self._ws_dirty = True

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() + (self.lm_head.bias.numel() if self.lm_head.bias is not None else 0)
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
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
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        if n_toks == 0:
            out_dt = torch.bfloat16 if ids.is_cuda else torch.float32
            return torch.empty((0, int(self.c["hidden"])), dtype=out_dt, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _use_triton_kernels(ids):
            doc_start._sr48_pack = {}
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
            if self.priv_drop_p > 0.0 and self.training and x_emb.shape[0] > 0:
                s1 = x_emb.shape[-1] // 2
                keep_p = 1.0 - float(self.priv_drop_p)
                mask = (
                    (torch.rand((x_emb.shape[0], 1), device=x_emb.device, dtype=torch.float32) < keep_p).to(x_emb.dtype)
                    * (1.0 / keep_p)
                )
                x_emb = torch.cat((x_emb[:, :s1] * mask, x_emb[:, s1:]), dim=-1)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        x0_ve = _RMS_NORM_BF16(x_emb, self.embed_norm, eps, torch.bfloat16)
        if self.use_dense_ve:
            w_ve_cat = torch.cat([blk.ve_proj.weight for blk in self.layers], dim=0).to(x0_ve.dtype)
            ve_all = F.linear(x0_ve, w_ve_cat).view(n_toks, len(self.layers), self.c["kv_heads"], self.c["head_dim"])
        else:
            ve_all = None

        hidden_states = x0_ve
        if self.use_smear and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(hidden_states.dtype)).float()
                + self.smear_bias.float()
            )
            prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(hidden_states.dtype)

        if self.hydra is not None:
            normed_blocks: list = [self.hydra(ids, same1, same2, hidden_states.dtype, same3)]
        else:
            normed_blocks: list = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            ve_i = ve_all[:, blk.layer_idx] if ve_all is not None else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", False)

        for blk in self.layers[loop_start:loop_end]:
            ve_i = ve_all[:, blk.layer_idx] if ve_all is not None else None
            if use_ckpt:
                new_h, nbr = split_block(blk, hidden_states, normed_blocks, None, meta, ve_i)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i)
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
                ve_i = ve_all[:, blk.layer_idx] if ve_all is not None else None
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = split_block(blk, hidden_states, normed_blocks, msgs_i, meta, ve_i)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, ve_i)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            ve_i = ve_all[:, blk.layer_idx] if ve_all is not None else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_i)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return _BLOCK_AR_NORM(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)


MHGAU = Inkling2Mini


# ==============================================================================
# Spec 8.2 Stateless Causal Scorer Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure-static causal LM wrapper (`Rule 1`: zero cross-window or cross-session state)."""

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
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        if self.model.head_surface_rows is not None and self.model.head_surface_rows.numel() > 0:
            W_comp = LEX.compose_vocab(W, self.model.head_surface_rows)
            return W_comp.to(dtype).t().contiguous()
        key = (W.data_ptr(), -1 if W.is_inference() else int(W._version), dtype, W.device)
        if self._w_t_cache is None or self._w_t_key != key:
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
            self._w_t_key = key
        return self._w_t_cache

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
        eb = self.model.effective_bias()
        bias_f = eb.detach().float() if eb is not None else None
        use_sc = bool(self.model.c.get("logit_softcap", False))
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if bias_f is not None:
                out[i:j].add_(bias_f)
            if use_sc:
                out[i:j].copy_(23.0 * torch.sigmoid(((out[i:j] + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0)))
        return out.view(B, T, -1)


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
    _BF16_EVAL_SUFFIXES = (
        ".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".ve_proj.weight", ".ve_gate",
        ".o_gate_proj.weight", ".o_proj.weight", ".sink_proj.weight", ".rel_linear.weight",
        ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight", "hydra.proj.weight",
    )
    use_bf16_precast = (dev.type == "cuda")
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            tgt_dt = torch.bfloat16 if (use_bf16_precast and k.endswith(_BF16_EVAL_SUFFIXES)) else torch.float32
            if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    if model.hydra is not None and bool(cfg["model"].get("use_hydra_canon", False)):
        if isinstance(tok, CopyTikTok):
            _, _, canon_lut_np, _ = build_transducer_conjugate_tables(tok, int(cfg["model"]["vocab"]))
            model.set_hydra_canon_lut(torch.as_tensor(canon_lut_np, dtype=torch.long, device=dev))
        else:
            model.set_hydra_canon_lut(torch.arange(int(cfg["model"]["vocab"]), dtype=torch.long, device=dev))
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
