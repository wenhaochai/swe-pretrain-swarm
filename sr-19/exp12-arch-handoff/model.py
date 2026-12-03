"""Pure-Static Unlooped `Wide-12L x 1-pass` Inkling 2 Mini (`D=1536, I=4608, H=24, KV=6`) + DCT-II Split-Band FA3 + `Canon-D@3.0x` + `DenseVE-b3` + `Boundary MSAR-12` + `SublayerScale(2.0, 0.5)` + `DualSurface` + Guarded `id_inv_tau`.

Group B (`sr-19/exp12-b60m-inkling-wide1536-canond-idtau`):
  - Architecture: Official Thinking Machines Lab Inkling 2 Mini unlooped trunk (`/opt/start/arch/inkling_2_mini`,
    Apache-2.0) widened to `D=1536, I=4608, layers=12, H=24, KV=6, hd=64, d_rel=16, rel_ext=1024, sconv=4, loop_num_passes=1`,
    `ar_reset_boundary=True` + `SublayerScale(2.0, 0.5)` + `indep_head=True` + `<eos>`-SmearGate + `DenseVE-b3` +
    `Boundary MSAR-12` (`msar_mode="all"`) + `Canon-D` (`use_canon_d=True`, fused `sr10::canond_swiglu_packed` at `3.0x` AdamW LR) +
    Packed 5-way/3-way WGMMA QKV & `[w_gate; w_up]` GEMM.
  - SM90 Kernel Integration:
      1. `inkling_attn_fourier.inkling_attn_fourier` (`near=64, nfreq=32`, exact near Triton + orthonormal DCT-II FA3 + far FA3,
         `@torch.inference_mode(False)` self-check, step-cached `_split_band_pack`) + CPU `projected_rel_proj` parity
      2. `inkling_attnres_v2` (`block_attn_res_rms_norm`, `block_attn_res_rms_norm_3way`, `unweighted_rms_norm_bf16`, `int64` safe)
      3. `inkling_static_sconv.static_sconv` (`sr54::static_sconv`) + `inkling_dyn_sconv.dynamic_sconv` (`sr56::dyn_sconv_fwd`, `int64` + `_contig_empty`)
      4. `inkling_canond_swiglu.canond_swiglu_packed` (`sr10::canond_swiglu_packed_fwd`, `num_stages=1` + startup `self_check`)
      5. `inkling_msar12.unit_msar_12tap` (`<eos>`-isolated 12-tap boundary depth source) + `docmeta.build_doc_meta`
  - Pure-static trunk only (`Rule 1`: zero copy/pointer/suffix/cache/TTA heads; `budget.json = {"test_time_adaptation": false}`).
  - Compile-away `DualSurface` (`InSurface` + `SurfHead`) and 2D `(inv_tau, delta_pmi)` fold bit-exactly into `embed.weight`,
    `lm_head.weight`, and `head_bias` before checkpoint save, plus repo-disjoint guarded `id_inv_tau` `[V]` input-token
    temperature buffer (`0.000` causal/stateless diff), meta-device `M.load(..., assign=True)`, and CUDA `precast_eval_bf16_()`.
"""
import base64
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

from docmeta import build_doc_meta
import inkling_attn_fourier as _INK_FOURIER
import inkling_attnres_v2 as _INK_AR_V2
import inkling_canond_swiglu as _INK_CANOND
import inkling_dyn_sconv as _INK_DYN_SCONV
import inkling_msar12 as _INK_MSAR12
import inkling_static_sconv as _INK_STATIC_SCONV
import lexical as LEX
from short_decode import decode as _short_decode

try:
    import triton  # noqa: F401
    import inkling_attn_fused as _INK_ATTN
    _INK_ATTN.InklingAttnFused.SPLIT_FAR = True
    _INK_ATTN.InklingAttnFused.BIAS_MODE = "hyb"
    _HAS_TRITON = True
except ImportError:
    _INK_ATTN = None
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
    hidden=1536,
    inter=4608,
    layers=12,
    heads=24,
    kv_heads=6,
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
    n_layers_per_attn_res_block=6,
    full_attn_every=6,
    full_attn_offset=5,
    ar_reset_boundary=True,
    use_fourier_rel=True,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=0,
    emb_drop=0.0,
    use_smear=True,
    indep_head=True,
    use_sublayer_scale=True,
    post_attn_scale_init=2.0,
    post_mlp_scale_init=0.5,
    use_dense_ve=True,
    dense_ve_mode="b3",
    use_boundary_msar=True,
    msar_mode="all",
    use_q_canon=False,
    use_canon_d=True,
    use_xsa_full=False,
    x0_mlp_mode="none",
    x0_mlp_init=0.08,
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
            if (
                phi_train[tid_i] < 0
                and 0 <= esc_nl_id < vocab_size
                and esc_nl_id not in specials_set
                and tid_i != esc_nl_id
            ):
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


# --------------------------------------------------------------------------------------------- causal short convs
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


# Group D (`sr-54` + `sr-56`): opaque SM90 custom-ops for `static_sconv` (`sr54::static_sconv`)
# and `dynamic_sconv` (`sr56::dyn_sconv_fwd`) trace cleanly through `torch.compile` without Inductor multi-lag N-reductions.
static_sconv = _INK_STATIC_SCONV.static_sconv
dynamic_sconv = _INK_DYN_SCONV.dynamic_sconv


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
    assert not q.is_cuda, "inkling_attn_ref must never run on CUDA (N^2 OOM guard)"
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
    """Fused SM90 Triton `_INK_AR_V2.block_attn_res` on CUDA (`<= 12` blocks, `D <= 2048`) with exact CPU fallback."""
    return _INK_AR_V2.block_attn_res(normed_blocks, partial, query, eps)


def message_attn_res_all(
    prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float, out_dt: torch.dtype
):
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
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
    act_dt: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(act_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(act_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(act_dt)).float()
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
        act_dt = torch.bfloat16 if h.is_cuda else torch.float32
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps, act_dt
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
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    x0: torch.Tensor = None,
    w_ve: torch.Tensor = None,
    ve_gate_bias: torch.Tensor = None,
    q_sconv_w: torch.Tensor = None,
    same_qkv_in: bool = False,
    w_qkvrs_packed: torch.Tensor = None,
    kv_sconv_packed: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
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
        w_kv_sc = kv_sconv_packed if kv_sconv_packed is not None else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
        kv_conv = static_sconv(kv_raw, w_kv_sc, same1, same2, same3)
        k_conv = kv_conv[:, :dkv].view(N, KV, hd)
        v_conv = kv_conv[:, dkv:].view(N, KV, hd)
        k = l2_clip(k_conv, qk_clip)
        if w_ve is not None and x0 is not None and ve_gate_bias is not None:
            ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
            g_ve = torch.tanh(ve_gate_bias.float()).view(1, KV, 1)
            v_conv = v_conv.float() + g_ve * ve_val
        v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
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
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if w_ve is not None and x0 is not None and ve_gate_bias is not None:
        ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
        g_ve = torch.tanh(ve_gate_bias.float()).view(1, KV, 1)
        v_conv = v_conv.float() + g_ve * ve_val
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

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
    ve_gate_bias: torch.Tensor = None,
    q_sconv_w: torch.Tensor = None,
    w_qsr_packed: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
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
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if w_ve is not None and x0 is not None and ve_gate_bias is not None:
        ve_val = F.linear(x0, w_ve.to(dt)).view(N, KV, hd).float()
        g_ve = torch.tanh(ve_gate_bias.float()).view(1, KV, 1)
        v_conv = v_conv.float() + g_ve * ve_val
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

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
    pa_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


def _mlp_and_sconv(
    mlp_in_or_h: torch.Tensor,
    ln_w: torch.Tensor = None,
    wg: torch.Tensor = None,
    wu: torch.Tensor = None,
    wd: torch.Tensor = None,
    pm_sconv_w: torch.Tensor = None,
    doc_start: torch.Tensor = None,
    same1: torch.Tensor = None,
    same2: torch.Tensor = None,
    same3: torch.Tensor = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
    eps: float = 1e-6,
    act_dt: torch.dtype = torch.bfloat16,
    pm_scale: torch.Tensor = None,
    cg_w: torch.Tensor = None,
    cu_w: torch.Tensor = None,
    w_gu_packed: torch.Tensor = None,
    gu_sconv_packed: torch.Tensor = None,
    x0_anchor: torch.Tensor = None,
    x0_gate: torch.Tensor = None,
):
    if ln_w is not None:
        m_f = mlp_in_or_h.float()
        if x0_anchor is not None and x0_gate is not None:
            m_f = m_f + x0_gate.float() * x0_anchor.float()
        h = rms_norm_f32(m_f, ln_w, eps).to(act_dt)
    else:
        if x0_anchor is not None and x0_gate is not None:
            h = (mlp_in_or_h.float() + x0_gate.float() * x0_anchor.float()).to(act_dt)
        else:
            h = mlp_in_or_h.to(act_dt) if mlp_in_or_h.dtype != act_dt else mlp_in_or_h
    w_gu = w_gu_packed if w_gu_packed is not None else torch.cat((wg.to(act_dt), wu.to(act_dt)), dim=0)
    gu_raw = F.linear(h, w_gu)
    if cg_w is not None and cu_w is not None:
        gu_sc = gu_sconv_packed if gu_sconv_packed is not None else torch.cat((cg_w, cu_w), dim=-1)
        act = _INK_CANOND.canond_swiglu_packed(gu_raw, gu_sc, doc_start, gate_cap, up_cap)
    else:
        gate_lin, up_lin = gu_raw.chunk(2, dim=-1)
        gate = gate_lin.float()
        up = up_lin.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_IS_COMPILED = False


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; SM90 Triton kernels run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _IS_COMPILED
    if _IS_COMPILED:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _IS_COMPILED = True


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 3))
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.use_fourier_rel = bool(c.get("use_fourier_rel", True))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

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

        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", True))
        self.post_attn_scale_init = float(c.get("post_attn_scale_init", 2.0))
        self.post_mlp_scale_init = float(c.get("post_mlp_scale_init", 0.5))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.post_attn_scale_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.post_mlp_scale_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        # Dense Value Residual from x0 (`DenseVE-b3`, sr-38 exp11): active on `(layer_idx % 3 == 0) or (not is_sliding)`
        if bool(c.get("use_dense_ve", False)):
            ve_mode = str(c.get("dense_ve_mode", "b3"))
        else:
            ve_mode = "none"
        if ve_mode == "b3":
            self.has_dense_ve = (layer_idx % 3 == 0) or (not self.is_sliding)
        elif ve_mode == "all":
            self.has_dense_ve = True
        elif ve_mode == "full":
            self.has_dense_ve = not self.is_sliding
        else:
            self.has_dense_ve = False
        if self.has_dense_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_bias = nn.Parameter(torch.zeros(KV))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_bias", None)

        # Boundary MSAR-12 (`sr-07/exp07`, `sr-15/exp09`): `<eos>`-isolated K=12 unit-anchor boundary depth source
        msar_mode = str(c.get("msar_mode", "full"))
        if bool(c.get("use_boundary_msar", False)):
            if msar_mode == "full":
                self.use_boundary_msar = self.is_block_boundary and (not self.is_sliding)
            else:
                self.use_boundary_msar = self.is_block_boundary
        else:
            self.use_boundary_msar = False
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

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

        self.x0_mlp_mode = str(c.get("x0_mlp_mode", "none"))
        self.x0_mlp_init = float(c.get("x0_mlp_init", 0.08))
        if self.x0_mlp_mode in ("pre", "post"):
            self.x0_mlp_gate = nn.Parameter(torch.tensor([self.x0_mlp_init], dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gate", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self._w_gu_bf16 = None
        self._gu_sconv_packed = None

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward_pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0, _, _ = meta
        dtype = hidden_states.dtype
        w_ve = self.ve_proj.weight if self.ve_proj is not None else None
        ve_gb = self.ve_gate_bias

        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = _INK_AR_V2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, out_dtype=dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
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
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0, w_ve, ve_gb, self.q_sconv,
                messages is None,
                getattr(self, "_w_qkvrs_packed", None),
                getattr(self, "_kv_sconv_packed", None),
            )
        else:
            if messages is None:
                q_in, k_in, v_in = _INK_AR_V2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, out_dtype=dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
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
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0, w_ve, ve_gb, self.q_sconv,
                getattr(self, "_w_qsr_packed", None),
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens, _, sl_bounds, fl_bounds = meta
        if self.use_fourier_rel:
            if q.is_cuda:
                if not (_HAS_TRITON and _INK_FOURIER is not None):
                    raise RuntimeError("CUDA Fourier attention requires Triton + inkling_attn_fourier")
                attn_out = _INK_FOURIER.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    near_win=self.fourier_rel_near, nfreq=self.fourier_rel_freqs,
                )
            else:
                rp_w = (
                    _INK_FOURIER.projected_rel_proj(
                        self.rel_proj.weight,
                        self.fourier_rel_near,
                        self.fourier_rel_freqs,
                    )
                    if _INK_FOURIER is not None
                    else self.rel_proj.weight
                )
                attn_out = inkling_attn_ref(
                    q, k, v, rel_states, rp_w, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )
        elif q.is_cuda:
            if not (
                _HAS_TRITON
                and _INK_ATTN is not None
                and q.dtype in (torch.bfloat16, torch.float16)
                and (self.hd & (self.hd - 1)) == 0
                and (self.d_rel & (self.d_rel - 1)) == 0
            ):
                raise RuntimeError("CUDA Inkling attention requires Triton + bf16/fp16")
            bounds = sl_bounds if self.is_sliding else fl_bounds
            attn_out = _INK_ATTN.inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                bounds=bounds,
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
        return attn_out

    def forward_post(self, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, _, _, same1, same2, same3, _, x0, _, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = _INK_AR_V2.unweighted_rms_norm_bf16(block_residual, self.eps, out_dtype=dtype)
            if self.msar_w12 is not None:
                u_msar = _INK_MSAR12.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = _INK_AR_V2.unweighted_rms_norm_bf16(u_msar, self.eps, out_dtype=dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            else:
                normed_br_msar = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            normed_br_msar = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        eval_packed = (not torch.is_grad_enabled()) and dtype == torch.bfloat16
        w_gu_pack = self._w_gu_bf16 if eval_packed else None
        gu_sc_pack = self._gu_sconv_packed if eval_packed else None

        if messages is None and self.x0_mlp_mode != "pre":
            h_mlp = _INK_AR_V2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, out_dtype=dtype
            )
            x0_anc = x0 if (self.x0_mlp_mode == "post" and self.x0_mlp_gate is not None) else None
            m_f32 = _MLP_POST(
                h_mlp, None,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, doc_start, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                dtype, self.post_mlp_scale, self.mlp_gate_sconv, self.mlp_up_sconv, w_gu_pack, gu_sc_pack,
                x0_anc, self.x0_mlp_gate,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            x0_anc = x0 if (self.x0_mlp_mode == "pre" and self.x0_mlp_gate is not None) else None
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, doc_start, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                dtype, self.post_mlp_scale, self.mlp_gate_sconv, self.mlp_up_sconv, w_gu_pack, gu_sc_pack,
                x0_anc, self.x0_mlp_gate,
            )
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(hidden_states, normed_blocks, messages, meta)
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        """Split-Attention Checkpointing fallback (`checkpoint(pre) -> fused_attn -> checkpoint(post)`)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )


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
        self.embed = nn.Embedding(self.c["vocab"], D)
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
        self.register_buffer("id_inv_tau", torch.ones(self.c["vocab"], dtype=torch.float32), persistent=True)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        if not _skip_init:
            self.init_weights(1337)

    def mark_weights_dirty(self):
        for blk in self.layers:
            blk._w_gu_bf16 = None
            blk._gu_sconv_packed = None
            blk._w_qkvrs_packed = None
            blk._kv_sconv_packed = None
            blk._w_qsr_packed = None

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        if dev.type == "meta":
            return
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape, gen=g):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if self.c.get("indep_head", True):
            g_head = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)
            self.lm_head.weight.copy_(tn(self.lm_head.weight.shape, gen=g_head) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)

        for blk in self.layers:
            blk._w_gu_bf16 = None
            blk._gu_sconv_packed = None
            blk._w_qkvrs_packed = None
            blk._kv_sconv_packed = None
            blk._w_qsr_packed = None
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
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(blk.post_attn_scale_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(blk.post_mlp_scale_init)
            if blk.has_dense_ve:
                blk.ve_proj.weight.mul_(0.5)
                blk.ve_gate_bias.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, blk.msar_w12.shape[0]):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
            if blk.mlp_gate_sconv is not None:
                blk.mlp_gate_sconv.zero_()
            if blk.mlp_up_sconv is not None:
                blk.mlp_up_sconv.zero_()
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.fill_(blk.x0_mlp_init)

    def reset_parameters(self, seed: int = 1337):
        return self.init_weights(seed)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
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
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        N = int(ids.numel())
        use_bf16 = ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if N == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=dt, device=ids.device)
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        use_fourier = bool(self.c.get("use_fourier_rel", True))
        if use_fourier:
            doc_start._split_band_pack = {}
            sl_bounds = fl_bounds = None
        elif _HAS_TRITON and _INK_ATTN is not None and ids.is_cuda and dt in (torch.bfloat16, torch.float16):
            sl_bounds, fl_bounds = _INK_ATTN.precompute_step_bounds(
                doc_start,
                doc_end,
                N,
                int(self.c["sliding_window_size"]),
                need_bwd=torch.is_grad_enabled(),
                rel_ext=int(self.c["rel_extent"]),
                cu_seqlens=cu_seqlens,
            )
        else:
            sl_bounds = fl_bounds = None

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        x0 = _INK_AR_V2.rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=dt)
        hidden_states = x0
        if self.use_smear:
            g_sm = 0.20 * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(dt)).float()
                + self.smear_bias.float()
            )
            if N > 1:
                has_prev = F.pad(same1, (0, 0, 1, 0))
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
                g_eff = g_sm * has_prev
                hidden_states = ((1.0 - g_eff) * hidden_states.float() + g_eff * prev_h).to(dt)
            else:
                hidden_states = (hidden_states.float() + 0.0 * g_sm).to(dt)

        need_x0 = bool(self.c.get("use_dense_ve", False)) or (str(self.c.get("x0_mlp_mode", "none")) in ("pre", "post"))
        ve_x0 = x0 if need_x0 else None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, ve_x0, sl_bounds, fl_bounds)
        normed_blocks: list = []

        n_layers = len(self.layers)
        ckpt_mode = int(self.c.get("checkpoint_loop", 0)) if torch.is_grad_enabled() else 0

        def _run_blk(blk: Block, h_cur, nb_cur, msgs_cur, do_ckpt: bool):
            if do_ckpt:
                if ckpt_mode == 1:
                    return blk.forward_split_ckpt(h_cur, nb_cur, msgs_cur, meta)
                return grad_ckpt(blk, h_cur, nb_cur, msgs_cur, meta, use_reentrant=False)
            return blk(h_cur, nb_cur, msgs_cur, meta)

        if n_passes <= 1:
            if ckpt_mode >= 2:
                ls_eff, le_eff = 0, n_layers
            else:
                ls_eff = min(max(0, int(self.c.get("loop_start", 0))), n_layers)
                le_eff = min(max(ls_eff, int(self.c.get("loop_end", 0))), n_layers)
            for li, blk in enumerate(self.layers):
                do_c = (ckpt_mode > 0) and (ls_eff <= li < le_eff)
                new_h, nbr0, nbr1 = _run_blk(blk, hidden_states, normed_blocks, None, do_c)
                if nbr0 is not None:
                    normed_blocks = [*normed_blocks, nbr0, nbr1] if nbr1 is not None else [*normed_blocks, nbr0]
                hidden_states = new_h
        else:
            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
            b_step = 2 if bool(self.c.get("use_boundary_msar", False)) else 1

            for blk in self.layers[:loop_start]:
                new_h, nbr0, nbr1 = blk(hidden_states, normed_blocks, None, meta)
                if nbr0 is not None:
                    normed_blocks = [*normed_blocks, nbr0, nbr1] if nbr1 is not None else [*normed_blocks, nbr0]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                new_h, nbr0, nbr1 = _run_blk(blk, hidden_states, normed_blocks, None, ckpt_mode > 0)
                if nbr0 is not None:
                    normed_blocks = [*normed_blocks, nbr0, nbr1] if nbr1 is not None else [*normed_blocks, nbr0]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + b_step:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps, dt)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    new_h, nbr0, nbr1 = _run_blk(blk, hidden_states, normed_blocks, msgs_i, ckpt_mode > 0)
                    if nbr0 is not None:
                        normed_blocks = [*normed_blocks, nbr0, nbr1] if nbr1 is not None else [*normed_blocks, nbr0]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr0, nbr1 = blk(hidden_states, normed_blocks, None, meta)
                if nbr0 is not None:
                    normed_blocks = [*normed_blocks, nbr0, nbr1] if nbr1 is not None else [*normed_blocks, nbr0]
                hidden_states = new_h

        if hasattr(doc_start, "_split_band_pack"):
            doc_start._split_band_pack.clear()
        return _INK_AR_V2.block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dtype=dt
        )

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Pre-casts trunk projections (preserving FP32 `rel_proj` & `lm_head`) and pre-packs WGMMA buffers on CUDA."""
        if self.embed.weight.device.type != "cuda":
            return self
        _BF16_TRUNK_PROJS = (
            "q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj",
            "sink_proj", "rel_linear", "gate_proj", "up_proj", "down_proj", "ve_proj",
        )
        for blk in self.layers:
            for pname in _BF16_TRUNK_PROJS:
                mod = getattr(blk, pname, None)
                if mod is not None and isinstance(mod, nn.Linear) and mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            blk._w_gu_bf16 = torch.cat((blk.gate_proj.weight.data, blk.up_proj.weight.data), dim=0).contiguous()
            if blk.mlp_gate_sconv is not None and blk.mlp_up_sconv is not None:
                blk._gu_sconv_packed = torch.cat((blk.mlp_gate_sconv.data, blk.mlp_up_sconv.data), dim=-1).contiguous()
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
        return self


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
        self._idtau_cache = None
        self._idtau_key = None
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

    def _get_id_inv_tau(self):
        it = getattr(self.model, "id_inv_tau", None)
        if it is None or it.numel() == 0:
            return None
        key = (it.device, it._version, int(it.data_ptr()))
        if self._idtau_key != key:
            it_f = it.detach().float().contiguous()
            self._idtau_cache = it_f if float((it_f - 1.0).abs().max().item()) > 1e-6 else None
            self._idtau_key = key
        return self._idtau_cache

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
        ids_flat = ids.reshape(-1)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        W_t = self._get_head_t(h.dtype)
        hb = self._get_head_bias()
        id_tau = self._get_id_inv_tau()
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
            if id_tau is not None:
                out[i:j].mul_(id_tau[ids_flat[i:j]].unsqueeze(1))
        return out.view(B, T, -1)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    ckpt_path = os.path.join(out_dir, "model.pt")
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    vocab_sz = int(cfg["model"]["vocab"])
    if "head_bias" not in sd:
        sd["head_bias"] = torch.zeros(vocab_sz, dtype=torch.float32, device=dev)
    if "id_inv_tau" not in sd:
        sd["id_inv_tau"] = torch.ones(vocab_sz, dtype=torch.float32, device=dev)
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
    # Zero-diff CUDA inference optimization: pre-cast trunk nn.Linear weights (preserving FP32 `rel_proj` & `lm_head`)
    # and pre-pack WGMMA QKV / `[w_gate; w_up]` buffers so scoring avoids per-window copies.
    if dev.type == "cuda":
        model.precast_eval_bf16_()
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
