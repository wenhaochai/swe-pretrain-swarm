"""Pure-Static Hopper SM90 Hybrid Copy-GAU + SwiGLU (`MHGAU`) + `IsoHomoCopyTikTok` + `DualSurface`.

Group B (Data efficiency & anti-memorization, `sr-26/exp04-dualsurf-roweq-static-900s`):
  - Builds on `sr-30/exp01-abl-noptr-900s@e5315ca0` (pure-static 243.4M Hybrid Copy-GAU + SwiGLU at native 32K)
    + `sr-54/codec-short-decode` (`short_decode`).
  - 100% pure-static causal trunk only.
  - Supports compile-away `DualSurface` (`InSurface` + `SurfHead`) during training that folds bit-exactly
    (`diff = 0.0`) into `embed.weight` and `lm_head.weight` before checkpoint save (`0.000 s` scoring overhead).
"""
import base64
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

import inkling_ckpt as _inkling_ckpt
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
from inkling_dyn_sconv import dyn_sconv_triton
from inkling_hydra_msconv import hydra_msconv
from inkling_static_sconv import static_sconv_triton, canon_sconv_triton
import lexical as LEX
from short_decode import decode as _short_decode
import triton_kernels as TK

try:
    import triton  # noqa: F401
    _HAS_TRITON_PKG = True
except ImportError:
    _HAS_TRITON_PKG = False

if _HAS_TRITON_PKG:
    import inkling_attnres_v2 as _ar_v2
    from inkling_attnres_v2 import (
        block_attn_res as _fused_block_attn_res,
        block_attn_res_rms_norm as _fused_block_attn_res_ln,
        block_attn_res_rms_norm_3way as _fused_block_attn_res_ln_3way,
        rms_norm_bf16 as _fused_rms_norm_bf16,
        unweighted_rms_norm_bf16 as _fused_unweighted_rms_norm_bf16,
        message_attn_res_all as _fused_message_attn_res_all,
    )
    from inkling_split_band_attn import inkling_split_band_attn as split_band_attn
    from inkling_attn_fourier import inkling_attn_fourier
    _HAS_INKLING_TRITON = True
else:
    _ar_v2 = None
    _fused_block_attn_res = None
    _fused_block_attn_res_ln = None
    _fused_block_attn_res_ln_3way = None
    _fused_rms_norm_bf16 = None
    _fused_unweighted_rms_norm_bf16 = None
    _fused_message_attn_res_all = None
    split_band_attn = None
    inkling_attn_fourier = None
    _HAS_INKLING_TRITON = False


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_INKLING_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok:
#   1. `[\r\n]+ *\p{N}{1,6}\t` collapses interior `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens,
#      preventing `\t` from absorbing Python/C/JS indentation spaces while aligning line-to-line RoPE distances.
#   2. Homomorphic RFC-8259 single/double JSON escape & newline+indent isolation (`-4.4%` tool_args tokens vs 32/exp02,
#      `-1.3%` total context tokens vs 30/exp03, `110+` bijective escape-conjugate pairs + `670+` gutter tokens).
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

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    mlp_dim=2048,
    layers=12,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    unet_skips=True,
    global_shift_nope=True,
    diag_beta_low=0.05,
    diag_beta_high=0.80,
    use_ctw_isocopy=True,
    use_holo=True,
    use_lexmix_v=True,
    use_ssmax=False,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 4096, 8192, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
    kv_sconv="kv",
    kv_sconv_taps=3,
    completep_alpha=0.5,
    completep_ref_layers=16.0,
    emb_drop=0.05,
    neftune_noise=0.0,
)

_FA3_CAPS = {}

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
        system_bodies=None,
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
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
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

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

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
            for j in range(read, i):
                out[j] = (pos, pos)
            out[i] = (pos, end)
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
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )



_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:      # "\\" -> "\\\\"
            out.extend(b"\\\\")
        elif ch == 34:    # '"' -> '\\"'
            out.extend(b'\\"')
        elif ch == 10:    # "\n" -> "\\n"
            out.extend(b"\\n")
        elif ch == 13:    # "\r" -> "\\r"
            out.extend(b"\\r")
        elif ch == 9:     # "\t" -> "\\t"
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs FST-inspired conjugate & canonicalization tables over `CopyTikTok` (`Mohri 2002` / `Knight & Graehl 1998`
    [unverified — offline recall]):
      - `phi_train[V]` (`int64`): SMEM HomoConj-CE auxiliary target (`-1` if none):
          * primary bidirectional RFC-8259 escape pairs (`raw <-> single-escaped`),
          * secondary double-escaped -> single-escaped (`\\\\n -> \\n`, `\\" -> \"`),
          * asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup (excluding many-to-one
        `cat -n` gutters so `w_{\\n}` never receives multi-row drift) for causal Dynamic Evaluation.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`)
        for `ToolArgsTokenTagger` prequential `args_copy` & IDF-gated hindsight `copy_src`.
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
    mr = tok.mergeable_ranks

    # Pass 1: find all single-token RFC-8259 escape edges `u -> esc(u)`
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

    # Separate primary (`raw -> single-escaped`) from secondary (`single-escaped -> double-escaped`)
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

    # Pass 2: asymmetric many-to-one `cat -n` gutter transducer (`\n    43\t -> \\n`, canonical `-> \n`)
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


class _EnsureContigGrad(torch.autograd.Function):
    """Zero-overhead guard ensuring dout reaching FlashAttention-3 C++ backward always has stride(-1) == 1."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int = 16, KV: int = 16, hd: int = 64):
    key = (H, KV, hd)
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
        wl = int(window) if window > 0 else None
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
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _sdpa_varlen_fallback(q, k, v, cu_seqlens, window: int):
    outs = []
    enable_gqa = q.shape[1] != k.shape[1]
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if window < 0 or window >= L:
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        else:
            idx = torch.arange(L, device=q.device)
            mask = (idx[None, :] <= idx[:, None]) & ((idx[:, None] - idx[None, :]) <= window)
            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], q.shape[2]))


def gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(window, 0),
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, window)
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens, window)


def rms_norm(x, w, eps: float):
    return TK.fused_rms_norm(x, w, eps)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()


def apply_partial_rope_f32(xf, cos, sin, r_dim: int):
    if r_dim <= 0:
        return xf
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], -1)
    xr_out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr_out, xs], -1)


def _apply_holo_ref(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
):
    """Exact eager/CPU reference for Spectral Negacyclic Holo-PPM* + AtomBridge."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    sqr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    sqi = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    skr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
    ski = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)

    yq_list = []
    yk_list = []
    for t in range(N):
        if bool(dk[t].item()):
            nsqr = xqr[t] + (ar * sqr - ai * sqi)
            nsqi = xqi[t] + (ai * sqr + ar * sqi)
            nskr = xkr[t] + (ar * skr - ai * ski)
            nski = xki[t] + (ai * skr + ar * ski)
            sqr, sqi, skr, ski = nsqr, nsqi, nskr, nski
        else:
            sqr, sqi = xqr[t], xqi[t]
            skr, ski = xkr[t], xki[t]
        rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
        yq_list.append(torch.cat([sqr * rsq, sqi * rsq], dim=-1))
        yk_list.append(torch.cat([skr * rsk, ski * rsk], dim=-1))

    yq = torch.stack(yq_list, dim=0)  # [N, H_holo, 32]
    yk = torch.stack(yk_list, dim=0)  # [N, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K
    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def gau_pre(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
):
    """Exact eager/CPU fallback pre-attention GAU projection (HoloPPM*-AtomBridge-LexMix-IsoCTW)."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)

    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)

    has_holo = bool(use_holo and (holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_f32(qf, cos, sin, r_dim)
    kf = apply_partial_rope_f32(kf, cos, sin, r_dim)

    has_rec = (rec_lin is not None) and (rec_log is not None) and (log_pos is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    if has_holo:
        qf, kf = _apply_holo_ref(
            qf, kf, ve.view(N, KV, hd).float(), doc_keep.reshape(-1),
            log_pos, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
        )
    elif do_shift and r_dim < hd and N > 1:
        k_hi = kf[:, :, r_dim:]
        k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out


def gau_post(
    x, u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU fallback post-attention GAU readout with Additive Isotropic CTW Bypass (`IsoCTW`)."""
    N = x.shape[0]
    dt = x.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)  # [N, H]
        p0 = torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float()))
        c0 = (p0 * s_iso.float().view(1, KV)).unsqueeze(-1)
        c1 = (2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))).unsqueeze(-1)
        db = diag_beta.view(1, KV, 2).to(dt).float()
        u_f = u.view(N, KV, 2, hd).float()
        g0 = ((u_f[:, :, 0, :] + c0) * (av_f + db[:, :, 0:1] * v_f)).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f)).to(dt)
        gated = torch.stack([g0, g1], dim=2).reshape(N, -1)
        o = F.linear(gated, wo.to(dt))
        return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return x + F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


_PRE, _POST = gau_pre, gau_post


def sconv_keep_masks(doc_keep, taps: int):
    """keep[j-1][t] is True when tokens t-j..t share one document (and one packed row)."""
    dk = doc_keep.reshape(-1)
    keeps = [dk]
    for j in range(2, int(taps) + 1):
        prev = torch.cat([torch.zeros_like(dk[: j - 1]), dk[: dk.shape[0] - (j - 1)]], dim=0)[: dk.shape[0]]
        keeps.append(keeps[-1] & prev)
    return keeps


def doc_start_from_keep(doc_keep: torch.Tensor) -> torch.Tensor:
    """Compute int32[N] document-start index per token from bool doc_keep (False at doc starts)."""
    dk = doc_keep.reshape(-1)
    N = dk.shape[0]
    if N == 0:
        return dk.new_zeros(0, dtype=torch.int32)
    starts = (~dk).clone()
    starts[0] = True
    pos_starts = torch.nonzero(starts).reshape(-1)
    seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1
    return pos_starts[seg_id].to(torch.int32).contiguous()


def kv_short_conv(x, w, keeps, doc_start=None):
    """Doc-isolated causal depthwise short conv on attention K or V (Inkling 2 sconv, zero-init residual form):
    y_t = x_t + sum_j w_j * x_{t-j}; lags never cross a document start, so y_t depends only on x_{<=t}.
    Uses zero-compile SM90 Triton `canon_sconv_triton` for 3-tap conv (~33 GiB VRAM saved on 24L MHGAU!)."""
    N = x.shape[0]
    if N == 0:
        return x
    if len(keeps) == 3 and doc_start is not None:
        C = x.numel() // N
        w4 = torch.cat([w.new_zeros(1, C), w.reshape(3, C)], dim=0).unsqueeze(1)
        y = canon_sconv_triton(x.reshape(N, C).contiguous(), w4, doc_start)
        return y.view_as(x)
    xf = x.reshape(N, -1).float()
    C = xf.shape[1]
    wv = w.view(len(keeps), C).float()
    y = xf
    for j, kp in enumerate(keeps, start=1):
        lag = torch.cat([xf.new_zeros(min(j, N), C), xf[: max(0, N - j)]], dim=0)
        y = y + lag * (wv[j - 1].view(1, C) * kp.view(N, 1).float())
    return y.to(x.dtype).view_as(x).contiguous()


_KVCONV = kv_short_conv


def compile_blocks(**kw):
    """No-op when custom Triton SM90 kernels are active (`0.0s` trunk Inductor compilation overhead)."""
    global _PRE, _POST, _KVCONV
    if torch.cuda.is_available():
        _KVCONV = torch.compile(kv_short_conv, dynamic=False)
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


class MHGAULayer(nn.Module):
    """Single GAU-class block jointly performing attention, copy/induction, and 4x gated FFN: O = W_o(U * (A V))."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        g_u = int(c.get("gate_groups", 2))
        r_dim = int(c.get("rope_dim", hd // 2))
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        assert H % KV == 0 and g_u >= 1 and r_dim % 2 == 0 and 0 <= r_dim <= hd
        EQ, EKV, EU = H * hd, KV * hd, H * g_u * hd
        self.layer_idx = layer_idx
        self.H, self.KV, self.G_q, self.g_u, self.hd = H, KV, H // KV, g_u, hd
        self.EQ, self.EKV, self.EU = EQ, EKV, EU
        self.r_dim, self.veg_dim, self.eps = r_dim, veg_dim, c["eps"]
        self.beta_low = float(c.get("diag_beta_low", 0.20))
        self.beta_high = float(c.get("diag_beta_high", 0.80))

        sched = c.get("window_schedule")
        if sched:
            w_raw = int(sched[layer_idx % len(sched)])
            self.window = -1 if (w_raw < 0 or layer_idx == c["layers"] - 1) else w_raw
        else:
            pat = c.get("window_pattern", "SSSL").upper()
            is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == c["layers"] - 1)
            self.window = -1 if is_long else int(c.get("short_window", -1))

        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and ((layer_idx % 6) >= 2 or self.window < 0 or self.window >= 4096)
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and (self.window < 0)
        self.use_recency = bool(c.get("use_recency", False)) and (r_dim == 32)
        self.use_lexsym_init = bool(c.get("use_lexsym_init", False))
        self.use_ctw = bool(c.get("use_ctw_isocopy", False)) and (g_u == 2) and (H == KV)
        self.holo_gammas = tuple(float(x) for x in c.get("holo_gammas", (0.35, 0.65, 0.82)))
        self.atom_init = float(c.get("atom_init", 0.25))
        self.s_iso_init = float(c.get("s_iso_init", 0.25))
        self.ctw0_diag_init = float(c.get("ctw0_diag_init", 0.5))
        self.ctw0_bias_init = float(c.get("ctw0_bias_init", -2.0))

        self.w_u = nn.Linear(D, EU, bias=False)
        self.w_v = nn.Linear(D, EKV, bias=False)
        self.w_q = nn.Linear(D, EQ, bias=False)
        self.w_k = nn.Linear(D, EKV, bias=False)
        self.w_o = nn.Linear(EU, D, bias=False)
        self.w_ve = nn.Linear(D, EKV, bias=False)

        self.ve_gate = nn.Parameter(torch.zeros(KV * veg_dim))
        self.diag_beta = nn.Parameter(self._make_beta_init())
        self.q_norm = nn.Parameter(torch.ones(EQ))
        self.k_norm = nn.Parameter(torch.ones(EKV))
        self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
        if self.use_ssmax:
            self.ss_gain = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("ss_gain", None)
        if self.use_recency:
            self.rec_lin = nn.Parameter(torch.zeros(H))
            self.rec_log = nn.Parameter(torch.zeros(H))
        else:
            self.register_parameter("rec_lin", None)
            self.register_parameter("rec_log", None)
        if self.use_holo:
            self.holo_logit = nn.Parameter(self._make_holo_logit_init())
            self.holo_scale_q = nn.Parameter(torch.ones(H))
            self.holo_scale_k = nn.Parameter(torch.ones(H))
            self.atom_q = nn.Parameter(self._make_atom_init())
            self.atom_k = nn.Parameter(self._make_atom_init())
        else:
            self.register_parameter("holo_logit", None)
            self.register_parameter("holo_scale_q", None)
            self.register_parameter("holo_scale_k", None)
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)
        self.register_parameter("k_sink", None)
        if self.use_ctw:
            self.w_ctw0 = nn.Parameter((torch.eye(H) * self.ctw0_diag_init).reshape(-1))
            self.b_ctw0 = nn.Parameter(torch.full((H,), self.ctw0_bias_init))
            self.w_ctw1 = nn.Parameter(torch.zeros(H * H))
            self.b_ctw1 = nn.Parameter(torch.zeros(H))
            self.s_iso = nn.Parameter(torch.full((H,), self.s_iso_init))
        else:
            self.register_parameter("w_ctw0", None)
            self.register_parameter("b_ctw0", None)
            self.register_parameter("w_ctw1", None)
            self.register_parameter("b_ctw1", None)
            self.register_parameter("s_iso", None)
        sc_mode = str(c.get("kv_sconv", "") or "").lower()
        self.sconv_taps = int(c.get("kv_sconv_taps", 3))
        if "k" in sc_mode:
            self.k_conv = nn.Parameter(torch.zeros(self.sconv_taps * EKV))
        else:
            self.register_parameter("k_conv", None)
        if "v" in sc_mode:
            self.v_conv = nn.Parameter(torch.zeros(self.sconv_taps * EKV))
        else:
            self.register_parameter("v_conv", None)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        self.mlp_dim = int(c.get("mlp_dim", 0))
        if self.mlp_dim > 0:
            self.w_gate = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_up = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_down = nn.Linear(self.mlp_dim, D, bias=False)
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)

    def _make_beta_init(self) -> torch.Tensor:
        if self.g_u == 1:
            return torch.full((self.H,), 0.5 * (self.beta_low + self.beta_high), dtype=torch.float32)
        ramp = torch.linspace(self.beta_low, self.beta_high, steps=self.g_u, dtype=torch.float32)
        return ramp.repeat(self.H)

    def _make_holo_logit_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        q_sz = self.H // 4
        for q_idx, g_val in enumerate(self.holo_gammas[:3], start=1):
            p = min(max(g_val / 0.90, 1e-4), 1.0 - 1e-4)
            logit = math.log(p / (1.0 - p))
            t[q_idx * q_sz : (q_idx + 1) * q_sz] = logit
        return t

    def _make_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.H, dtype=torch.float32)
        t[self.H // 4 :] = self.atom_init
        return t

    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        u, v, q, k = _PRE(
            x, x0, skip,
            self.resid_scale, self.x0_scale, self.skip_scale, self.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, self.holo_scale_q, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
        )
        k_att, v_att = k, v
        if self.k_conv is not None or self.v_conv is not None:
            keeps = sconv_keep_masks(doc_keep, self.sconv_taps)
            ds_kv = doc_start_from_keep(doc_keep) if self.sconv_taps == 3 else None
            if self.k_conv is not None:
                k_att = _KVCONV(k, self.k_conv, keeps, ds_kv)
            if self.v_conv is not None:
                v_att = _KVCONV(v, self.v_conv, keeps, ds_kv)
        av = gau_varlen_attn(q, k_att, v_att, cu_seqlens, max_seqlen, self.window)
        x_mid = _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.mlp_dim > 0:
            h_mlp = rms_norm(x_mid, self.mlp_layernorm, self.eps)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
        return x_mid


class MHGAU(nn.Module):
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW Hybrid Copy-GAU+SwiGLU."""

    def __init__(self, c: dict, init_weights: bool = True):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        self.emb_drop = float(c.get("emb_drop", 0.0))
        self.neftune_noise = float(c.get("neftune_noise", 0.0))
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.readout_mode = str(self.c.get("readout_mode", "linear"))
        self.learn_marginal_bias = bool(self.c.get("learn_marginal_bias", False)) and (
            self.readout_mode in ("tanh30_pre", "linear_mb")
        )
        if self.readout_mode != "linear":
            if self.learn_marginal_bias:
                self.marginal_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
            else:
                self.register_buffer("marginal_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
            self.register_buffer("logit_scale", torch.ones(1, dtype=torch.float32), persistent=True)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        if init_weights:
            self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            if self._packed_ws is None:
                D = self.c["hidden"]
                L = len(self.layers)
                EKV = self.layers[0].EKV
                EU = self.layers[0].EU
                EQ = self.layers[0].EQ
                D_ff = self.layers[0].mlp_dim
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [
                        torch.empty((2 * D_ff, D), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                    "w_down": [
                        torch.empty((D, D_ff), dtype=torch.bfloat16, device=dev) if blk.mlp_dim > 0 else None
                        for blk in self.layers
                    ],
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            EKV = self.layers[0].EKV
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                w_uvqk = ws["w_uvqk"][i]
                EU, EQ = blk.EU, blk.EQ
                w_uvqk[:EU].copy_(blk.w_u.weight)
                w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                ws["w_o"][i].copy_(blk.w_o.weight)
                if blk.mlp_dim > 0:
                    w_gu = ws["w_gu"][i]
                    w_gu[:blk.mlp_dim].copy_(blk.w_gate.weight)
                    w_gu[blk.mlp_dim:].copy_(blk.w_up.weight)
                    ws["w_down"][i].copy_(blk.w_down.weight)
            self._ws_dirty = False
            return ws

    def disable_compile(self):
        self._compile_disabled = True

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = self.c["hidden"]

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)
        if self.readout_mode != "linear":
            self.marginal_bias.zero_()
            self.logit_scale.fill_(1.0)

        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            blk.resid_scale.fill_(1.1)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            if blk.ss_gain is not None:
                blk.ss_gain.zero_()
            if blk.rec_lin is not None:
                blk.rec_lin.zero_()
                blk.rec_log.zero_()
            if blk.holo_logit is not None:
                blk.holo_logit.copy_(blk._make_holo_logit_init().to(blk.holo_logit.device))
                blk.holo_scale_q.fill_(1.0)
                blk.holo_scale_k.fill_(1.0)
                blk.atom_q.copy_(blk._make_atom_init().to(blk.atom_q.device))
                blk.atom_k.copy_(blk._make_atom_init().to(blk.atom_k.device))
            if blk.use_lexsym_init and blk.use_holo:
                q_sz = blk.H // 4
                wq_v = blk.w_q.weight.view(blk.H, blk.hd, -1)
                wk_v = blk.w_k.weight.view(blk.KV, blk.hd, -1)
                wk_v[q_sz:, blk.r_dim:, :].copy_(wq_v[q_sz:, blk.r_dim:, :])
            if blk.k_sink is not None:
                blk.k_sink.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_(
                    (torch.eye(blk.H, device=blk.w_ctw0.device, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1)
                )
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            if blk.k_conv is not None:
                blk.k_conv.zero_()
            if blk.v_conv is not None:
                blk.v_conv.zero_()
            blk.input_layernorm.fill_(1.0)
            cp_alpha = float(self.c.get("completep_alpha", 0.5))
            cp_ref = float(self.c.get("completep_ref_layers", 16.0))
            post_ln_init = (cp_ref / max(1.0, float(len(self.layers)))) ** cp_alpha
            blk.post_gau_layernorm.fill_(post_ln_init)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(post_ln_init)
        self._ws_dirty = True

    def _resolve_aux_masks(self, ids_flat, doc_keep, log_pos, sink_local):
        dk_flat = doc_keep.reshape(-1)
        sink_global = ~dk_flat
        if sink_local is None:
            eot_id = int(self.c.get("eot_id", -1))
            sink_local = (sink_global | (ids_flat == eot_id)) if eot_id >= 0 else sink_global
        else:
            sink_local = sink_local.reshape(-1)
        if log_pos is None:
            N = ids_flat.shape[0]
            if N == 0:
                log_pos = torch.zeros(0, dtype=torch.float32, device=ids_flat.device)
            else:
                s_flat = sink_global.clone()
                s_flat[0] = True
                pos_starts = torch.nonzero(s_flat).reshape(-1)
                seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
                pos_ids = torch.arange(N, dtype=torch.long, device=ids_flat.device) - pos_starts[seg_id]
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        else:
            log_pos = log_pos.reshape(-1)
        return dk_flat, log_pos, sink_global, sink_local

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
        return_mid: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            raw = LEX.embed(ids_flat, self.embed.weight, self.surface_rows).to(dt)
        else:
            raw = self.embed(ids_flat).to(dt)
        if self.training:
            if self.neftune_noise > 0.0:
                rms_r = raw.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                noise = (torch.rand_like(raw, dtype=torch.float32) * 2.0 - 1.0) * (rms_r * self.neftune_noise)
                raw = (raw.float() + noise).to(dt)
            if self.emb_drop > 0.0:
                raw = F.dropout(raw, p=self.emb_drop, training=True)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        L = len(self.layers)
        mid_idx = max(0, L // 2 - 1)
        h_mid = None
        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
        )
        if use_triton_fast:
            direct_leaf = (bf16_layer_views is not None) and (w_ve_all_leaf is not None)
            if direct_leaf:
                w_ve_all = w_ve_all_leaf
                w_ve_params = ()
            else:
                if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                    ws = self._refresh_packed_bf16()
                else:
                    ws = self._packed_ws
                w_ve_all = ws["w_ve_all"]
                w_ve_params = ws["w_ve_params"]

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            n_enc = L // 2
            skips = []
            x = raw

            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, b0.x0_scale, None,
                b0.input_layernorm, b0.eps,
            )
            has_kv_sconv = any(b.k_conv is not None or b.v_conv is not None for b in self.layers)
            sc_keeps = sconv_keep_masks(dk_flat, b0.sconv_taps) if has_kv_sconv else None
            sc_doc_start = doc_start_from_keep(dk_flat) if (has_kv_sconv and b0.sconv_taps == 3) else None

            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                if direct_leaf:
                    lv = bf16_layer_views[i]
                    W_uvqk_l, W_o_l = lv[0], lv[1]
                    W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    None if direct_leaf else blk.w_u.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                )
                k_att = _KVCONV(k, blk.k_conv, sc_keeps, sc_doc_start) if blk.k_conv is not None else k
                v_att = _KVCONV(v, blk.v_conv, sc_keeps, sc_doc_start) if blk.v_conv is not None else v
                av = gau_varlen_attn(q, k_att, v_att, cu_seqlens, max_seqlen, blk.window)

                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        if nxt.use_skip:
                            if i < n_enc:
                                skip_next = None
                                skip_is_self = True
                            elif skips:
                                skip_next = skips.pop()
                                skip_is_self = False
                            else:
                                skip_next = None
                                skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False

                        x, h = TK._SwiGLUPostPreFusedFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm,
                            x0, skip_next,
                            nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt.input_layernorm,
                            skip_is_self, direct_leaf, blk.eps,
                        )
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
                        if return_mid and i == mid_idx:
                            h_mid = x
                    else:
                        h_final = TK._SwiGLUPostFinalNormFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm, self.norm,
                            direct_leaf, blk.eps,
                        )
                        if return_mid:
                            return h_final, (h_mid if h_mid is not None else h_final)
                        return h_final
                elif i < L - 1:
                    nxt = self.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips:
                            skip_next = skips.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False

                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
                    if return_mid and i == mid_idx:
                        h_mid = x
                else:
                    h_final = TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )
                    if return_mid:
                        return h_final, (h_mid if h_mid is not None else h_final)
                    return h_final

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
            if return_mid and i == mid_idx:
                h_mid = x
        h_final = rms_norm(x, self.norm, self.c["eps"])
        if return_mid:
            return h_final, (h_mid if h_mid is not None else h_final)
        return h_final


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T]).
    Strictly causal: every element at index t depends only on ids_2d[:, :t].
    """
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


# ==============================================================================
# Scaled Inkling 2 Mini (`D=1024`, 12 physical -> 24 logical visits `3+3x6+3`)
# + Group D SM90 Kernels (`inkling_split_band_attn`, `inkling_static_sconv`, `inkling_dyn_sconv`, `inkling_attnres`, `inkling_ckpt`)
# ==============================================================================
# Unlooped 24L `Inkling 2 Mini` + 5-Kernel Group D SM90 Stack (`SplitBandAttn`,
# `static_sconv_triton`, `dyn_sconv_triton`, `block_attn_res`, `split_block`) +
# `SublayerScale(2.0, 0.5)` + `BoundaryLexMixV` + `Smear` + `asym23 + marginal_bias`
# ==============================================================================
INKLING_CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1280,
    inter=3840,
    layers=12,
    heads=20,
    kv_heads=5,
    head_dim=64,
    sliding_window_size=1024,
    full_attn_offset=5,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=6,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=6,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    emb_drop=0.0,
    use_subscale=False,
    attn_subscale_init=2.0,
    mlp_subscale_init=0.5,
    lexmix_layers=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    use_smear=True,
    use_q_canon=True,
    q_canon_gain=1.0,
    use_canon_d=True,
    canon_d_gain=3.0,
    use_hydra_source=True,
    hydra_source_init_std=0.02,
    reset_boundary=False,
    pack_mlp_fwd=True,
    use_hydra=True,
    hydra_dim=64,
    hydra_drop=0.10,
    use_asym23=True,
    readout_mode="tanh30_pre",
    learn_marginal_bias=False,
    indep_head=True,
    ve_layers=[],
    ve_gate_dim=32,
    ve_init_std=0.01,
)


def inkling_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Zero-sync linear `repeat_interleave` document metadata + per-step `_sr48_pack` cache (`0` `same1..3` allocs)."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    start, end = (v.contiguous() for v in bounds.unbind(1))
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    start._sr48_pack = {}
    return start, end, scale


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
    act_dt = torch.bfloat16 if prev_hidden.is_cuda else torch.float32
    return out.to(act_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    act_dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(act_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(act_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(act_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


def _block_attn_res_ln_impl(
    normed_blocks: list, partial: torch.Tensor, query, ln_w: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    h = partial if query is None else _block_attn_res_impl(normed_blocks, partial, query, eps)
    return rms_norm_f32(h, ln_w, eps).to(out_dtype)


def _block_attn_res_ln_3way_impl(
    normed_blocks: list, partial: torch.Tensor, query,
    q_ln_w: torch.Tensor, k_ln_w: torch.Tensor, v_ln_w: torch.Tensor, eps: float, out_dtype: torch.dtype
):
    if query is None:
        qh = kh = vh = partial
    else:
        qh, kh, vh = _block_attn_res_impl(normed_blocks, partial, query, eps)
    return (
        rms_norm_f32(qh, q_ln_w, eps).to(out_dtype),
        rms_norm_f32(kh, k_ln_w, eps).to(out_dtype),
        rms_norm_f32(vh, v_ln_w, eps).to(out_dtype),
    )


def _unweighted_rms_norm_act_impl(x: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return unweighted_rms_norm_f32(x, eps).to(out_dtype)


_BLOCK_AR = _fused_block_attn_res if _HAS_INKLING_TRITON else _block_attn_res_impl
_BLOCK_AR_LN = _fused_block_attn_res_ln if _HAS_INKLING_TRITON else _block_attn_res_ln_impl
_BLOCK_AR_LN_3WAY = _fused_block_attn_res_ln_3way if _HAS_INKLING_TRITON else _block_attn_res_ln_3way_impl
_UNWEIGHTED_RMS_NORM = _fused_unweighted_rms_norm_bf16 if _HAS_INKLING_TRITON else _unweighted_rms_norm_act_impl
_MSG_GATE = _msg_gate_fn


class _GateUp(torch.autograd.Function):
    """Forward-only packed `[wg; wu]` GEMM with exact separate-rounding backward (`sr-54`, 0.0 diff)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor):
        gu = F.linear(h, torch.cat((wg, wu), dim=0))
        ctx.save_for_backward(h, wg, wu)
        return gu.split((wg.size(0), wu.size(0)), dim=1)

    @staticmethod
    def backward(ctx, dg: torch.Tensor, du: torch.Tensor):
        h, wg, wu = ctx.saved_tensors
        dg, du = dg.contiguous(), du.contiguous()
        return (du @ wu) + (dg @ wg), dg.t() @ h, du.t() @ h


class _GateUpCat(torch.autograd.Function):
    """Forward-only packed `[wg; wu]` GEMM returning `[N, 2I]` directly for `Canon-D` with exact separate bwd."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor):
        gu = F.linear(h, torch.cat((wg, wu), dim=0))
        ctx.save_for_backward(h, wg, wu)
        ctx.ng = wg.size(0)
        ctx.nu = wu.size(0)
        return gu

    @staticmethod
    def backward(ctx, dgu: torch.Tensor):
        h, wg, wu = ctx.saved_tensors
        dg, du = dgu.split((ctx.ng, ctx.nu), dim=1)
        dg, du = dg.contiguous(), du.contiguous()
        return (du @ wu) + (dg @ wg), dg.t() @ h, du.t() @ h


class CanonicalHydraNGram(nn.Module):
    """Anti-memorizing Canonical-Surface `{2, 3}`-Gram Hydra Depth Source (`<eos>`-isolated, step-0 identity).

    Hashes canonical `DualSurface` lemma IDs (`canon_lut[ids]`) over 4 bigram + 4 trigram compact prime
    tables (`32,519 x d_h`, packed into 1 `nn.Embedding`), applies training dropout + RMSNorm + linear
    projection + RMSNorm, and injects via zero-init `tanh(gate)` into layer-0 residual (propagated to
    `normed_blocks[0]` for all 24 layers' Block AttnRes).
    """

    PRIMES = (4093, 4091, 4079, 4073, 4057, 4051, 4049, 4027)
    # 31-bit odd multipliers (`c * M <= 32768 * 3.8e9 << 2^63`, zero signed int64 overflow)
    M1 = (2654435761, 2246822519, 3266489917, 668265263, 374761393, 1597334677, 2971215073, 2147483647)
    M2 = (2246822519, 3266489917, 668265263, 2654435761, 2971215073, 2147483647, 374761393, 1597334677)
    M3 = (0, 0, 0, 0, 2654435761, 3266489917, 2246822519, 668265263)

    def __init__(self, vocab: int, hidden: int, head_dim: int = 64, drop: float = 0.10, eps: float = 1e-6):
        super().__init__()
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.head_dim = int(head_dim)
        self.drop = max(0.0, float(drop))
        self.eps = float(eps)
        offsets = []
        cur = 0
        for p in self.PRIMES:
            offsets.append(cur)
            cur += p
        self.total_rows = cur
        self.register_buffer("canon_lut", torch.arange(self.vocab, dtype=torch.int32), persistent=True)
        self._offsets_tuple = tuple(offsets)
        self._init_hash_buffers(self.canon_lut.device)
        self.table = nn.Embedding(self.total_rows, self.head_dim)
        self.proj = nn.Linear(8 * self.head_dim, self.hidden, bias=False)
        self.gate = nn.Parameter(torch.zeros(self.hidden))

    def _init_hash_buffers(self, dev: torch.device):
        self.register_buffer("_primes", torch.tensor(self.PRIMES, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_offsets", torch.tensor(self._offsets_tuple, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m1", torch.tensor(self.M1, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m2", torch.tensor(self.M2, dtype=torch.int64, device=dev).view(1, 8), persistent=False)
        self.register_buffer("_m3", torch.tensor(self.M3, dtype=torch.int64, device=dev).view(1, 8), persistent=False)

    @torch.no_grad()
    def set_canon_lut(self, lut: torch.Tensor):
        n = min(self.vocab, int(lut.numel()))
        self.canon_lut[:n].copy_(lut[:n].to(device=self.canon_lut.device, dtype=torch.int32))

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, act_dt: torch.dtype) -> torch.Tensor:
        N = ids.numel()
        if N <= 1:
            return torch.zeros((N, self.hidden), dtype=torch.float32, device=ids.device)
        c0 = self.canon_lut.index_select(0, ids).to(torch.int64)
        pos = torch.arange(N, device=ids.device, dtype=torch.int32)
        has1 = pos > doc_start
        has2 = (pos - 1) > doc_start
        c1 = torch.where(has1, F.pad(c0[:-1], (1, 0)), 0)
        if N > 2:
            c2 = torch.where(has2, F.pad(c0[:-2], (2, 0)), 0)
        else:
            c2 = torch.zeros_like(c0)
        h = (
            (c0.unsqueeze(1) * self._m1)
            ^ (c1.unsqueeze(1) * self._m2)
            ^ (c2.unsqueeze(1) * self._m3)
        ) & 0x7FFFFFFFFFFFFFFF
        idx = torch.remainder(h, self._primes) + self._offsets
        e = self.table(idx)
        valid = torch.cat(
            (has1.unsqueeze(1).expand(N, 4), has2.unsqueeze(1).expand(N, 4)), dim=1
        ).unsqueeze(-1)
        e = e.masked_fill(~valid, 0.0).reshape(N, 8 * self.head_dim)
        if self.training and self.drop > 0.0:
            e = F.dropout(e, p=self.drop, training=True)
        e_norm = unweighted_rms_norm_f32(e, self.eps).to(act_dt)
        proj = F.linear(e_norm, self.proj.weight.to(act_dt))
        proj_norm = unweighted_rms_norm_f32(proj, self.eps)
        return torch.tanh(self.gate.float()) * proj_norm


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
    q_canon_w: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    doc_start: torch.Tensor,
    x0: torch.Tensor,
    w_ve: torch.Tensor,
    ve_gate_w: torch.Tensor,
    ve_gate_b: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    q_canon_gain: float = 1.0,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(act_dt))
    if q_canon_w is not None:
        qc_w = q_canon_w if q_canon_gain == 1.0 else (q_canon_w * q_canon_gain)
        q_raw = canon_sconv_triton(q_raw, qc_w, doc_start)
    q = scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(act_dt))
    k_conv = static_sconv_triton(k_raw, k_sconv_w, doc_start).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if x0 is not None and w_ve is not None:
        ve_proj = F.linear(x0, w_ve.to(act_dt)).view(N, KV, hd)
        gd = ve_gate_w.shape[-1]
        g_logits = F.linear(v_in[:, :gd], ve_gate_w.squeeze(1).to(act_dt)).float() + ve_gate_b.float()
        sig = torch.sigmoid(g_logits).unsqueeze(-1)
        v_raw = (
            2.0 * (1.0 - sig) * v_raw.view(N, KV, hd).float() + 2.0 * sig * ve_proj.float()
        ).to(act_dt).view(N, KV * hd)
    v_conv = static_sconv_triton(v_raw, v_sconv_w, doc_start).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(act_dt)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_canon_w: torch.Tensor,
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
    doc_start: torch.Tensor,
    x0: torch.Tensor,
    w_ve: torch.Tensor,
    ve_gate_w: torch.Tensor,
    ve_gate_b: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    q_canon_gain: float = 1.0,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(act_dt))
    if q_canon_w is not None:
        qc_w = q_canon_w if q_canon_gain == 1.0 else (q_canon_w * q_canon_gain)
        q_raw = canon_sconv_triton(q_raw, qc_w, doc_start)
    q = (scaled_l2_clip(q_raw.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(act_dt)

    k_raw = F.linear(k_in, wk.to(act_dt))
    k_conv = dyn_sconv_triton(k_raw, k_in, k_static_w, k_wproj, doc_start, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if x0 is not None and w_ve is not None:
        ve_proj = F.linear(x0, w_ve.to(act_dt)).view(N, KV, hd)
        gd = ve_gate_w.shape[-1]
        g_logits = F.linear(v_in[:, :gd], ve_gate_w.squeeze(1).to(act_dt)).float() + ve_gate_b.float()
        sig = torch.sigmoid(g_logits).unsqueeze(-1)
        v_raw = (
            2.0 * (1.0 - sig) * v_raw.view(N, KV, hd).float() + 2.0 * sig * ve_proj.float()
        ).to(act_dt).view(N, KV * hd)
    v_conv = dyn_sconv_triton(v_raw, v_in, v_static_w, v_wproj, doc_start, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(act_dt)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(act_dt)
    return q, k, v, rel_states, sinks


def _apply_ve_fn(v: torch.Tensor, v_in: torch.Tensor, ve: torch.Tensor, ve_gate: torch.Tensor) -> torch.Tensor:
    gd = ve_gate.shape[1]
    gain = (2.0 * torch.sigmoid(F.linear(v_in[:, :gd], ve_gate.to(v_in.dtype)).float())).to(v.dtype)
    return v + gain.unsqueeze(-1) * ve.to(v.dtype)


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(act_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(act_dt)
    proj = F.linear(gated, wo.to(act_dt))
    return static_sconv_triton(proj, pa_sconv_w, doc_start).float()


def _mlp_normed_and_sconv(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    canon_d_w: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pack_mlp_fwd: bool,
    canon_d_gain: float = 1.0,
):
    act_dt = h.dtype
    if canon_d_w is not None:
        gu = _GateUpCat.apply(h, wg.to(act_dt), wu.to(act_dt))
        cd_w = canon_d_w if canon_d_gain == 1.0 else (canon_d_w * canon_d_gain)
        gu = canon_sconv_triton(gu, cd_w, doc_start)
        gate_t, up_t = gu.split((wg.size(0), wu.size(0)), dim=1)
        gate = gate_t.float()
        up = up_t.float()
    elif pack_mlp_fwd:
        gate_t, up_t = _GateUp.apply(h, wg.to(act_dt), wu.to(act_dt))
        gate = gate_t.float()
        up = up_t.float()
    else:
        gate = F.linear(h, wg.to(act_dt)).float()
        up = F.linear(h, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    return static_sconv_triton(out, pm_sconv_w, doc_start).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    canon_d_w: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pack_mlp_fwd: bool,
    canon_d_gain: float = 1.0,
):
    act_dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    return _mlp_normed_and_sconv(
        h, wg, wu, wd, canon_d_w, pm_sconv_w, doc_start, gate_cap, up_cap, pack_mlp_fwd, canon_d_gain
    )


def _hydra_post_fn(cat_f32: torch.Tensor, proj_w: torch.Tensor, eps: float, act_dt: torch.dtype) -> torch.Tensor:
    cat_n = unweighted_rms_norm_f32(cat_f32, eps).to(act_dt)
    proj_out = F.linear(cat_n, proj_w.to(act_dt))
    return unweighted_rms_norm_f32(proj_out, eps).to(act_dt)


class HydraMSConvSource(nn.Module):
    """Fused `<eos>`-isolated `{4, 8, 12}`-tap multi-scale conv source prepended as `normed_blocks[0]`."""

    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.width = int(width)
        self.eps = float(eps)
        self.taps24 = nn.Parameter(torch.zeros((24, 1, self.width), dtype=torch.float32))
        self.proj = nn.Linear(self.width * 3, self.width, bias=False, dtype=torch.float32)

    def forward(self, x0: torch.Tensor, doc_start: torch.Tensor, act_dt: torch.dtype) -> torch.Tensor:
        cat_f32 = hydra_msconv(x0, self.taps24, doc_start)
        return _HYDRA_POST(cat_f32, self.proj.weight, self.eps, act_dt)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_APPLY_VE = _apply_ve_fn
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_normed_and_sconv
_HYDRA_POST = _hydra_post_fn
_INKLING_COMPILED = False


def reset_inkling_compiled():
    global _SLIDE_PRE, _FULL_PRE, _APPLY_VE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_POST, _INKLING_COMPILED
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _APPLY_VE = _apply_ve_fn
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_normed_and_sconv
    _MSG_GATE = _msg_gate_fn
    _HYDRA_POST = _hydra_post_fn
    _INKLING_COMPILED = False


def compile_inkling_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; custom Triton ops run opaquely."""
    global _SLIDE_PRE, _FULL_PRE, _APPLY_VE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _HYDRA_POST, _INKLING_COMPILED
    if _INKLING_COMPILED or not torch.cuda.is_available():
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _APPLY_VE = torch.compile(_apply_ve_fn, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_normed_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_POST = torch.compile(_hydra_post_fn, **kw)
    _INKLING_COMPILED = True


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        n_passes = int(c.get("loop_num_passes", 1))
        self.layer_idx = layer_idx
        full_off = int(c.get("full_attn_offset", 3)) % 6
        self.is_sliding = (layer_idx % 6 != full_off)
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 0))
        self.is_loop_layer = (n_passes > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.reset_boundary = bool(c.get("reset_boundary", True))
        self.q_canon_gain = float(c.get("q_canon_gain", 1.0))
        self.canon_d_gain = float(c.get("canon_d_gain", 1.0))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        if layer_idx > 0 or bool(c.get("use_hydra_source", False)):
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
        if bool(c.get("use_q_canon", False)):
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_canon", None)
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

        raw_lex = c.get("lexmix_layers", ())
        lexmix_set = {int(x) for x in raw_lex} if raw_lex else set()
        if layer_idx in lexmix_set:
            gd = min(int(c.get("ve_gate_dim", 32)), D)
            self.w_ve = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(KV, 1, gd))
            self.ve_gate_b = nn.Parameter(torch.full((KV,), -1.5))
        else:
            self.w_ve = None
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        if bool(c.get("use_subscale", False)):
            self.post_attn_scale = nn.Parameter(torch.full((1,), float(c.get("attn_subscale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((1,), float(c.get("mlp_subscale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if bool(c.get("use_canon_d", False)):
            self.canon_d = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("canon_d", None)
        self.pack_mlp_fwd = bool(c.get("pack_mlp_fwd", True))

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
        else:
            self.q_msg_gate = None
            self.k_msg_gate = None
            self.v_msg_gate = None
            self.mlp_msg_gate = None

    def _forward_pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0=None, ve=None, ve_gate=None):
        doc_start, doc_end, log_scale, cu_seqlens = meta
        dtype = hidden_states.dtype
        w_ve = self.w_ve.weight if self.w_ve is not None else None
        if self.is_sliding:
            if messages is None or self.q_msg_gate is None:
                q_in = k_in = v_in = _BLOCK_AR_LN(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_canon, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                doc_start,
                x0, w_ve, self.ve_gate_w, self.ve_gate_b,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.q_canon_gain,
            )
        else:
            if messages is None or self.q_msg_gate is None:
                q_in, k_in, v_in = _BLOCK_AR_LN_3WAY(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
                q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_canon, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, doc_start,
                x0, w_ve, self.ve_gate_w, self.ve_gate_b,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.q_canon_gain,
            )
        if ve is not None and ve_gate is not None:
            v = _APPLY_VE(v, v_in, ve, ve_gate)
        return q, k, v, rel_states, sinks, q_in

    def _forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, log_scale, cu_seqlens = meta
        use_fourier = (
            self.fourier_rel_near > 0
            and self.fourier_rel_near < self.rel_ext
            and self.fourier_rel_freqs > 0
        )
        if _use_triton_kernels(q):
            if use_fourier and inkling_attn_fourier is not None:
                return inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            return split_band_attn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        w_rel = (
            _projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
            if use_fourier
            else self.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, w_rel, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _forward_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
        doc_start, doc_end, log_scale, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, doc_start,
        )
        if self.post_attn_scale is not None:
            a_f32 = a_f32 * self.post_attn_scale.float()
        if self.reset_boundary and self.is_block_boundary:
            normed_br = _UNWEIGHTED_RMS_NORM(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = _UNWEIGHTED_RMS_NORM(block_residual, self.eps, dtype) if self.is_block_boundary else None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None or self.mlp_msg_gate is None:
            mlp_h = _BLOCK_AR_LN(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            m_f32 = _MLP_POST_NORMED(
                mlp_h,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.canon_d, self.post_mlp_sconv, doc_start,
                self.gate_cap, self.up_cap, self.pack_mlp_fwd, self.canon_d_gain,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.canon_d, self.post_mlp_sconv, doc_start,
                self.gate_cap, self.up_cap, self.eps, self.pack_mlp_fwd, self.canon_d_gain,
            )
        if self.post_mlp_scale is not None:
            m_f32 = m_f32 * self.post_mlp_scale.float()
        return (residual + m_f32).to(dtype), normed_br

    def forward(
        self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta,
        x0=None, ve=None, ve_gate=None,
    ):
        q, k, v, rel_states, sinks, q_in = self._forward_pre(
            hidden_states, normed_blocks, messages, meta, x0, ve, ve_gate
        )
        attn_out = self._forward_attn(q, k, v, rel_states, sinks, meta)
        return self._forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)


class Inkling2Mini(nn.Module):
    def __init__(self, c=None, init_weights: bool = False):
        super().__init__()
        self.c = dict(INKLING_CONFIG)
        if c:
            self.c.update(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = int(self.c["hidden"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        V = int(self.c["vocab"])
        n_passes = int(self.c["loop_num_passes"])
        num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", True)):
            self.smear_gate = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("smear_gate", None)
        if bool(self.c.get("use_hydra", False)):
            self.hydra = CanonicalHydraNGram(
                V, D,
                head_dim=int(self.c.get("hydra_dim", 64)),
                drop=float(self.c.get("hydra_drop", 0.10)),
                eps=float(self.c["eps"]),
            )
        else:
            self.hydra = None
        if bool(self.c.get("use_hydra_source", False)):
            self.hydra_source = HydraMSConvSource(D, eps=float(self.c["eps"]))
        else:
            self.hydra_source = None
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(int(self.c["layers"]))])
        if n_passes > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.neftune_noise = float(self.c.get("neftune_noise", 0.0))
        self.use_asym23 = bool(self.c.get("use_asym23", True))
        if "readout_mode" in self.c and self.c["readout_mode"] is not None:
            self.readout_mode = str(self.c["readout_mode"])
        else:
            self.readout_mode = "asym23" if self.use_asym23 else "linear"
        self.indep_head = bool(self.c.get("indep_head", True))

        # Persistent readout parameters/buffers (`tanh30_pre/tanh30/asym23/linear_mb + marginal_bias + logit_scale`)
        self.learn_marginal_bias = bool(self.c.get("learn_marginal_bias", False)) and (
            self.readout_mode in ("tanh30_pre", "linear_mb")
        )
        if self.learn_marginal_bias:
            self.marginal_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        else:
            self.register_buffer("marginal_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        self.register_buffer("logit_scale", torch.ones(1, dtype=torch.float32), persistent=True)

        # Compile-away 4-channel subword DualSurface buffers (identical interface to `MHGAU`)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)

        # Optional legacy untied Value Embeddings (kept empty by default when `BoundaryLexMixV` is active)
        raw_ve = self.c.get("ve_layers", ())
        self.ve_layers = tuple(int(x) for x in raw_ve) if raw_ve else ()
        gd = min(int(self.c.get("ve_gate_dim", 32)), D)
        self.ve_gate_dim = gd
        if self.ve_layers:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in self.ve_layers])
            self.ve_gates = nn.ParameterList([nn.Parameter(torch.zeros(KV, gd)) for _ in self.ve_layers])
        else:
            self.ve_embeds = nn.ModuleList()
            self.ve_gates = nn.ParameterList()
        self._ve_slot_by_layer = {l_idx: slot for slot, l_idx in enumerate(self.ve_layers)}

        if init_weights:
            self.init_weights(int(self.c.get("init_seed", 42)))

    @property
    def emb_drop(self) -> float:
        return self.emb_drop_p

    @emb_drop.setter
    def emb_drop(self, val: float):
        self.emb_drop_p = max(0.0, float(val))

    def set_dropout(self, emb_p: float = 0.0, resid_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def mark_weights_dirty(self):
        pass

    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(seed)

        def tn(shape, gen=g):
            t = torch.empty(shape, device=dev)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        a_sub_init = float(self.c.get("attn_subscale_init", 2.0))
        m_sub_init = float(self.c.get("mlp_subscale_init", 0.5))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if not self.indep_head:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.smear_gate is not None:
            self.smear_gate.zero_()
        if self.hydra is not None:
            self.hydra.table.weight.copy_(tn(self.hydra.table.weight.shape) * 0.02)
            self.hydra.proj.weight.copy_(
                tn(self.hydra.proj.weight.shape) / math.sqrt(self.hydra.proj.weight.shape[1])
            )
            self.hydra.gate.zero_()
        if self.hydra_source is not None:
            hs_std = float(self.c.get("hydra_source_init_std", 0.02))
            self.hydra_source.taps24.copy_(tn(self.hydra_source.taps24.shape) * hs_std)
            self.hydra_source.proj.weight.copy_(
                tn(self.hydra_source.proj.weight.shape) / math.sqrt(self.hydra_source.proj.weight.shape[1])
            )
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        self.marginal_bias.zero_()
        self.logit_scale.fill_(1.0)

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
                blk.ve_gate_b.fill_(-1.5)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(a_sub_init)
                blk.post_mlp_scale.fill_(m_sub_init)
            if blk.q_canon is not None:
                blk.q_canon.zero_()
            if blk.canon_d is not None:
                blk.canon_d.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

        if self.indep_head:
            g_head = torch.Generator(device=dev).manual_seed(int(seed) + 10007)
            self.lm_head.weight.copy_(tn(self.lm_head.weight.shape, gen=g_head) / math.sqrt(D))

        ve_std = float(self.c.get("ve_init_std", 0.01))
        for emb in self.ve_embeds:
            emb.weight.copy_(tn(emb.weight.shape) * ve_std)
        for gate in self.ve_gates:
            gate.zero_()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        ve = sum(e.weight.numel() for e in self.ve_embeds)
        hydra_p = (
            (sum(p.numel() for p in self.hydra.parameters()) if self.hydra is not None else 0)
            + (sum(p.numel() for p in self.hydra_source.parameters()) if self.hydra_source is not None else 0)
        )
        non_emb = total - emb - head - ve
        loop_s, loop_e, n_passes = int(self.c["loop_start"]), int(self.c["loop_end"]), int(self.c["loop_num_passes"])
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            if g is not None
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
            ve_params=ve,
            hydra_params=hydra_p,
            embed_plus_head_params=emb + head + ve,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (f32 on CPU)."""
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        n_toks = ids.numel()
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        if n_toks == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=act_dt, device=ids.device)
        doc_start, doc_end, log_scale = build_doc_meta(
            cu_seqlens, n_toks, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        meta = (doc_start, doc_end, log_scale, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        if self.training and self.neftune_noise > 0.0:
            rms_x = x_emb.detach().float().square().mean().sqrt().clamp(min=1e-8)
            x_emb = x_emb + torch.empty_like(x_emb).uniform_(-1.0, 1.0) * (
                (float(self.neftune_noise) * math.sqrt(3.0)) * rms_x
            ).to(x_emb.dtype)
        x0 = inkling_rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        h_init = x0.float()
        if self.smear_gate is not None and n_toks > 1:
            idx_pos = torch.arange(n_toks, device=ids.device, dtype=torch.int32)
            same_prev = (idx_pos > doc_start).to(torch.float32).unsqueeze(-1)
            prev_x0 = F.pad(x0[:-1].float(), (0, 0, 1, 0))
            h_init = h_init + self.smear_gate.float() * prev_x0 * same_prev
        if self.hydra is not None and n_toks > 1:
            h_init = h_init + self.hydra(ids, doc_start, act_dt)
        hidden_states = h_init.to(act_dt)
        normed_blocks: list = (
            [self.hydra_source(x0, doc_start, act_dt)] if self.hydra_source is not None else []
        )

        KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
        ve_cache = {}
        for slot, l_idx in enumerate(self.ve_layers):
            ve_cache[l_idx] = (
                self.ve_embeds[slot](ids).to(act_dt).view(n_toks, KV, hd),
                self.ve_gates[slot],
            )

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
        ckpt_layers = int(self.c.get("checkpoint_layers", -1))
        grad_on = torch.is_grad_enabled()
        use_ckpt_loop = grad_on and bool(self.c.get("checkpoint_loop", False))

        for blk in self.layers[:loop_start]:
            ve_pair = ve_cache.get(blk.layer_idx)
            ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
            if grad_on and ckpt_layers >= 0 and blk.layer_idx < ckpt_layers:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t, use_reentrant=False
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            ve_pair = ve_cache.get(blk.layer_idx)
            ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
            do_ck = (grad_on and blk.layer_idx < ckpt_layers) if ckpt_layers >= 0 else use_ckpt_loop
            if do_ck:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t, use_reentrant=False
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t)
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
                ve_pair = ve_cache.get(blk.layer_idx)
                ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                do_ck = (grad_on and blk.layer_idx < ckpt_layers) if ckpt_layers >= 0 else use_ckpt_loop
                if do_ck:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, x0, ve_t, veg_t, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0, ve_t, veg_t)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            ve_pair = ve_cache.get(blk.layer_idx)
            ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
            if grad_on and ckpt_layers >= 0 and blk.layer_idx < ckpt_layers:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t, use_reentrant=False
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0, ve_t, veg_t)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        return _BLOCK_AR_LN(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, act_dt)


def inkling_softcap_mode(model: nn.Module) -> int:
    """Returns compile-time `SOFTCAP_MODE` for `FusedDenseBF16CE`: 0=linear, 1=asym23, 2=tanh30, 3=linear_mb, 4=tanh30_pre."""
    rm = str(getattr(model, "readout_mode", "asym23" if getattr(model, "use_asym23", False) else "linear"))
    if rm == "asym23":
        return 1
    if rm == "tanh30":
        return 2
    if rm == "linear_mb":
        return 3
    if rm == "tanh30_pre":
        return 4
    return 0


def apply_inkling_readout(model: nn.Module, raw_logits_f32: torch.Tensor) -> torch.Tensor:
    """Applies readout (`tanh30_pre`/`tanh30`/`asym23`/`linear_mb` + `marginal_bias` + `logit_scale`) for both `Inkling2Mini` and `MHGAU`."""
    rm = str(getattr(model, "readout_mode", "asym23" if getattr(model, "use_asym23", False) else "linear"))
    if rm == "linear":
        return raw_logits_f32
    if rm == "tanh30_pre":
        z = 30.0 * torch.tanh((raw_logits_f32 + model.marginal_bias) * (1.0 / 30.0))
    elif rm == "tanh30":
        z = 30.0 * torch.tanh(raw_logits_f32 * (1.0 / 30.0)) + model.marginal_bias
    elif rm == "asym23":
        z = 23.0 * torch.sigmoid((raw_logits_f32 + 5.0) * (1.0 / 7.5)) + model.marginal_bias
    elif rm == "linear_mb":
        z = raw_logits_f32 + model.marginal_bias
    else:
        return raw_logits_f32
    ls = float(model.logit_scale.item())
    if abs(ls - 1.0) > 1e-6:
        z = z * ls
    return z


class _InklingModProxy:
    def __getattr__(self, name: str):
        return globals()[name]

    def __setattr__(self, name: str, value):
        globals()[name] = value


_inkling_ckpt.patch(_InklingModProxy())


class _M:
    """Stateless pure-static causal scorer wrapper supporting both `MHGAU` and `Inkling2Mini`."""

    def __init__(self, model: nn.Module, tok, device, context: int, num_passes=None):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._is_inkling = isinstance(model, Inkling2Mini)
        if self._is_inkling:
            self._rope = None
            self.eot_id = -1
        else:
            r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
            self._rope = rope_tables(self.context, r_dim, model.c["rope_theta"], self.device)
            cfg_eot = int(model.c.get("eot_id", -1))
            if cfg_eot >= 0:
                self.eot_id = cfg_eot
            elif hasattr(tok, "token_to_id"):
                tid = tok.token_to_id("<|eot_id|>")
                self.eot_id = -1 if tid is None else int(tid)
            else:
                self.eot_id = -1
        self._w_t_cache = None
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        if self.model.head_surface_rows is not None and self.model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, self.model.head_surface_rows)
            return W.to(dtype).t().contiguous()
        if self._w_t_cache is None or self._w_t_cache.dtype != dtype or self._w_t_cache.device != W.device:
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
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
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def hidden_for_ids(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if self._is_inkling:
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            return self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        ids_flat = ids.reshape(-1)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
        return self.model.hidden(
            ids_flat, cos, sin, doc_keep, cu, max(1, T),
            log_pos=log_pos, sink_local=sink_local,
        )

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        h = self.hidden_for_ids(ids)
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
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if getattr(self.model, "readout_mode", "linear") != "linear":
                out[i:j] = apply_inkling_readout(self.model, out[i:j])
        return out.view(B, T, -1)


class _EnsembleM:
    """Stateless pure-static K-member hybrid linear/log-linear mixture over cross-family (`MHGAU` + `Inkling2Mini`) trunks."""

    def __init__(
        self,
        members: list,
        weights: list,
        tok,
        device,
        context: int,
        tau_ens: float = 1.0,
        inv_temps=None,
        beta_geo: float = 0.0,
    ):
        assert len(members) >= 1 and len(members) == len(weights)
        w_sum = sum(max(0.0, float(w)) for w in weights)
        self.weights = [max(0.0, float(w)) / w_sum for w in weights] if w_sum > 0 else [1.0 / len(members)] * len(members)
        if inv_temps is None:
            inv_t_list = [1.0] * len(members)
        else:
            assert len(inv_temps) == len(members)
            inv_t_list = [float(x) if float(x) > 0.0 else 1.0 for x in inv_temps]
        self.inv_temps = inv_t_list
        self.beta_geo = float(min(1.0, max(0.0, beta_geo)))
        self.active = [
            (m, w, math.log(w), it)
            for m, w, it in zip(members, self.weights, self.inv_temps)
            if w > 1e-6
        ]
        if not self.active:
            self.active = [(members[0], 1.0, 0.0, self.inv_temps[0])]
        else:
            aw_sum = sum(x[1] for x in self.active)
            self.active = [(m, w / aw_sum, math.log(w / aw_sum), it) for m, w, _, it in self.active]
        self.members = members
        self.tok = tok
        self.device = torch.device(device)
        self.context = int(context)
        self.bos_id = None
        self.eos_id = members[0].eos_id
        self._is_custom = isinstance(tok, CopyTikTok)
        self.tau_ens = float(tau_ens) if float(tau_ens) > 0 else 1.0
        self._mm_fp32_out = None

    @property
    def vocab_size(self) -> int:
        return int(self.members[0].model.c["vocab"])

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
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        if len(self.active) == 1 and abs(self.tau_ens - 1.0) < 1e-6 and abs(self.active[0][3] - 1.0) < 1e-6:
            return self.active[0][0].logits(ids)
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        V = int(self.active[0][0].model.c["vocab"])
        N = B * T
        if N == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        inv_tau = 1.0 / self.tau_ens
        chunk = 4096
        lg_buf = torch.empty((min(N, chunk), V), dtype=torch.float32, device=self.device)

        if self.beta_geo <= 0.0:
            for k, (m, _wk, lw, it_k) in enumerate(self.active):
                h_k = m.hidden_for_ids(ids)
                wt_k = m._get_head_t(h_k.dtype)
                if self._mm_fp32_out is None:
                    if h_k.is_cuda and h_k.dtype == torch.bfloat16:
                        try:
                            torch.mm(h_k[:1], wt_k, out=lg_buf[:1], out_dtype=torch.float32)
                            self._mm_fp32_out = True
                        except Exception:
                            self._mm_fp32_out = False
                    else:
                        self._mm_fp32_out = False
                use_mm = bool(self._mm_fp32_out and h_k.is_cuda and h_k.dtype == torch.bfloat16)
                for i in range(0, N, chunk):
                    j = min(N, i + chunk)
                    lg = lg_buf[: j - i]
                    if use_mm:
                        torch.mm(h_k[i:j], wt_k, out=lg, out_dtype=torch.float32)
                    else:
                        lg.copy_((h_k[i:j] @ wt_k).float())
                    lg = apply_inkling_readout(m.model, lg)
                    if abs(it_k - 1.0) > 1e-6:
                        lg = lg * it_k
                    lp = F.log_softmax(lg, dim=-1)
                    lp.add_(lw)
                    if k == 0:
                        out[i:j].copy_(lp)
                    else:
                        torch.logaddexp(out[i:j], lp, out=out[i:j])
                del h_k
            if abs(inv_tau - 1.0) > 1e-6:
                out.mul_(inv_tau)
            return out.view(B, T, V)

        # Hybrid linear + log-linear (geometric) mixture:
        # P_hyb = (1 - beta_geo) * sum_k w_k P_k + beta_geo * softmax(sum_k w_k log P_k)
        h_list = []
        wt_list = []
        for m, _wk, _lw, _it in self.active:
            h_k = m.hidden_for_ids(ids)
            wt_k = m._get_head_t(h_k.dtype)
            if self._mm_fp32_out is None:
                if h_k.is_cuda and h_k.dtype == torch.bfloat16:
                    try:
                        torch.mm(h_k[:1], wt_k, out=lg_buf[:1], out_dtype=torch.float32)
                        self._mm_fp32_out = True
                    except Exception:
                        self._mm_fp32_out = False
                else:
                    self._mm_fp32_out = False
            h_list.append(h_k)
            wt_list.append(wt_k)

        use_lin = self.beta_geo < 1.0
        lin_buf = torch.empty((min(N, chunk), V), dtype=torch.float32, device=self.device) if use_lin else None
        geo_buf = torch.empty((min(N, chunk), V), dtype=torch.float32, device=self.device)
        log_b_lin = math.log(max(1e-12, 1.0 - self.beta_geo)) if use_lin else 0.0
        log_b_geo = math.log(max(1e-12, self.beta_geo))

        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            rows = j - i
            b_view = lg_buf[:rows]
            g_view = geo_buf[:rows]
            l_view = lin_buf[:rows] if use_lin else None
            for k, ((m, wk, lw, it_k), h_k, wt_k) in enumerate(zip(self.active, h_list, wt_list)):
                if self._mm_fp32_out and h_k.is_cuda and h_k.dtype == torch.bfloat16:
                    torch.mm(h_k[i:j], wt_k, out=b_view, out_dtype=torch.float32)
                else:
                    b_view.copy_((h_k[i:j] @ wt_k).float())
                lg = apply_inkling_readout(m.model, b_view)
                if abs(it_k - 1.0) > 1e-6:
                    lg = lg * it_k
                lp = F.log_softmax(lg, dim=-1)
                if k == 0:
                    g_view.copy_(lp).mul_(wk)
                    if use_lin:
                        l_view.copy_(lp).add_(lw)
                else:
                    g_view.add_(lp, alpha=wk)
                    if use_lin:
                        torch.logaddexp(l_view, lp + lw, out=l_view)
            geo_lp = F.log_softmax(g_view, dim=-1)
            if not use_lin:
                out[i:j].copy_(geo_lp)
            else:
                torch.logaddexp(l_view + log_b_lin, geo_lp + log_b_geo, out=out[i:j])
        if abs(inv_tau - 1.0) > 1e-6:
            out.mul_(inv_tau)
        return out.view(B, T, V)


def _load_tok(out_dir: str, cfg: dict):
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        return CopyTikTok.load(custom_path)
    from tokenizers import Tokenizer
    tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
    return Tokenizer.from_file(tok_path)


_INKLING_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    ".w_ve.weight",
    "hydra_source.proj.weight",
)


def _load_meta_model(cfg_model: dict, pt_path: str, dev: torch.device) -> nn.Module:
    arch = str(cfg_model.get("arch", "mhgau")).lower()
    is_inkling = arch in ("inkling2", "inkling_2_mini", "inkling2mini")
    precast_bf16 = is_inkling and (dev.type == "cuda")
    with torch.device("meta"):
        mdl = Inkling2Mini(cfg_model, init_weights=False) if is_inkling else MHGAU(cfg_model, init_weights=False)
    sd = torch.load(pt_path, map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                tgt_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_INKLING_BF16_PRECAST_SUFFIXES)) else torch.float32
                if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
            else:
                if v.device != dev or not v.is_contiguous():
                    sd[k] = v.to(device=dev).contiguous()
    mdl.load_state_dict(sd, strict=True, assign=True)
    if is_inkling:
        if getattr(mdl, "hydra", None) is not None:
            mdl.hydra._init_hash_buffers(dev)
    else:
        mdl._const_one = torch.ones(1, dtype=torch.float32, device=dev)
        mdl._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
    mdl.eval()
    return mdl


def load(out_dir, device):
    dev = torch.device(device)
    ens_path = os.path.join(out_dir, "ensemble.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            ecfg = json.load(f)
        tok = _load_tok(out_dir, ecfg)
        members = []
        weights = []
        inv_temps = []
        for entry in ecfg["members"]:
            sub_dir = os.path.join(out_dir, entry["dir"])
            with open(os.path.join(sub_dir, "config.json"), "r", encoding="utf-8") as f:
                mcfg_full = json.load(f)
            mdl = _load_meta_model(mcfg_full["model"], os.path.join(sub_dir, "model.pt"), dev)
            members.append(_M(mdl, tok, dev, int(mcfg_full["model"]["seq_len"])))
            weights.append(float(entry.get("weight", 1.0)))
            inv_temps.append(float(entry.get("inv_temp", 1.0)))
        ctx = min(m.context for m in members)
        return _EnsembleM(
            members,
            weights,
            tok,
            dev,
            ctx,
            tau_ens=float(ecfg.get("tau_ens", 1.0)),
            inv_temps=inv_temps,
            beta_geo=float(ecfg.get("beta_geo", 0.0)),
        )

    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = _load_meta_model(cfg["model"], os.path.join(out_dir, "model.pt"), dev)
    tok = _load_tok(out_dir, cfg)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]))
