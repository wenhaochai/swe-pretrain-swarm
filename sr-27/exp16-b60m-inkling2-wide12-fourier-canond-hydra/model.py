"""Pure-Static Hopper SM90 Scaled Unlooped `Inkling2Mini` (`Wide-12L x 1280D x 3840I, block=6, 1-pass`) & `MHGAU`
+ `IsoHomoCopyTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Compile-Away `DualSurface` (`0.0` Scoring Overhead) + `ArgsOnly-LSE0` Marginal `head_bias`
+ Fused `DCT-FA3` + `SWA-512` + Fused `Canon-D` SwiGLU + `_ar2` BlockAttnRes + `HydraMem(src0)`.

Group B (Data Efficiency, `sr-27/exp16`):
  - 100% pure-static causal scoring (`test_time_adaptation = false`, zero TTA or external cache runtime state).
  - Supports both `Inkling2Mini` (`arch = "inkling2"`) and `MHGAU` (`arch = "gau"`).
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
if not torch.cuda.is_available():
    torch.set_flush_denormal(True)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import inkling_canond_swiglu as _canond_swiglu
import inkling_sconv as _inkling_sconv
import inkling_static_sconv as _inkling_static_sconv
import inkling_ckpt as _inkling_ckpt
import inkling_msar12 as _inkling_msar12
import lexical as LEX
import triton_kernels as TK

try:
    import inkling_attn_fourier as _inkling_fourier
    from inkling_attn_fourier import inkling_attn_fourier, projected_rel_proj
except ImportError:
    _inkling_fourier = None
    inkling_attn_fourier = None
    projected_rel_proj = None

try:
    import inkling_attnres_v2 as _ar2
except ImportError:
    _ar2 = None

try:
    import triton  # noqa: F401
    from inkling_attn_fused import inkling_attn_fused, precompute_attn_bounds
    from inkling_attnres import block_attn_res as _fused_block_attn_res
    _HAS_INKLING_TRITON = True
except ImportError:
    inkling_attn_fused = None
    precompute_attn_bounds = None
    _fused_block_attn_res = None
    _HAS_INKLING_TRITON = False


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_INKLING_TRITON and t.is_cuda


def _use_ar2_kernels(t: torch.Tensor, enabled: bool = True) -> bool:
    return bool(
        enabled
        and _ar2 is not None
        and _ar2._AR2_CUDA_OK
        and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
    )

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
    "/task/tokenizer/tokenizer.json",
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
    use_ptr_sink=False,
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
            pb[int(idx)] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_dec = b.decode("utf-8")
                char_len[idx] = len(s_dec)
                ps[idx] = s_dec
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = tuple(ps)

    def _split_system(self, text: str):
        if not self.system_bodies:
            return (), text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [int(idx)]
                    return prefix, text[end:]
        return (), text

    def encode(self, text: str) -> list:
        if self.system_bodies:
            prefix, rest = self._split_system(text)
            if prefix:
                return list(prefix) + self._enc.encode(rest, allowed_special="all")
        return self._enc.encode(text, allowed_special="all")

    def encode_native(self, text: str):
        """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy (Group D: sr-54/sr-56, macro-safe: sr-53)."""
        prefix = ()
        rest = text
        if self.system_bodies:
            prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        tail = None
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special="all")
            except UnicodeEncodeError:
                tail = None
        if tail is None:
            tail = self._enc.encode(rest, allowed_special="all")
        if prefix:
            out = np.empty(len(prefix) + len(tail), dtype=np.uint32)
            out[:len(prefix)] = prefix
            if len(tail):
                out[len(prefix):] = tail
            return out
        return tail

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if self.system_bodies:
            pref, rest = zip(*(self._split_system(t) for t in texts))
            tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
            return [list(p) + t if p else t for p, t in zip(pref, tails)]
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        if n == 1:
            i0 = int(ids[0])
            s = self.ps[i0]
            return s if s is not None else self.pb[i0].decode("utf-8", errors="replace")
        if n == 2:
            i0, i1 = int(ids[0]), int(ids[1])
            s0, s1 = self.ps[i0], self.ps[i1]
            if s0 is not None and s1 is not None:
                return s0 + s1
            return (self.pb[i0] + self.pb[i1]).decode("utf-8", errors="replace")
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if self.system_bodies and s in self.system_bodies:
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
            "system_bodies": {k: int(v) for k, v in self.system_bodies.items()},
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
        sys_b = {k: int(v) for k, v in (d.get("system_bodies") or {}).items()}
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies=sys_b,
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

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values())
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


def compile_blocks(**kw):
    """No-op when custom Triton SM90 kernels are active (`0.0s` trunk Inductor compilation overhead)."""
    global _PRE, _POST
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
        self.use_ptr_sink = bool(c.get("use_ptr_sink", False))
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
        if self.use_ptr_sink:
            self.k_sink = nn.Parameter(torch.zeros(EKV))
        else:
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
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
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
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        if bool(c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.surface_rows = None
        self.head_surface_rows = None
        if init_weights:
            self.reset_parameters()

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        from lexical import embed as lexical_embed
        return lexical_embed(ids, self.embed.weight, rows)

    def effective_lm_head_weight(self) -> torch.Tensor:
        h_rows = getattr(self, "head_surface_rows", None)
        if h_rows is None:
            return self.lm_head.weight
        from lexical import compose_vocab
        return compose_vocab(self.lm_head.weight, h_rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        from lexical import fold_surface_rows_
        if getattr(self, "surface_rows", None) is not None:
            fold_surface_rows_(self.embed.weight, self.surface_rows)
            self.surface_rows = None
            self._ws_dirty = True
        if getattr(self, "head_surface_rows", None) is not None:
            fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None
            self._ws_dirty = True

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
            blk.input_layernorm.fill_(1.0)
            post_ln_init = float(self.c.get("post_ln_init", 1.0))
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
        var_drop_p: float = 0.0,
        var_drop_seq_len: int = 0,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        if self.training and var_drop_p > 0.0 and raw.numel() > 0:
            T_vd = int(var_drop_seq_len) if int(var_drop_seq_len) > 0 else raw.shape[0]
            if T_vd > 0 and raw.shape[0] % T_vd == 0:
                b_vd = raw.shape[0] // T_vd
                keep_p = 1.0 - float(var_drop_p)
                vd_mask = (
                    torch.rand((b_vd, 1, raw.shape[-1]), dtype=torch.float32, device=raw.device) < keep_p
                ).to(dt) * (1.0 / keep_p)
                raw = (raw.view(b_vd, T_vd, raw.shape[-1]) * vd_mask).view_as(raw)
            else:
                raw = F.dropout(raw, p=float(var_drop_p), training=True)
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
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)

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
# Scaled Unlooped Inkling 2 Mini (`24L x 1024D x 2048I, block=6, 1-pass`)
# + Group D SM90 Kernels (`inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`,
# `inkling_static_sconv`, `inkling_ckpt`) + `sr-53` `_LinearEdge` GEMM Packing
# + `DualSurface` + `ArgsOnly-LSE0` `head_bias`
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
    sliding_window_size=512,
    full_attn_every=6,
    d_rel=16,
    rel_extent=512,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=6,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    ckpt_mode="none",
    pack_gemm=False,
    use_attnres_v2=True,
    indep_head=True,
    emb_drop=0.0,
    neftune_noise=0.0,
    use_smear=True,
    use_blex_v=True,
    blex_v_every=3,
    use_dense_ve=False,
    sublayer_scale_attn=2.0,
    sublayer_scale_mlp=0.5,
    use_head_bias=True,
    ve_layers=[],
    ve_gate_dim=32,
    ve_init_std=0.01,
    fourier_rel_near=64,
    fourier_rel_freqs=16,
    full_attn_offset=0,
    full_attn_layers=[],
    use_boundary_msar=False,
    msar_layer0=True,
    use_hydra_lex=True,
    hydra_buckets=65536,
    hydra_dim=64,
    hydra_scales=[2, 12, 3, 13],
    hydra_mode="source0",
    use_canon_d=True,
    embed_sqrt_scale=True,
    use_mlp_x0_anchor=True,
    mlp_x0_init=0.08,
    mlp_x0_mode="post_ln",
    mlp_x0_scalar=True,
    ar_reset_boundary=True,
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
    """Zero-sync linear `repeat_interleave` document metadata (`sr-54/inkling-docmeta`)."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    start, end = (v.contiguous() for v in bounds.unbind(1))
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same = [(pos[k:] >= k).float().unsqueeze(-1) for k in (1, 2, 3)]
    return start, end, scale, *same


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def unit_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Zero-init identity 4-tap causal depthwise conv `x + conv(x)` (`Canon-D`), isolated at document boundaries."""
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
    if q.is_cuda and N > 4096 and os.environ.get("NANOTB_ALLOW_CUDA_ATTN_REF") != "1":
        raise RuntimeError(
            f"Refusing dense O(N^2) inkling_attn_ref on CUDA for N={N} (>4096); enable Triton/FA3 attention."
        )
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    rl = rel_logits_all.permute(1, 0, 2)
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    if (not q.is_cuda) and cu_seqlens.numel() > 2:
        cu_list = cu_seqlens.tolist()
        outs = []
        dist_cache = {}
        for d_i in range(len(cu_list) - 1):
            s_i = int(cu_list[d_i])
            e_i = int(cu_list[d_i + 1])
            L_i = e_i - s_i
            if L_i <= 0:
                continue
            cached = dist_cache.get(L_i)
            if cached is None:
                idx_i = torch.arange(L_i, device=q.device, dtype=torch.int64)
                dist_i = idx_i[:, None] - idx_i[None, :]
                g_i = dist_i.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, L_i, L_i)
                z_mask = (dist_i < 0) | (dist_i >= rel_ext)
                inv_i = (dist_i < 0) | (dist_i >= window) if is_sliding else (dist_i < 0)
                cached = (g_i, z_mask, inv_i.unsqueeze(0))
                dist_cache[L_i] = cached
            g_i, z_mask, inv_i = cached
            sc_i = torch.einsum("qhd,khd->hqk", qs[s_i:e_i], ks[s_i:e_i]) * scale
            pb_i = rl[:, s_i:e_i, :].gather(-1, g_i).masked_fill(z_mask, 0.0)
            sc_i = (sc_i + pb_i).masked_fill(inv_i, float("-inf"))
            pr_i = F.softmax(torch.cat([sc_i, s_col[:, s_i:e_i, :]], dim=-1), dim=-1)[..., :-1]
            outs.append(torch.einsum("hqk,khd->qhd", pr_i, vs[s_i:e_i]))
        return torch.cat(outs, dim=0).to(q.dtype) if outs else q.new_empty((0, H, hd))
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


class HydraLexicalMemory(nn.Module):
    """Strictly `<eos>`-isolated canonical-surface multi-scale n-gram hash memory (`scales=(2, 12, 3, 13, 20, 4)`)."""

    def __init__(self, buckets: int, hash_dim: int, hidden: int, scales=(2, 12, 3, 13, 20, 4), eps: float = 1e-6):
        super().__init__()
        b = max(64, int(buckets))
        self.buckets = 1 << (b - 1).bit_length()
        self.mask = self.buckets - 1
        self.hash_dim = int(hash_dim)
        self.scales = tuple(int(s) for s in scales)
        self.eps = float(eps)
        tot_dim = len(self.scales) * self.hash_dim
        self.tables = nn.ModuleList([nn.Embedding(self.buckets, self.hash_dim) for _ in self.scales])
        self.norm = nn.Parameter(torch.ones(tot_dim))
        self.proj = nn.Linear(tot_dim, int(hidden), bias=False)
        self.register_buffer("canon_lut", None, persistent=False)

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        run_dt: torch.dtype,
    ) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return torch.empty((0, self.proj.out_features), dtype=run_dt, device=ids.device)
        if self.canon_lut is not None and self.canon_lut.numel() > 0:
            u0 = self.canon_lut[ids.clamp(0, self.canon_lut.shape[0] - 1)].to(torch.int64)
        else:
            u0 = ids.to(torch.int64)
        s1_pad = torch.full((1,), 131073, dtype=torch.int64, device=ids.device)
        s2_pad = torch.full((min(2, N),), 131074, dtype=torch.int64, device=ids.device)
        s3_pad = torch.full((min(3, N),), 131075, dtype=torch.int64, device=ids.device)
        u1 = torch.cat([s1_pad, torch.where(same1.squeeze(-1) > 0.5, u0[:-1], 131073)], dim=0) if N > 1 else s1_pad[:N]
        u2 = torch.cat([s2_pad, torch.where(same2.squeeze(-1) > 0.5, u0[:-2], 131074)], dim=0) if N > 2 else s2_pad[:N]
        u3 = torch.cat([s3_pad, torch.where(same3.squeeze(-1) > 0.5, u0[:-3], 131075)], dim=0) if N > 3 else s3_pad[:N]

        raw2a = u0 * 2654435761 + u1 * 2246822519
        raw2b = u0 * 1000037 + u1 * 1000039
        raw3a = raw2a + u2 * 3266489917
        raw3b = u0 * 1000121 + u1 * 1000133 + u2 * 1000151
        raw_skip2 = u0 * 1000159 + u2 * 1000171
        raw4 = raw3a + u3 * 668265263
        raw_by_s = {
            1: u0 * 2654435761,
            2: raw2a,
            12: raw2b,
            3: raw3a,
            13: raw3b,
            20: raw_skip2,
            4: raw4,
        }

        parts = []
        for tbl, sc in zip(self.tables, self.scales):
            rw = raw_by_s.get(sc, raw4)
            h_idx = (rw ^ (rw >> 15)) & self.mask
            parts.append(tbl(h_idx))
        cat = torch.cat(parts, dim=-1)
        cat_n = inkling_rms_norm(cat, self.norm, self.eps).to(run_dt)
        return F.linear(cat_n, self.proj.weight.to(run_dt))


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
    dt = h.dtype
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _fused_block_attn_res if _HAS_INKLING_TRITON else _block_attn_res_impl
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


class _LinearEdge(torch.autograd.Function):
    """Forward-only GEMM packing edge (`sr-53/inkling_pack_control.py`, `0.0` BF16 diff)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor):
        ctx.save_for_backward(x, w)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w = ctx.saved_tensors
        return dy @ w, dy.T @ x, None


_PACK_GEMM_ENABLED = True


def _packed_linear(x: torch.Tensor, *ws: torch.Tensor):
    dt = x.dtype
    ws_c = [w.to(dt) for w in ws]
    sizes = [w.shape[0] for w in ws_c]
    if not torch.is_grad_enabled():
        return F.linear(x, torch.cat(ws_c, dim=0)).split(sizes, dim=-1)
    with torch.no_grad():
        p = F.linear(x, torch.cat(ws_c, dim=0))
    return tuple(_LinearEdge.apply(x, w, y) for w, y in zip(ws_c, p.split(sizes, dim=-1)))


def _blend_blex_v(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wb_v: torch.Tensor,
    bg_v: torch.Tensor,
    bb_v: torch.Tensor,
    KV: int,
    hd: int,
) -> torch.Tensor:
    N = v_in.shape[0]
    ve_lex = F.linear(x0.to(v_in.dtype), wb_v.to(v_in.dtype))
    sig = torch.sigmoid(
        F.linear(v_in[:, :32].float(), bg_v.view(KV, 32).float()) + bb_v.float()
    ).unsqueeze(-1)
    blended = 2.0 * ((1.0 - sig) * v_raw.view(N, KV, hd).float() + sig * ve_lex.view(N, KV, hd).float())
    return blended.reshape(N, KV * hd).to(v_in.dtype)


def _slide_post_ops(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    sinks_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    v_in: torch.Tensor,
    q_scale: torch.Tensor,
    k_sconv_w: torch.Tensor,
    v_sconv_w: torch.Tensor,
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
    x0=None,
    wb_v=None,
    bg_v=None,
    bb_v=None,
):
    N = v_in.shape[0]
    q = scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip)
    k_conv = static_sconv(k_raw.contiguous(), k_sconv_w, same1, same2, same3).reshape(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)
    vr = v_raw.contiguous()
    if x0 is not None and wb_v is not None:
        vr = _blend_blex_v(vr, v_in, x0, wb_v, bg_v, bb_v, KV, hd)
    v_conv = static_sconv(vr, v_sconv_w, same1, same2, same3).reshape(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(v_in.dtype)
    sinks = sinks_raw.float().contiguous()
    rel_states = scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


_SLIDE_POST_OPS = _slide_post_ops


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
    x0=None,
    wb_v=None,
    bg_v=None,
    bb_v=None,
):
    dt = q_in.dtype
    if _PACK_GEMM_ENABLED and (q_in is k_in) and (q_in is v_in):
        q_raw, k_raw, v_raw, sinks_raw, rel_raw = _packed_linear(q_in, wq, wk, wv, wsink, wrel)
    else:
        q_raw = F.linear(q_in, wq.to(dt))
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        sinks_raw = F.linear(q_in, wsink.to(dt))
        rel_raw = F.linear(q_in, wrel.to(dt))
    return _SLIDE_POST_OPS(
        q_raw, k_raw, v_raw, sinks_raw, rel_raw, v_in,
        q_scale, k_sconv_w, v_sconv_w, rel_scale,
        same1, same2, same3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
        x0, wb_v, bg_v, bb_v,
    )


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
    x0=None,
    wb_v=None,
    bg_v=None,
    bb_v=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if x0 is not None and wb_v is not None:
        v_raw = _blend_blex_v(v_raw, v_in, x0, wb_v, bg_v, bb_v, KV, hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _apply_ve_fn(v: torch.Tensor, v_in: torch.Tensor, ve: torch.Tensor, ve_gate: torch.Tensor) -> torch.Tensor:
    gd = ve_gate.shape[1]
    gain = (2.0 * torch.sigmoid(F.linear(v_in[:, :gd], ve_gate.to(v_in.dtype)).float())).to(v.dtype)
    return v + gain.unsqueeze(-1) * ve.to(v.dtype)


def _apply_dense_ve_fn(
    v: torch.Tensor,
    q_in: torch.Tensor,
    x0: torch.Tensor,
    w_ve: torch.Tensor,
    g_ve_1d: torch.Tensor,
    b_ve: torch.Tensor,
    KV: int,
    eps: float,
) -> torch.Tensor:
    dt = v.dtype
    D = q_in.shape[1]
    ve_raw = F.linear(x0.to(dt), w_ve.to(dt)).view(v.shape)
    ve_h = unweighted_rms_norm_f32(ve_raw, eps)
    g_ve = torch.tanh(F.linear(q_in.float(), g_ve_1d.view(KV, D).float(), b_ve.float())).unsqueeze(-1)
    return unweighted_rms_norm_f32(v.float() + g_ve * ve_h, eps).to(dt)


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float() * pa_scale.float()


def _mlp_norm_cast(mlp_in_f32: torch.Tensor, ln_w: torch.Tensor, eps: float, out_dt: torch.dtype) -> torch.Tensor:
    return rms_norm_f32(mlp_in_f32, ln_w, eps).to(out_dt)


def _mlp_act_down_sconv(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale: torch.Tensor,
):
    dt = gate_raw.dtype
    gate, up = gate_raw.float(), up_raw.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float() * pm_scale.float()


def _mlp_down_sconv(
    act: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pm_scale: torch.Tensor,
):
    out = F.linear(act, wd.to(act.dtype))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float() * pm_scale.float()


_MLP_NORM_CAST = _mlp_norm_cast
_MLP_ACT_DOWN = _mlp_act_down_sconv
_MLP_DOWN_ONLY = _mlp_down_sconv


def _mlp_post_normed(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gu_sconv_w: torch.Tensor | None,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale: torch.Tensor,
    x0: torch.Tensor | None = None,
    mlp_x0_gate: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    run_dt = h.dtype
    if mlp_x0_gate is not None and x0 is not None:
        h = (h.float() + mlp_x0_gate.float() * x0.float()).to(run_dt)
    if gu_sconv_w is not None and doc_start is not None:
        gu = F.linear(h, torch.cat((wg.to(run_dt), wu.to(run_dt)), dim=0))
        act = _canond_swiglu.canond_swiglu_packed(gu, gu_sconv_w, doc_start, gate_cap, up_cap)
        return _MLP_DOWN_ONLY(act, wd, pm_sconv_w, same1, same2, same3, pm_scale)
    if gu_sconv_w is not None:
        gu = F.linear(h, torch.cat((wg.to(run_dt), wu.to(run_dt)), dim=0))
        gu = unit_sconv(gu, gu_sconv_w, same1, same2, same3)
        gate_raw, up_raw = gu.chunk(2, dim=-1)
    elif _PACK_GEMM_ENABLED:
        gate_raw, up_raw = _packed_linear(h, wg, wu)
    else:
        gate_raw = F.linear(h, wg.to(run_dt))
        up_raw = F.linear(h, wu.to(run_dt))
    return _MLP_ACT_DOWN(
        gate_raw, up_raw, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
    )


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    gu_sconv_w: torch.Tensor | None,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    pm_scale: torch.Tensor,
    x0: torch.Tensor | None = None,
    mlp_x0_gate: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    run_dt = torch.bfloat16 if (
        mlp_in_f32.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
    ) else torch.float32
    h = _MLP_NORM_CAST(mlp_in_f32, ln_w, eps, run_dt)
    return _MLP_POST_NORMED(
        h, wg, wu, gu_sconv_w, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale, x0, mlp_x0_gate, doc_start
    )


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_APPLY_VE = _apply_ve_fn
_APPLY_DENSE_VE = _apply_dense_ve_fn
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_post_normed
_INKLING_COMPILED = False


def reset_inkling_compiled():
    global _SLIDE_PRE, _SLIDE_POST_OPS, _FULL_PRE, _APPLY_VE, _APPLY_DENSE_VE, _ATTN_POST
    global _MLP_POST, _MLP_POST_NORMED, _MLP_NORM_CAST, _MLP_ACT_DOWN, _MLP_DOWN_ONLY, _MSG_GATE, _INKLING_COMPILED
    _SLIDE_PRE = _sliding_attn_pre
    _SLIDE_POST_OPS = _slide_post_ops
    _FULL_PRE = _full_attn_pre
    _APPLY_VE = _apply_ve_fn
    _APPLY_DENSE_VE = _apply_dense_ve_fn
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_post_normed
    _MLP_NORM_CAST = _mlp_norm_cast
    _MLP_ACT_DOWN = _mlp_act_down_sconv
    _MLP_DOWN_ONLY = _mlp_down_sconv
    _MSG_GATE = _msg_gate_fn
    _INKLING_COMPILED = False


def compile_inkling_blocks(**kw):
    """Compile pure-tensor projection/norm/short-conv/gate stages with zero autograd.Function graph breaks."""
    global _SLIDE_POST_OPS, _FULL_PRE, _APPLY_VE, _APPLY_DENSE_VE, _ATTN_POST
    global _MLP_NORM_CAST, _MLP_ACT_DOWN, _MLP_DOWN_ONLY, _MSG_GATE, _INKLING_COMPILED
    if _INKLING_COMPILED or not torch.cuda.is_available():
        return
    _SLIDE_POST_OPS = torch.compile(_slide_post_ops, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _APPLY_VE = torch.compile(_apply_ve_fn, **kw)
    _APPLY_DENSE_VE = torch.compile(_apply_dense_ve_fn, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_NORM_CAST = torch.compile(_mlp_norm_cast, **kw)
    _MLP_ACT_DOWN = torch.compile(_mlp_act_down_sconv, **kw)
    _MLP_DOWN_ONLY = torch.compile(_mlp_down_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _INKLING_COMPILED = True


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        blk_sz = int(c["n_layers_per_attn_res_block"])
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 0))
        explicit_full = c.get("full_attn_layers") or ()
        self.layer_idx = layer_idx
        if explicit_full:
            self.is_sliding = (layer_idx not in set(int(x) for x in explicit_full))
        else:
            self.is_sliding = (((layer_idx + 1 + full_offset) % full_every) != 0)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % blk_sz == 0)
        blex_every = max(1, int(c.get("blex_v_every", 0)) or blk_sz)
        self.has_blex = bool(c.get("use_blex_v", False)) and ((layer_idx + 1) % blex_every == 0)
        self.has_msar = (
            bool(c.get("use_boundary_msar", False))
            and self.is_block_boundary
            and (layer_idx > 0 or bool(c.get("msar_layer0", True)))
        )
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.use_attnres_v2 = bool(c.get("use_attnres_v2", True))
        self.has_dense_ve = bool(c.get("use_dense_ve", False))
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
        if self.has_blex:
            self.blex_v_proj = nn.Linear(D, KV * hd, bias=False)
            self.blex_v_gate = nn.Parameter(torch.zeros(KV * 32))
            self.blex_v_bias = nn.Parameter(torch.full((KV,), -1.5))
        else:
            self.blex_v_proj = None
            self.register_parameter("blex_v_gate", None)
            self.register_parameter("blex_v_bias", None)
        if self.has_dense_ve:
            self.dense_ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.dense_ve_gate = nn.Parameter(torch.zeros(KV * D))
            self.dense_ve_bias = nn.Parameter(torch.zeros(KV))
        else:
            self.dense_ve_proj = None
            self.register_parameter("dense_ve_gate", None)
            self.register_parameter("dense_ve_bias", None)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_scale_attn", 1.0))))
        self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("sublayer_scale_mlp", 1.0))))
        if self.has_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)
        self.mlp_x0_mode = str(c.get("mlp_x0_mode", "post_ln"))
        self.mlp_x0_scalar = bool(c.get("mlp_x0_scalar", True))
        if bool(c.get("use_mlp_x0_anchor", False)):
            x0_dim = 1 if self.mlp_x0_scalar else D
            self.mlp_x0_gate = nn.Parameter(torch.full((x0_dim,), float(c.get("mlp_x0_init", 0.08))))
        else:
            self.register_parameter("mlp_x0_gate", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            self.mlp_gu_sconv = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("mlp_gu_sconv", None)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, ve=None, ve_gate=None, x0=None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        use_blex = self.has_blex and (x0 is not None)
        x0_b = x0 if use_blex else None
        wb_v = self.blex_v_proj.weight if use_blex else None
        bg_v = self.blex_v_gate if use_blex else None
        bb_v = self.blex_v_bias if use_blex else None

        use_ar2 = _use_ar2_kernels(hidden_states, self.use_attnres_v2)

        if self.is_sliding:
            if use_ar2 and messages is None:
                q_in = k_in = v_in = _ar2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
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
                x0_b, wb_v, bg_v, bb_v,
            )
        else:
            if use_ar2 and messages is None:
                q_in, k_in, v_in = _ar2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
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
                x0_b, wb_v, bg_v, bb_v,
            )

        if self.has_dense_ve and x0 is not None and self.dense_ve_proj is not None:
            v = _APPLY_DENSE_VE(
                v, q_in, x0, self.dense_ve_proj.weight, self.dense_ve_gate, self.dense_ve_bias, self.KV, self.eps
            )
        if ve is not None and ve_gate is not None:
            v = _APPLY_VE(v, v_in, ve, ve_gate)

        use_fourier = (
            self.fourier_rel_near > 0
            and inkling_attn_fourier is not None
            and (q.is_cuda or os.environ.get("NANOTB_TEST_FOURIER_CPU") == "1")
        )
        if use_fourier:
            attn_out = inkling_attn_fourier(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                near_win=self.fourier_rel_near, nfreq=self.fourier_rel_freqs,
                cu_seqlens=cu_seqlens,
            )
        elif _use_triton_kernels(q):
            step_bounds = bounds_sl if self.is_sliding else bounds_fl
            attn_out = inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                bounds=step_bounds,
            )
        else:
            w_rel = (
                projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                if (self.fourier_rel_near > 0 and projected_rel_proj is not None)
                else self.rel_proj.weight
            )
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, w_rel, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = (
                _ar2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
                if use_ar2
                else unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            )
            if self.msar_w12 is not None:
                msar_raw = _inkling_msar12.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                msar_br = (
                    _ar2.unweighted_rms_norm_bf16(msar_raw, self.eps, dtype)
                    if use_ar2
                    else unweighted_rms_norm_f32(msar_raw, self.eps).to(dtype)
                )
                mlp_blocks = [*normed_blocks, normed_br, msar_br]
            else:
                msar_br = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            msar_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        x0_post = x0 if (self.mlp_x0_gate is not None and self.mlp_x0_mode == "post_ln") else None
        g_post = self.mlp_x0_gate if x0_post is not None else None
        if use_ar2 and messages is None and (self.mlp_x0_gate is None or self.mlp_x0_mode == "post_ln"):
            h_mlp = _ar2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            m_f32 = _MLP_POST_NORMED(
                h_mlp, self.gate_proj.weight, self.up_proj.weight, self.mlp_gu_sconv, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
                x0_post, g_post, doc_start,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            if self.mlp_x0_gate is not None and self.mlp_x0_mode != "post_ln" and x0 is not None:
                m_in = (m_in.float() + self.mlp_x0_gate.float() * x0.float()).to(m_in.dtype)
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.mlp_gu_sconv, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                self.post_mlp_scale, x0_post, g_post, doc_start,
            )
        return (residual + m_f32).to(dtype), normed_br, msar_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=None, init_weights: bool = True):
        super().__init__()
        global _PACK_GEMM_ENABLED
        self.c = dict(INKLING_CONFIG)
        if c:
            self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if int(self.c["loop_num_passes"]) > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        _PACK_GEMM_ENABLED = bool(self.c.get("pack_gemm", True))
        D = int(self.c["hidden"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        V = int(self.c["vocab"])
        num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.use_hydra_lex = bool(self.c.get("use_hydra_lex", False))
        self.hydra_mode = str(self.c.get("hydra_mode", "source0"))
        self.hydra_proj_zero = bool(self.c.get("hydra_proj_zero", True))
        if self.use_hydra_lex:
            self.hydra_mem = HydraLexicalMemory(
                buckets=int(self.c.get("hydra_buckets", 32768)),
                hash_dim=int(self.c.get("hydra_dim", 64)),
                hidden=D,
                scales=self.c.get("hydra_scales", (2, 12, 3, 13, 20, 4)),
                eps=float(self.c["eps"]),
            )
        else:
            self.hydra_mem = None
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(int(self.c["layers"]))])
        if self.use_hydra_lex and self.hydra_mode == "source0" and len(self.layers) > 0:
            b0 = self.layers[0]
            if b0.is_sliding:
                b0.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                b0.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self.neftune_noise = float(self.c.get("neftune_noise", 0.0))

        self.surface_rows = None
        self.head_surface_rows = None
        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)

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

    def disable_compile(self):
        reset_inkling_compiled()

    def mark_weights_dirty(self):
        pass

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None or rows.numel() == 0:
            return self.embed(ids)
        return LEX.embed(ids, self.embed.weight, rows)

    def effective_lm_head_weight(self) -> torch.Tensor:
        h_rows = getattr(self, "head_surface_rows", None)
        if h_rows is None or h_rows.numel() == 0:
            return self.lm_head.weight
        return LEX.compose_vocab(self.lm_head.weight, h_rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if getattr(self, "surface_rows", None) is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            self.surface_rows = None
        if getattr(self, "head_surface_rows", None) is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None

    def reset_parameters(self, seed: int = 1337):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        if bool(self.c.get("indep_head", True)):
            z_head = tn(self.lm_head.weight.shape)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        pa_s_init = float(self.c.get("sublayer_scale_attn", 1.0))
        pm_s_init = float(self.c.get("sublayer_scale_mlp", 1.0))
        for blk in self.layers:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear) and name not in ("blex_v_proj", "dense_ve_proj"):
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
            blk.post_attn_scale.fill_(pa_s_init)
            blk.post_mlp_scale.fill_(pm_s_init)
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(2.0 ** (-r))
            if blk.mlp_x0_gate is not None:
                blk.mlp_x0_gate.fill_(float(self.c.get("mlp_x0_init", 0.08)))
            if blk.mlp_gu_sconv is not None:
                blk.mlp_gu_sconv.zero_()

        for blk in self.layers:
            if blk.has_blex and blk.blex_v_proj is not None:
                blk.blex_v_proj.weight.copy_(tn(blk.blex_v_proj.weight.shape) / math.sqrt(blk.blex_v_proj.weight.shape[1]))
                blk.blex_v_gate.zero_()
                blk.blex_v_bias.fill_(-1.5)
        for blk in self.layers:
            if blk.has_dense_ve and blk.dense_ve_proj is not None:
                blk.dense_ve_proj.weight.copy_(
                    tn(blk.dense_ve_proj.weight.shape) / math.sqrt(blk.dense_ve_proj.weight.shape[1])
                )
                blk.dense_ve_gate.zero_()
                blk.dense_ve_bias.zero_()
        if self.hydra_mem is not None:
            for tbl in self.hydra_mem.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) * 0.02)
            self.hydra_mem.norm.fill_(1.0)
            if self.hydra_mode == "source0" and not self.hydra_proj_zero:
                self.hydra_mem.proj.weight.copy_(
                    tn(self.hydra_mem.proj.weight.shape) / math.sqrt(self.hydra_mem.proj.weight.shape[1])
                )
            else:
                self.hydra_mem.proj.weight.zero_()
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
        hydra_tbl = sum(t.weight.numel() for t in self.hydra_mem.tables) if self.hydra_mem is not None else 0
        non_emb = total - emb - head - ve - hydra_tbl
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
            ve_params=ve,
            hydra_params=hydra_tbl,
            embed_plus_head_params=emb + head + ve + hydra_tbl,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Precasts Linear weights (excluding FP32 `rel_proj` and `lm_head`) to bf16 for zero-cast CUDA eval."""
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear) and not name.endswith("rel_proj") and name != "lm_head":
                if mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)

    def set_hydra_canon_lut(self, canon_lut: torch.Tensor):
        if self.hydra_mem is not None:
            self.hydra_mem.canon_lut = canon_lut.to(device=self.embed.weight.device, dtype=torch.long).contiguous()

    def _should_ckpt_layer(self, layer_idx: int, ckpt_mode: str, loop_start: int, loop_end: int) -> bool:
        if ckpt_mode == "none":
            return False
        if ckpt_mode == "all":
            return True
        if ckpt_mode == "half":
            return (layer_idx % 2) == 1
        return loop_start <= layer_idx < loop_end

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes=None,
        return_mid: bool = False,
        var_drop_p: float = 0.0,
        var_drop_seq_len: int = 0,
    ):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 on CUDA (or CPU bf16 test)."""
        global _PACK_GEMM_ENABLED
        _PACK_GEMM_ENABLED = bool(self.c.get("pack_gemm", True))
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        n_toks = ids.numel()
        use_bf16 = ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        run_dt = torch.bfloat16 if use_bf16 else torch.float32
        if n_toks == 0:
            empty = torch.empty((0, int(self.c["hidden"])), dtype=run_dt, device=ids.device)
            return (empty, empty) if return_mid else empty

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        doc_start._split_band_pack = {}
        use_fourier_any = int(self.c.get("fourier_rel_near", 0)) > 0 and inkling_attn_fourier is not None
        if _use_triton_kernels(ids) and precompute_attn_bounds is not None and not use_fourier_any:
            win_sz = int(self.c["sliding_window_size"])
            rel_ext = int(self.c["rel_extent"])
            bounds_sl, bounds_fl = precompute_attn_bounds(
                doc_start, doc_end, n_toks, win_sz, rel_ext,
                need_bwd=torch.is_grad_enabled(), cu_seqlens=cu_seqlens,
            )
        else:
            bounds_sl = None
            bounds_fl = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl)

        x_emb = self.embed_tokens(ids)
        eff_drop = max(self.emb_drop_p, float(var_drop_p))
        if self.training and eff_drop > 0.0:
            T_vd = int(var_drop_seq_len) if int(var_drop_seq_len) > 0 else 0
            if T_vd > 0 and n_toks % T_vd == 0 and float(var_drop_p) > 0.0:
                b_vd = n_toks // T_vd
                keep_p = 1.0 - eff_drop
                vd_mask = (
                    torch.rand((b_vd, 1, x_emb.shape[-1]), dtype=torch.float32, device=x_emb.device) < keep_p
                ).to(x_emb.dtype) * (1.0 / keep_p)
                x_emb = (x_emb.view(b_vd, T_vd, x_emb.shape[-1]) * vd_mask).view_as(x_emb)
            else:
                x_emb = F.dropout(x_emb, p=eff_drop, training=True)
        if self.training and self.neftune_noise > 0.0:
            rms_x = x_emb.detach().float().square().mean().sqrt().clamp(min=1e-8)
            x_emb = x_emb + torch.empty_like(x_emb).uniform_(-1.0, 1.0) * (
                (float(self.neftune_noise) * math.sqrt(3.0)) * rms_x
            ).to(x_emb.dtype)

        x_emb_in = (
            x_emb.float() * float(self.c["hidden"])
            if bool(self.c.get("embed_sqrt_scale", True))
            else x_emb
        )
        use_ar2_top = _use_ar2_kernels(x_emb, bool(self.c.get("use_attnres_v2", True)))
        h0 = (
            _ar2.rms_norm_bf16(x_emb_in, self.embed_norm, eps, run_dt)
            if use_ar2_top
            else inkling_rms_norm(x_emb_in, self.embed_norm, eps).to(run_dt)
        )
        if self.use_smear and self.smear_proj is not None:
            h0_f = h0.float()
            g_sm = 0.20 * torch.sigmoid(torch.mv(h0_f, self.smear_proj.float()).unsqueeze(-1) + self.smear_bias.float())
            prev_h = F.pad(h0_f[:-1] * same1, (0, 0, 1, 0)) if n_toks > 1 else torch.zeros_like(h0_f)
            hidden_states = ((1.0 - g_sm) * h0_f + g_sm * prev_h).to(run_dt)
        else:
            hidden_states = h0
        normed_blocks: list = []
        if self.hydra_mem is not None:
            h_hyd = self.hydra_mem(ids, same1, same2, same3, run_dt)
            if self.hydra_mode == "source0":
                normed_blocks = (
                    [h_hyd]
                    if self.hydra_proj_zero
                    else [unweighted_rms_norm_f32(h_hyd, eps).to(run_dt)]
                )
            else:
                hidden_states = (hidden_states.float() + h_hyd.float()).to(run_dt)
        x0_lex = hidden_states

        KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
        ve_cache = {}
        for slot, l_idx in enumerate(self.ve_layers):
            ve_cache[l_idx] = (
                self.ve_embeds[slot](ids).to(run_dt).view(n_toks, KV, hd),
                self.ve_gates[slot],
            )

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        ckpt_mode = str(self.c.get("ckpt_mode", "half")) if use_ckpt else "none"
        mid_idx = max(0, len(self.layers) // 2 - 1)
        h_mid = None

        if n_passes <= 1:
            for blk in self.layers:
                ve_pair = ve_cache.get(blk.layer_idx)
                ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                if self._should_ckpt_layer(blk.layer_idx, ckpt_mode, loop_start, loop_end):
                    new_h, normed_br, msar_br = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex, use_reentrant=False
                    )
                else:
                    new_h, normed_br, msar_br = blk(hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex)
                if normed_br is not None:
                    normed_blocks = (
                        [*normed_blocks, normed_br]
                        if msar_br is None
                        else [*normed_blocks, normed_br, msar_br]
                    )
                hidden_states = new_h
                if return_mid and blk.layer_idx == mid_idx:
                    h_mid = hidden_states
        else:
            for blk in self.layers[:loop_start]:
                ve_pair = ve_cache.get(blk.layer_idx)
                ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                new_h, normed_br, msar_br = blk(hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex)
                if normed_br is not None:
                    normed_blocks = (
                        [*normed_blocks, normed_br]
                        if msar_br is None
                        else [*normed_blocks, normed_br, msar_br]
                    )
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            loop_start_br_len = 0

            for li0, blk in enumerate(self.layers[loop_start:loop_end]):
                ve_pair = ve_cache.get(blk.layer_idx)
                ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                if use_ckpt:
                    new_h, normed_br, msar_br = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex, use_reentrant=False
                    )
                else:
                    new_h, normed_br, msar_br = blk(hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex)
                if li0 == 0:
                    loop_start_br_len = (0 if normed_br is None else (1 if msar_br is None else 2))
                if normed_br is not None:
                    normed_blocks = (
                        [*normed_blocks, normed_br]
                        if msar_br is None
                        else [*normed_blocks, normed_br, msar_br]
                    )
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + max(1, loop_start_br_len):]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    ve_pair = ve_cache.get(blk.layer_idx)
                    ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                    if use_ckpt:
                        new_h, normed_br, msar_br = grad_ckpt(
                            blk, hidden_states, normed_blocks, msgs_i, meta, ve_t, veg_t, x0_lex, use_reentrant=False
                        )
                    else:
                        new_h, normed_br, msar_br = blk(hidden_states, normed_blocks, msgs_i, meta, ve_t, veg_t, x0_lex)
                    if normed_br is not None:
                        normed_blocks = (
                            [*normed_blocks, normed_br]
                            if msar_br is None
                            else [*normed_blocks, normed_br, msar_br]
                        )
                    hidden_states = new_h
                    if return_mid and blk.layer_idx == mid_idx:
                        h_mid = hidden_states

            for blk in self.layers[loop_end:]:
                ve_pair = ve_cache.get(blk.layer_idx)
                ve_t, veg_t = ve_pair if ve_pair is not None else (None, None)
                new_h, normed_br, msar_br = blk(hidden_states, normed_blocks, None, meta, ve_t, veg_t, x0_lex)
                if normed_br is not None:
                    normed_blocks = (
                        [*normed_blocks, normed_br]
                        if msar_br is None
                        else [*normed_blocks, normed_br, msar_br]
                    )
                hidden_states = new_h
                if return_mid and blk.layer_idx == mid_idx:
                    h_mid = hidden_states

        if use_ar2_top:
            h_out = _ar2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, self.final_input_query, self.norm, eps, run_dt
            )
        else:
            final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
            h_out = rms_norm_f32(final_h, self.norm, eps).to(run_dt)
        if return_mid:
            if h_mid is None:
                h_m = h_out
            elif use_ar2_top:
                h_m = _ar2.rms_norm_bf16(h_mid, self.norm, eps, run_dt)
            else:
                h_m = rms_norm_f32(h_mid, self.norm, eps).to(run_dt)
            return h_out, h_m
        return h_out


class _InklingModProxy:
    def __getattr__(self, name: str):
        return globals()[name]

    def __setattr__(self, name: str, value):
        globals()[name] = value


_inkling_static_sconv.patch(_InklingModProxy())
_inkling_ckpt.patch(_InklingModProxy())


class _M:
    """Stateless pure-static causal scorer wrapper supporting both `Inkling2Mini` and `MHGAU`."""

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
        W_src = self.model.lm_head.weight
        h_rows = getattr(self.model, "head_surface_rows", None)
        if h_rows is not None and h_rows.numel() > 0:
            W = self.model.effective_lm_head_weight()
            return W.to(dtype).t().contiguous()
        if self._w_t_cache is None or self._w_t_cache.dtype != dtype or self._w_t_cache.device != W_src.device:
            W = self.model.effective_lm_head_weight()
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
        return self._w_t_cache

    def _get_head_bias(self) -> torch.Tensor | None:
        hb = getattr(self.model, "head_bias", None)
        if hb is None or hb.numel() == 0:
            return None
        return hb.detach().to(device=self.device, dtype=torch.float32).view(1, -1)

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
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        h = self.hidden_for_ids(ids)
        W_t = self._get_head_t(h.dtype)
        b_row = self._get_head_bias()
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
            if b_row is not None:
                out[i:j].add_(b_row)
        return out.view(B, T, -1)


def blend_ensemble_logprobs(lp_a: torch.Tensor, lp_b: torch.Tensor, ens_cfg: dict) -> torch.Tensor:
    """Convex log-space blend of Linear Mixture (`beta_geo=0`) and Product-of-Experts (`beta_geo=1`)."""
    w_a = min(max(float(ens_cfg.get("w_a", 0.5)), 0.0), 1.0)
    beta_geo = min(max(float(ens_cfg.get("beta_geo", 0.0)), 0.0), 1.0)
    if w_a >= 1.0 - 1e-7:
        return lp_a
    if w_a <= 1e-7:
        return lp_b
    w_b = 1.0 - w_a
    if beta_geo <= 1e-7:
        return torch.logaddexp(lp_a + math.log(w_a), lp_b + math.log(w_b))
    if beta_geo >= 1.0 - 1e-7:
        return F.log_softmax(w_a * lp_a + w_b * lp_b, dim=-1)
    lp_lin = torch.logaddexp(lp_a + math.log(w_a), lp_b + math.log(w_b))
    lp_geo = F.log_softmax(w_a * lp_a + w_b * lp_b, dim=-1)
    return torch.logaddexp(
        lp_lin + math.log(1.0 - beta_geo),
        lp_geo + math.log(beta_geo),
    )


class _EnsembleM:
    """Pure-static, strictly causal, stateless K=2 heterogeneous ensemble runner (`model_a` + `model_b`)."""

    def __init__(self, model_a: nn.Module, model_b: nn.Module, tok, device, context: int, ens_cfg: dict):
        self.runner_a = _M(model_a, tok, device, context)
        self.runner_b = _M(model_b, tok, device, context)
        self.model_a = model_a
        self.model_b = model_b
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model_a.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.ens_cfg = dict(ens_cfg) if ens_cfg else {"enabled": True, "w_a": 0.5, "beta_geo": 0.5}
        self.inv_tau_a = float(self.ens_cfg.get("inv_tau_a", 1.0))
        self.inv_tau_b = float(self.ens_cfg.get("inv_tau_b", 1.0))
        self.logits_chunk = int(self.ens_cfg.get("logits_chunk", 2048))
        self.vocab = int(model_a.c["vocab"])

    def tokenize(self, text: str):
        return self.runner_a.tokenize(text)

    def token_offsets(self, text: str):
        return self.runner_a.token_offsets(text)

    def detokenize(self, ids):
        return self.runner_a.detokenize(ids)

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, self.vocab), dtype=torch.float32, device=self.device)
        h_a = self.runner_a.hidden_for_ids(ids)
        h_b = self.runner_b.hidden_for_ids(ids)
        Wa_t = self.runner_a._get_head_t(h_a.dtype)
        Wb_t = self.runner_b._get_head_t(h_b.dtype)
        ba = self.runner_a._get_head_bias()
        bb = self.runner_b._get_head_bias()
        out = torch.empty(B * T, self.vocab, dtype=torch.float32, device=self.device)
        chk = max(256, self.logits_chunk)
        inv_ta = self.inv_tau_a
        inv_tb = self.inv_tau_b
        for i in range(0, B * T, chk):
            za = (h_a[i:i + chk] @ Wa_t).float()
            zb = (h_b[i:i + chk] @ Wb_t).float()
            if ba is not None:
                za.add_(ba)
            if bb is not None:
                zb.add_(bb)
            if inv_ta != 1.0:
                za.mul_(inv_ta)
            if inv_tb != 1.0:
                zb.mul_(inv_tb)
            lp_a = F.log_softmax(za, dim=-1)
            lp_b = F.log_softmax(zb, dim=-1)
            out[i:i + chk] = blend_ensemble_logprobs(lp_a, lp_b, self.ens_cfg)
        return out.view(B, T, self.vocab)


def _fast_load_model(cfg_m: dict, pt_path: str, device) -> nn.Module:
    arch = str(cfg_m.get("arch", "gau"))
    with torch.device("meta"):
        if arch == "inkling2":
            m = Inkling2Mini(cfg_m, init_weights=False)
        else:
            m = MHGAU(cfg_m, init_weights=False)
    sd = torch.load(pt_path, map_location=device, weights_only=True)
    if sd.get("head_bias") is not None and getattr(m, "head_bias", None) is None:
        m.register_buffer("head_bias", torch.empty_like(sd["head_bias"], device="meta"), persistent=True)
    m.load_state_dict(sd, assign=True)
    if isinstance(m, MHGAU):
        m._const_one = torch.ones(1, dtype=torch.float32, device=device)
        m._const_zero = torch.zeros(1, dtype=torch.float32, device=device)
    elif isinstance(m, Inkling2Mini) and torch.device(device).type == "cuda":
        m.precast_eval_bf16_()
    m.eval()
    return m


_fast_load_mhgau = _fast_load_model


def load(out_dir, device):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f_cfg:
        cfg = json.load(f_cfg)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble", {})
    if isinstance(ens_cfg, dict) and bool(ens_cfg.get("enabled", False)):
        model_a = _fast_load_model(cfg["model_a"], os.path.join(out_dir, "model_a.pt"), device)
        model_b = _fast_load_model(cfg["model_b"], os.path.join(out_dir, "model_b.pt"), device)
        ctx_len = int(cfg["model_a"]["seq_len"])
        return _EnsembleM(model_a, model_b, tok, device, ctx_len, ens_cfg)

    model = _fast_load_model(cfg["model"], os.path.join(out_dir, "model.pt"), device)
    if getattr(model, "hydra_mem", None) is not None and hasattr(model, "set_hydra_canon_lut"):
        v_sz = int(cfg["model"]["vocab"])
        if isinstance(tok, CopyTikTok):
            _, _, canon_lut_np, _ = build_transducer_conjugate_tables(tok, v_sz)
            model.set_hydra_canon_lut(torch.as_tensor(canon_lut_np, dtype=torch.long, device=device))
        else:
            model.set_hydra_canon_lut(torch.arange(v_sz, dtype=torch.long, device=device))
    num_passes = cfg.get("num_passes", None)
    return _M(model, tok, device, cfg["model"]["seq_len"], num_passes=num_passes)
