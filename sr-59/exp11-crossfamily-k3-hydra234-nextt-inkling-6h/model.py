"""Pure-Static Hopper SM90 Hybrid Copy-GAU + SwiGLU (`MHGAU`) + `IsoHomoCopyTikTok` + `DualSurface`.

Group B (Data efficiency & anti-memorization, `sr-26/exp04-dualsurf-roweq-static-900s`):
  - Builds on `sr-30/exp01-abl-noptr-900s@e5315ca0` (pure-static 243.4M Hybrid Copy-GAU + SwiGLU at native 32K)
    + `sr-54/codec-short-decode` (`short_decode`).
  - Pure-static autoregressive trunk only (zero auxiliary inference heads, zero post-hoc adaptation).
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_grad_ckpt

import lexical as LEX
from short_decode import decode as _short_decode
import triton_kernels as TK

from inkling_attn_fourier import (
    inkling_attn_fourier as _inkling_attn_fourier,
    projected_rel_proj as _projected_rel_proj,
    _FourierSplitBandAttn as _FourierSplitBandAttn,
)
try:
    import triton as _triton  # noqa: F401
    from inkling_split_band_attn import inkling_split_band_attn as inkling_attn_fused
    from inkling_attnres import block_attn_res as _fused_block_attn_res
    precompute_attn_bounds = None
    _HAS_INK_TRITON = True
except Exception:
    inkling_attn_fused = None
    precompute_attn_bounds = None
    _fused_block_attn_res = None
    _HAS_INK_TRITON = False

import inkling_static_sconv as _inkling_static_sconv
import inkling_dyn_sconv as _inkling_dyn_sconv
import inkling_canond_swiglu as _inkling_canond_swiglu
import inkling_ckpt as _inkling_ckpt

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
    use_ptr_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    logit_softcap=False,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    use_k_ro_bias=True,
    window_schedule=(1024, 2048, 4096, 8192, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
    use_hydra_out=False,
    hydra_dim=64,
    hydra_primes=(16381, 16369, 16363),
    hydra_gate_init=0.25,
    hydra_per_norm=True,
)

INKLING_CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=24,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=0,
    fourier_rel_freqs=32,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    n_layers_per_attn_res_block=6,
    loop_start=6,
    loop_end=18,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    split_ckpt=True,
    use_canon_d=True,
    xsa_mode="all",
    depth_heads=1,
    use_unit_sconv=False,
    use_q_sconv=False,
    use_canon_emb=True,
    use_smear=True,
    use_x0_ve=False,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    emb_sqrtD=False,
    indep_head=True,
    emb_drop=0.0,
    inv_temp=1.0,
    use_hydra_out=False,
    hydra_dim=64,
    hydra_primes=(16381, 16369, 16363),
    hydra_gate_init=0.25,
    hydra_per_norm=True,
    use_x0_gates=False,
    x0_gate_init=0.10,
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
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                char_len[idx] = len(s)
                ps[idx] = s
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

    specials_set = set(tok.special_tokens.values())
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
    k_ro_bias=None,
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
    if k_ro_bias is not None and r_dim == 32:
        kf = torch.cat([kf[:, :, :32] + k_ro_bias.view(1, KV, 32).float(), kf[:, :, 32:]], dim=-1)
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
        self.use_k_ro_bias = bool(c.get("use_k_ro_bias", False)) and (r_dim == 32)
        if self.use_k_ro_bias:
            self.k_ro_bias = nn.Parameter(torch.zeros(KV * 32))
        else:
            self.register_parameter("k_ro_bias", None)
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
            self.k_ro_bias,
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


class HydraOut234(nn.Module):
    """Static, strictly causal, <eos>-doc-isolated {2,3,4}-gram prime XOR-hash readout memory.

    Pure learned static embedding + linear projection added to final hidden states right before `lm_head`:
    zero trunk activation VRAM, `<0.1 ms` per 32K doc, 100% architecture-agnostic (`Inkling2Mini` & `MHGAU`).
    """

    def __init__(
        self,
        hidden: int,
        dim: int = 64,
        primes=(16381, 16369, 16363),
        gate_init: float = 0.25,
        per_norm: bool = True,
    ):
        super().__init__()
        self.primes = tuple(int(p) for p in primes)
        self.dim = int(dim)
        self.gate_init = float(gate_init)
        self.per_norm = bool(per_norm)
        self.emb2 = nn.Embedding(self.primes[0], self.dim)
        self.emb3 = nn.Embedding(self.primes[1], self.dim)
        self.emb4 = nn.Embedding(self.primes[2], self.dim)
        self.proj = nn.Linear(3 * self.dim, int(hidden), bias=False)
        self.gate = nn.Parameter(torch.full((int(hidden),), self.gate_init, dtype=torch.float32))

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        dev = self.proj.weight.device
        for e in (self.emb2, self.emb3, self.emb4):
            t = torch.empty(e.weight.shape, dtype=torch.float32)
            nn.init.normal_(t, mean=0.0, std=0.02, generator=g)
            e.weight.copy_(t.to(device=dev, dtype=e.weight.dtype))
        tp = torch.empty(self.proj.weight.shape, dtype=torch.float32)
        nn.init.normal_(tp, mean=0.0, std=0.1 / math.sqrt(3 * self.dim), generator=g)
        self.proj.weight.copy_(tp.to(device=dev, dtype=self.proj.weight.dtype))
        self.gate.fill_(self.gate_init)

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return torch.zeros((0, self.gate.numel()), dtype=out_dtype, device=ids.device)
        dev = ids.device
        t0 = ids.to(torch.int64)
        if N > 1:
            t1 = torch.cat((torch.zeros(1, dtype=torch.int64, device=dev), t0[:-1]))
            m_1 = F.pad(same1, (0, 0, 1, 0))
        else:
            t1 = torch.zeros(N, dtype=torch.int64, device=dev)
            m_1 = torch.zeros((N, 1), dtype=torch.float32, device=dev)
        if N > 2:
            t2 = torch.cat((torch.zeros(2, dtype=torch.int64, device=dev), t0[:-2]))
            m_2 = F.pad(same2, (0, 0, 2, 0))
        else:
            t2 = torch.zeros(N, dtype=torch.int64, device=dev)
            m_2 = torch.zeros((N, 1), dtype=torch.float32, device=dev)
        if N > 3:
            t3 = torch.cat((torch.zeros(3, dtype=torch.int64, device=dev), t0[:-3]))
            m_3 = F.pad(same3, (0, 0, 3, 0))
        else:
            t3 = torch.zeros(N, dtype=torch.int64, device=dev)
            m_3 = torch.zeros((N, 1), dtype=torch.float32, device=dev)
        m0 = t0 * 2654435761
        m1 = t1 * 2246822519
        m2 = t2 * 3266489917
        m3 = t3 * 668265263
        p2, p3, p4 = self.primes
        h2 = torch.remainder(m0 ^ m1, p2)
        h3 = torch.remainder(m0 ^ m1 ^ m2, p3)
        h4 = torch.remainder(m0 ^ m1 ^ m2 ^ m3, p4)
        e2 = self.emb2(h2).float()
        e3 = self.emb3(h3).float()
        e4 = self.emb4(h4).float()
        if self.per_norm:
            e2 = (e2 * e2.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()) * m_1
            e3 = (e3 * e3.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()) * m_2
            e4 = (e4 * e4.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()) * m_3
            cat_n = torch.cat((e2, e3, e4), dim=-1)
        else:
            cat = torch.cat((e2 * m_1, e3 * m_2, e4 * m_3), dim=-1)
            cat_n = cat * cat.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
        out = self.proj(cat_n.to(self.proj.weight.dtype)).float() * self.gate.float()
        return out.to(out_dtype)

    def forward_from_cu(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        n_toks = ids.numel()
        if n_toks == 0:
            return torch.zeros((0, self.gate.numel()), dtype=out_dtype, device=ids.device)
        idx = torch.arange(n_toks, device=cu_seqlens.device, dtype=torch.int32)
        seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_toks > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
        same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_toks > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
        same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_toks > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
        return self.forward(ids, same1, same2, same3, out_dtype)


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
        if bool(self.c.get("use_hydra_out", False)):
            self.hydra_out = HydraOut234(
                hidden=D,
                dim=int(self.c.get("hydra_dim", 64)),
                primes=tuple(self.c.get("hydra_primes", (16381, 16369, 16363))),
                gate_init=float(self.c.get("hydra_gate_init", 0.25)),
                per_norm=bool(self.c.get("hydra_per_norm", True)),
            )
        else:
            self.hydra_out = None
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32), persistent=True)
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
        self.head_bias.zero_()
        if self.hydra_out is not None:
            self.hydra_out.init_weights(seed)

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
            if blk.k_ro_bias is not None:
                blk.k_ro_bias.zero_()
            if blk.w_ctw0 is not None:
                blk.w_ctw0.copy_(
                    (torch.eye(blk.H, device=blk.w_ctw0.device, dtype=blk.w_ctw0.dtype) * blk.ctw0_diag_init).reshape(-1)
                )
                blk.b_ctw0.fill_(blk.ctw0_bias_init)
                blk.w_ctw1.zero_()
                blk.b_ctw1.zero_()
                blk.s_iso.fill_(blk.s_iso_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(1.0)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(1.0)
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
        neftune_eta: float = 0.0,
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
        if self.training and neftune_eta > 0.0:
            rms = raw.detach().float().pow(2).mean().add(1e-6).sqrt()
            raw = raw + (torch.rand_like(raw) * 2.0 - 1.0) * (float(neftune_eta) * rms).to(dt)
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
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink, blk.k_ro_bias,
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
                        if self.hydra_out is not None:
                            h_final = h_final + self.hydra_out.forward_from_cu(ids_flat, cu_seqlens, h_final.dtype)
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
                    if self.hydra_out is not None:
                        h_final = h_final + self.hydra_out.forward_from_cu(ids_flat, cu_seqlens, h_final.dtype)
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
        if self.hydra_out is not None:
            h_final = h_final + self.hydra_out.forward_from_cu(ids_flat, cu_seqlens, h_final.dtype)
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
    pos_ids = np.ones(N, dtype=np.int64)
    pos_ids[0] = 0
    pos_ids[pos_starts[1:]] = 1 - np.diff(pos_starts)
    np.cumsum(pos_ids, out=pos_ids)
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep



def apply_logit_softcap_(x: torch.Tensor) -> torch.Tensor:
    """In-place asymmetric sigmoid logit softcap: 23 * sigmoid((z + 5) / 7.5)."""
    return x.add_(5.0).mul_(1.0 / 7.5).clamp_(-80.0, 80.0).sigmoid_().mul_(23.0)


# ==============================================================================
# Inkling 2 Mini (1-Pass / Multi-Pass SM90 Fused Stack + Canon-D + XSA + DualSurface)
# ==============================================================================
def _use_ink_triton_kernels(t: torch.Tensor) -> bool:
    return bool(_HAS_INK_TRITON and t.is_cuda)


def ink_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def ink_rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def ink_unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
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
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_start._sr48_pack = {}
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


static_sconv = _inkling_static_sconv.static_sconv
unit_static_sconv = _inkling_static_sconv.unit_static_sconv
dynamic_sconv = _inkling_dyn_sconv.dynamic_sconv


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
    p_norm = ink_unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k : k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k : k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def _mhar_block_attn_res_impl(
    normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float, depth_heads: int
):
    """Multi-Head Block AttnRes (MHAR) over `depth_heads` independent depth-routing subspaces."""
    p_norm = ink_unweighted_rms_norm_f32(partial, eps)
    states = [*normed_blocks, p_norm]
    K = len(states)
    N, D = p_norm.shape
    G = int(depth_heads)
    Dg = D // G
    scale = Dg ** -0.5
    st = torch.stack([s.float().view(N, G, Dg) for s in states], dim=-2)  # [N, G, K, Dg]
    if query.ndim == 1:
        qf = query.float().view(1, G, 1, Dg) * scale
        scores = (st * qf).sum(dim=-1)  # [N, G, K]
        probs = F.softmax(scores, dim=-1)
        return (probs.unsqueeze(-1) * st).sum(dim=-2).reshape(N, D)
    Q = query.shape[0]
    qf = query.squeeze(1).float().view(Q, G, Dg) * scale
    st_g = st.permute(1, 0, 2, 3).reshape(G, N * K, Dg)
    qf_g = qf.permute(1, 2, 0)
    scores = torch.bmm(st_g, qf_g).view(G, N, K, Q).permute(1, 3, 0, 2)  # [N, Q, G, K]
    probs = F.softmax(scores, dim=-1)
    out = torch.matmul(probs.permute(2, 0, 1, 3), st.permute(1, 0, 2, 3))  # [G, N, Q, Dg]
    return out.permute(1, 2, 0, 3).reshape(N, Q, D).unbind(1)


def _ink_block_ar_dispatch(
    normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float, depth_heads: int = 1
):
    if int(depth_heads) <= 1:
        return _INK_BLOCK_AR(normed_blocks, partial, query, eps)
    return _INK_MHAR(normed_blocks, partial, query, eps, int(depth_heads))


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = ink_unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k : k + 1] * states[k].float().unsqueeze(1))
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


_INK_BLOCK_AR = _fused_block_attn_res if _HAS_INK_TRITON else _block_attn_res_impl
_INK_MHAR = _mhar_block_attn_res_impl
_INK_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _INK_MSG_GATE(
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
    x0_in=None,
    ve_w=None,
    ve_gate=None,
    q_sconv_w=None,
    use_unit_sconv: bool = False,
    same_qkv_in: bool = False,
    w_qkvrs_packed=None,
    kv_sconv_packed=None,
    w_qrs_packed=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    n_q = H * hd
    n_kv = KV * hd
    sconv_fn = unit_static_sconv if use_unit_sconv else static_sconv
    if same_qkv_in:
        # Single 5-way WGMMA GEMM [wq, wk, wv, wsink, wrel] + paired KV static_sconv (100% of 1-pass sliding layers!)
        w_pack = (
            w_qkvrs_packed
            if (w_qkvrs_packed is not None and w_qkvrs_packed.dtype == dt)
            else torch.cat((wq, wk, wv, wsink, wrel), dim=0).to(dt)
        )
        qkvrs = F.linear(q_in, w_pack)
        q_raw2d = qkvrs[:, :n_q]
        kv_raw = qkvrs[:, n_q : n_q + 2 * n_kv]
        sinks = qkvrs[:, n_q + 2 * n_kv : n_q + 2 * n_kv + H].float()
        rel_raw = qkvrs[:, n_q + 2 * n_kv + H :].view(N, H, d_rel)
        kv_w = kv_sconv_packed if kv_sconv_packed is not None else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
        kv_conv = sconv_fn(kv_raw, kv_w, same1, same2, same3)
        k_conv = kv_conv[:, :n_kv].view(N, KV, hd)
        v_conv = kv_conv[:, n_kv:].view(N, KV, hd)
    else:
        w_qrs = (
            w_qrs_packed
            if (w_qrs_packed is not None and w_qrs_packed.dtype == dt)
            else torch.cat((wq, wsink, wrel), dim=0).to(dt)
        )
        qrs = F.linear(q_in, w_qrs)
        q_raw2d = qrs[:, :n_q]
        sinks = qrs[:, n_q : n_q + H].float()
        rel_raw = qrs[:, n_q + H :].view(N, H, d_rel)
        k_conv = sconv_fn(F.linear(k_in, wk.to(dt)), k_sconv_w, same1, same2, same3).view(N, KV, hd)
        v_conv = sconv_fn(F.linear(v_in, wv.to(dt)), v_sconv_w, same1, same2, same3).view(N, KV, hd)

    if q_sconv_w is not None:
        q_raw2d = unit_static_sconv(q_raw2d, q_sconv_w, same1, same2, same3)
    q = scaled_l2_clip(q_raw2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)
    k = l2_clip(k_conv, qk_clip)
    if ve_w is not None and ve_gate is not None and x0_in is not None:
        ve_raw = F.linear(x0_in, ve_w.to(x0_in.dtype)).view(N, KV, hd).float()
        g_ve = (2.0 * torch.sigmoid(F.linear(v_in[:, :32].float(), ve_gate.view(KV, 32).float()))).unsqueeze(-1)
        v_conv = v_conv.float() + g_ve * ve_raw
    v = ink_unweighted_rms_norm_f32(v_conv, eps).to(dt)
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
    x0_in=None,
    ve_w=None,
    ve_gate=None,
    q_sconv_w=None,
    w_qrs_packed=None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    n_q = H * hd
    ls = log_scale[:, None, None]
    # Single 3-way WGMMA GEMM [wq, wsink, wrel] on full-attention layers
    w_qrs = (
        w_qrs_packed
        if (w_qrs_packed is not None and w_qrs_packed.dtype == dt)
        else torch.cat((wq, wsink, wrel), dim=0).to(dt)
    )
    qrs = F.linear(q_in, w_qrs)
    q_raw2d = qrs[:, :n_q]
    sinks = qrs[:, n_q : n_q + H].float()
    rel_raw = qrs[:, n_q + H :].view(N, H, d_rel)
    if q_sconv_w is not None:
        q_raw2d = unit_static_sconv(q_raw2d, q_sconv_w, same1, same2, same3)
    q = (scaled_l2_clip(q_raw2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_w is not None and ve_gate is not None and x0_in is not None:
        ve_raw = F.linear(x0_in, ve_w.to(x0_in.dtype)).view(N, KV, hd).float()
        g_ve = (2.0 * torch.sigmoid(F.linear(v_in[:, :32].float(), ve_gate.view(KV, 32).float()))).unsqueeze(-1)
        v_conv = v_conv.float() + g_ve * ve_raw
    v = ink_unweighted_rms_norm_f32(v_conv, eps).to(dt)

    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    v: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor = None,
    use_xsa: bool = False,
    use_unit_sconv: bool = False,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if use_xsa:
        # Exclusive Self-Attention (XSA): project out self-value direction in GQA groups (zero extra params/HBM)
        H, hd = attn_out.shape[1], attn_out.shape[2]
        KV = v.shape[1]
        y_g = attn_out.float().view(N, KV, H // KV, hd)
        v_n = F.normalize(v.float(), dim=-1, eps=1e-12).unsqueeze(2)
        y_flat = (y_g - (y_g * v_n).sum(dim=-1, keepdim=True) * v_n).reshape(N, H * hd)
    else:
        y_flat = attn_out.reshape(N, -1).float()
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (y_flat * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    sconv_fn = unit_static_sconv if use_unit_sconv else static_sconv
    out = sconv_fn(proj, pa_sconv_w, same1, same2, same3).float()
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
    pm_scale: torch.Tensor = None,
    canon_d_gate_w: torch.Tensor = None,
    canon_d_up_w: torch.Tensor = None,
    use_unit_sconv: bool = False,
    doc_start: torch.Tensor = None,
    w_gu_packed: torch.Tensor = None,
):
    h = ink_rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    dt = h.dtype
    w_gu = (
        w_gu_packed
        if (w_gu_packed is not None and w_gu_packed.dtype == dt)
        else torch.cat((wg, wu), dim=0).to(dt)
    )
    gu_raw = F.linear(h, w_gu)
    if canon_d_gate_w is not None and canon_d_up_w is not None and doc_start is not None:
        # Zero-extra-VRAM fused SM90 Triton packed Canon-D + Softcap-SwiGLU (saves 7.25-9.66 GiB HBM!)
        act = _inkling_canond_swiglu.canond_swiglu_packed(
            gu_raw, canon_d_gate_w, canon_d_up_w, doc_start, gate_cap, up_cap
        )
    else:
        I = wg.shape[0]
        gate_raw = gu_raw[:, :I]
        up_raw = gu_raw[:, I:]
        if canon_d_gate_w is not None:
            gate_raw = unit_static_sconv(gate_raw, canon_d_gate_w, same1, same2, same3)
        if canon_d_up_w is not None:
            up_raw = unit_static_sconv(up_raw, canon_d_up_w, same1, same2, same3)
        gate = gate_raw.float()
        up = up_raw.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    sconv_fn = unit_static_sconv if use_unit_sconv else static_sconv
    res = sconv_fn(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_INK_SLIDE_PRE = _sliding_attn_pre
_INK_FULL_PRE = _full_attn_pre
_INK_ATTN_POST = _attn_out_and_sconv
_INK_MLP_POST = _mlp_and_sconv
_INK_COMPILED = False


def reset_inkling_compile():
    global _INK_SLIDE_PRE, _INK_FULL_PRE, _INK_ATTN_POST, _INK_MLP_POST, _INK_MSG_GATE, _INK_MHAR, _INK_COMPILED
    _INK_SLIDE_PRE = _sliding_attn_pre
    _INK_FULL_PRE = _full_attn_pre
    _INK_ATTN_POST = _attn_out_and_sconv
    _INK_MLP_POST = _mlp_and_sconv
    _INK_MSG_GATE = _msg_gate_fn
    _INK_MHAR = _mhar_block_attn_res_impl
    _INK_COMPILED = False
    if _FourierSplitBandAttn is not None:
        _FourierSplitBandAttn._DLOG_BUF.clear()


def compile_inkling_blocks(**kw):
    global _INK_SLIDE_PRE, _INK_FULL_PRE, _INK_ATTN_POST, _INK_MLP_POST, _INK_MSG_GATE, _INK_MHAR, _INK_COMPILED
    _INK_SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _INK_FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _INK_ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _INK_MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _INK_MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _INK_MHAR = torch.compile(_mhar_block_attn_res_impl, **kw)
    _INK_COMPILED = True


def _ink_attn_dispatch(blk, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, _log_scale, _s1, _s2, _s3, cu_seqlens, bounds_sl, bounds_fl, _x0_in = meta
    f_near = int(getattr(blk, "fourier_rel_near", 0))
    f_freq = int(getattr(blk, "fourier_rel_freqs", 32))
    if f_near > 0 and f_near < blk.rel_ext:
        if _use_ink_triton_kernels(q) and _inkling_attn_fourier is not None and f_near in (64, 128):
            return _inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                f_near, f_freq,
            )
        rel_w = _projected_rel_proj(blk.rel_proj.weight, f_near, f_freq)
        return inkling_attn_ref(
            q, k, v, rel_states, rel_w, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if _use_ink_triton_kernels(q):
        return inkling_attn_fused(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            bounds_sl if blk.is_sliding else bounds_fl,
        )
    return inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_every", 6)))
        full_off_raw = int(c.get("full_offset", -1))
        full_off = (full_every - 1) if full_off_raw < 0 else (full_off_raw % full_every)
        self.is_sliding = (layer_idx % full_every != full_off)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_x0_ve = bool(c.get("use_x0_ve", False))
        xsa_mode = str(c.get("xsa_mode", "none"))
        self.use_xsa = (xsa_mode == "all") or (xsa_mode == "full" and not self.is_sliding)
        self.use_unit_sconv = bool(c.get("use_unit_sconv", False))
        self.depth_heads = int(c.get("depth_heads", 1))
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
        if bool(c.get("use_q_sconv", False)):
            self.q_sconv = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_sconv", None)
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
        if bool(c.get("sublayer_scale", False)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_out_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_out_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if bool(c.get("use_canon_d", False)):
            self.canon_d_gate = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        if self.use_x0_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate = nn.Parameter(torch.zeros(KV * 32))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        # Eval-only pre-packed WGMMA weights (populated only in `_load_model_fast`, ignored during training)
        self._w_qkvrs_bf16 = None
        self._kv_sconv_packed = None
        self._w_qrs_bf16 = None
        self._w_gu_bf16 = None

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, x0_in = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        ve_w = self.ve_proj.weight if self.use_x0_ve else None
        ve_g = self.ve_gate if self.use_x0_ve else None
        use_prepack = not self.training

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _ink_block_ar_dispatch(
                normed_blocks, hidden_states, self.attn_res_query, self.eps, self.depth_heads
            )
            same_qkv = (messages is None)
            if same_qkv:
                q_in = k_in = v_in = ink_rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = ink_rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = ink_rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = ink_rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _INK_SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0_in, ve_w, ve_g, self.q_sconv, self.use_unit_sconv,
                same_qkv,
                self._w_qkvrs_bf16 if use_prepack else None,
                self._kv_sconv_packed if use_prepack else None,
                self._w_qrs_bf16 if use_prepack else None,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _ink_block_ar_dispatch(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps, self.depth_heads
                )
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = ink_rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = ink_rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = ink_rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _INK_FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0_in, ve_w, ve_g, self.q_sconv,
                self._w_qrs_bf16 if use_prepack else None,
            )

        attn_out = _ink_attn_dispatch(self, q, k, v, rel_states, sinks, meta)

        a_f32 = _INK_ATTN_POST(
            attn_out, v, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
            self.use_xsa, self.use_unit_sconv,
        )
        if self.is_block_boundary:
            normed_br = ink_unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _ink_block_ar_dispatch(mlp_blocks, residual, self.mlp_res_query, self.eps, self.depth_heads)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _INK_MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale, self.canon_d_gate, self.canon_d_up, self.use_unit_sconv,
            doc_start,
            self._w_gu_bf16 if use_prepack else None,
        )
        return (residual + m_f32).to(dtype), normed_br


class _ModuleGlobalsProxy:
    def __getattr__(self, name: str):
        return globals()[name]


_MOD_SELF = _ModuleGlobalsProxy()


class Inkling2Mini(nn.Module):
    def __init__(self, c=INKLING_CONFIG, init_weights: bool = False):
        super().__init__()
        self.c = dict(INKLING_CONFIG)
        self.c.update(c)
        assert self.c["loop_start"] >= 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        sconv = int(self.c["sconv_kernel_size"])
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.depth_heads = int(self.c.get("depth_heads", 1))
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_canon_emb", False)):
            self.canon_emb = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("canon_emb", None)
        if bool(self.c.get("use_smear", False)):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(self.c["layers"])])
        if bool(self.c.get("use_x0_gates", False)):
            x0_gi = float(self.c.get("x0_gate_init", 0.10))
            if x0_gi <= 0.0:
                x0_gi = min(0.25, 1.5 / max(1, int(self.c["layers"])))
            self._x0_gate_init = x0_gi
            self.x0_gates = nn.ParameterList([
                nn.Parameter(torch.full((D,), x0_gi, dtype=torch.float32)) for _ in range(self.c["layers"])
            ])
        else:
            self._x0_gate_init = 0.0
            self.x0_gates = None
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_hydra_out", False)):
            self.hydra_out = HydraOut234(
                hidden=D,
                dim=int(self.c.get("hydra_dim", 64)),
                primes=tuple(self.c.get("hydra_primes", (16381, 16369, 16363))),
                gate_init=float(self.c.get("hydra_gate_init", 0.25)),
                per_norm=bool(self.c.get("hydra_per_norm", True)),
            )
        else:
            self.hydra_out = None
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32), persistent=True)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        if init_weights:
            self.init_weights(int(self.c.get("init_seed", 0)))

    def mark_weights_dirty(self):
        pass

    def set_dropout(self, emb_p: float = 0.0, resid_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z / emb_div)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", False)) else z
        self.lm_head.weight.copy_(z_head / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.canon_emb is not None:
            self.canon_emb.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.head_bias.zero_()
        self.final_input_query.zero_()
        if self.x0_gates is not None:
            for xg in self.x0_gates:
                xg.fill_(self._x0_gate_init)
        if self.hydra_out is not None:
            self.hydra_out.init_weights(seed)
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            if blk.ve_gate is not None:
                blk.ve_gate.zero_()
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
            if blk.q_sconv is not None:
                blk.q_sconv.zero_()
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
            if blk.canon_d_up is not None:
                blk.canon_d_up.zero_()
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("attn_out_scale_init", 2.0)))
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_out_scale_init", 0.5)))

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes=None,
        neftune_eta: float = 0.0,
    ):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        doc_start._split_band_pack = {}
        if int(self.c.get("fourier_rel_near", 0)) <= 0 and _use_ink_triton_kernels(ids) and precompute_attn_bounds is not None:
            bounds_sl, bounds_fl = precompute_attn_bounds(
                doc_start, doc_end, n_toks, int(self.c["sliding_window_size"]), torch.is_grad_enabled()
            )
        else:
            bounds_sl = None
            bounds_fl = None

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and neftune_eta > 0.0 and n_toks > 0:
            scale_n = float(neftune_eta) / math.sqrt(float(x_emb.shape[-1]))
            x_emb = x_emb + torch.empty_like(x_emb).uniform_(-scale_n, scale_n)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = ink_rms_norm(x_emb, self.embed_norm, eps).to(torch.bfloat16)
        if self.smear_proj is not None and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() * self.smear_proj.float()).sum(dim=-1, keepdim=True)
                + self.smear_bias.float()
            )
            prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(hidden_states.dtype)
        if self.canon_emb is not None and n_toks > 0:
            hidden_states = unit_static_sconv(hidden_states, self.canon_emb, same1, same2, same3)
        x0_in = hidden_states
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, x0_in)
        normed_blocks: list = []

        mod_self = _MOD_SELF
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)
        use_split = bool(self.c.get("split_ckpt", True))

        if n_passes == 1:
            ckpt_every = max(1, int(self.c.get("ckpt_every", 1)))
            for li, blk in enumerate(self.layers):
                if use_ckpt and (li % ckpt_every == 0):
                    if use_split:
                        new_h, nbr = _inkling_ckpt.split_block(mod_self, blk, hidden_states, normed_blocks, None, meta)
                    else:
                        new_h, nbr = _torch_grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if self.x0_gates is not None:
                    new_h = (new_h.float() + self.x0_gates[li].float() * x0_in.float()).to(hidden_states.dtype)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if self.x0_gates is not None:
                    new_h = (new_h.float() + self.x0_gates[blk.layer_idx].float() * x0_in.float()).to(hidden_states.dtype)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    if use_split:
                        new_h, nbr = _inkling_ckpt.split_block(mod_self, blk, hidden_states, normed_blocks, None, meta)
                    else:
                        new_h, nbr = _torch_grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if self.x0_gates is not None:
                    new_h = (new_h.float() + self.x0_gates[blk.layer_idx].float() * x0_in.float()).to(hidden_states.dtype)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        if use_split:
                            new_h, nbr = _inkling_ckpt.split_block(mod_self, blk, hidden_states, normed_blocks, msgs_i, meta)
                        else:
                            new_h, nbr = _torch_grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                    if self.x0_gates is not None:
                        new_h = (new_h.float() + self.x0_gates[blk.layer_idx].float() * x0_in.float()).to(hidden_states.dtype)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if self.x0_gates is not None:
                    new_h = (new_h.float() + self.x0_gates[blk.layer_idx].float() * x0_in.float()).to(hidden_states.dtype)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_h = _ink_block_ar_dispatch(normed_blocks, hidden_states, self.final_input_query, eps, self.depth_heads)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        out = ink_rms_norm_f32(final_h, self.norm, eps).to(out_dt)
        if self.hydra_out is not None:
            out = out + self.hydra_out(ids, same1, same2, same3, out.dtype)
        return out


class _M:
    """Stateless pure-static causal scorer wrapper (supports both `MHGAU` and `Inkling2Mini`)."""

    def __init__(self, model, tok, device, context: int, num_passes=None):
        self.model, self.tok, self.device = model, tok, device
        self.arch = "inkling_2_mini" if isinstance(model, Inkling2Mini) else str(model.c.get("arch", "mhgau"))
        self.num_passes = num_passes
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.use_logit_softcap = bool(model.c.get("logit_softcap", False))
        self.inv_temp = float(model.c.get("inv_temp", 1.0))
        self._is_custom = isinstance(tok, CopyTikTok)
        if self.arch == "inkling_2_mini":
            self._rope = None
        else:
            r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
            self._rope = rope_tables(self.context, r_dim, model.c["rope_theta"], device)
        cfg_eot = int(model.c.get("eot_id", -1))
        if cfg_eot >= 0:
            self.eot_id = cfg_eot
        elif hasattr(tok, "token_to_id"):
            tid = tok.token_to_id("<|eot_id|>")
            self.eot_id = -1 if tid is None else int(tid)
        else:
            self.eot_id = -1
        self._w_t_cache = None
        self._w_t_ver = -1
        self._mm_fp32_out = None
        hb = getattr(model, "head_bias", None)
        self._head_bias = (
            hb.detach().to(device=device, dtype=torch.float32)
            if (hb is not None and hb.numel() > 0 and float(hb.detach().abs().max().item()) > 0.0)
            else None
        )

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        ver = int(W._version)
        if (
            self._w_t_cache is not None
            and self._w_t_cache.dtype == dtype
            and self._w_t_cache.device == W.device
            and self._w_t_ver == ver
        ):
            return self._w_t_cache
        if self.model.head_surface_rows is not None and self.model.head_surface_rows.numel() > 0:
            W_eff = LEX.compose_vocab(W, self.model.head_surface_rows)
        else:
            W_eff = W
        self._w_t_cache = W_eff.detach().to(dtype).t().contiguous()
        self._w_t_ver = ver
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
    def _hidden_for_ids(self, ids: torch.Tensor) -> torch.Tensor:
        if self.arch == "inkling_2_mini":
            cu, max_len = doc_boundaries(ids, eos_id=self.eos_id)
            return self.model.hidden(ids.reshape(-1), cu, max_len, num_passes=self.num_passes)
        cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        ids_flat = ids.reshape(-1)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
        return self.model.hidden(
            ids_flat, cos, sin, doc_keep, cu, max(1, ids.shape[1]),
            log_pos=log_pos, sink_local=sink_local,
        )

    @torch.no_grad()
    def _logits_chunk(self, h_chunk: torch.Tensor, out_chunk: torch.Tensor) -> None:
        W_t = self._get_head_t(h_chunk.dtype)
        if self._mm_fp32_out is None:
            if h_chunk.is_cuda and h_chunk.dtype == torch.bfloat16:
                try:
                    torch.mm(h_chunk[:1], W_t, out=out_chunk[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        if self._mm_fp32_out:
            torch.mm(h_chunk, W_t, out=out_chunk, out_dtype=torch.float32)
        else:
            out_chunk.copy_((h_chunk @ W_t).float())
        if self._head_bias is not None:
            out_chunk.add_(self._head_bias)
        if self.use_logit_softcap:
            apply_logit_softcap_(out_chunk)
        if abs(self.inv_temp - 1.0) > 1e-6:
            out_chunk.mul_(self.inv_temp)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        h = self._hidden_for_ids(ids)
        V = int(self.model.c["vocab"])
        out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            self._logits_chunk(h[i:j], out[i:j])
        return out.view(B, T, V)


class _EnsembleM:
    """Stateless pure-static K-member exact log-space Hybrid Linear + PoE scorer (supports cross-family ensembles)."""

    def __init__(
        self,
        members: list[_M],
        weights: list[float],
        inv_taus: list[float],
        tok,
        device,
        context: int,
        beta_geo: float = 0.0,
        alpha_poe: float = 1.0,
    ):
        assert len(members) >= 1 and len(members) == len(weights) == len(inv_taus)
        w_sum = sum(max(1e-8, float(w)) for w in weights)
        self.members = members
        self.weights = [max(1e-8, float(w)) / w_sum for w in weights]
        self.log_weights = [math.log(w) for w in self.weights]
        self.inv_taus = [float(t) for t in inv_taus]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.alpha_poe = min(max(float(alpha_poe), 0.5), 2.0)
        self.poe_weights = [self.alpha_poe * w for w in self.weights]
        self.tok = tok
        self.device = device
        self.context = int(context)
        self.bos_id = None
        self.eos_id = members[0].eos_id
        self._is_custom = isinstance(tok, CopyTikTok)
        self.vocab = int(members[0].model.c["vocab"])

    def tokenize(self, text: str):
        return self.members[0].tokenize(text)

    def token_offsets(self, text: str):
        return self.members[0].token_offsets(text)

    def detokenize(self, ids):
        return self.members[0].detokenize(ids)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, self.vocab), dtype=torch.float32, device=self.device)
        if len(self.members) == 1 and abs(self.inv_taus[0] - 1.0) < 1e-6:
            return self.members[0].logits(ids)
        hs = [m._hidden_for_ids(ids) for m in self.members]
        N = B * T
        chunk = 4096
        out = torch.empty((N, self.vocab), dtype=torch.float32, device=self.device)
        scratch = torch.empty((min(chunk, N), self.vocab), dtype=torch.float32, device=self.device)
        bg = self.beta_geo
        geo_buf = (
            torch.empty((min(chunk, N), self.vocab), dtype=torch.float32, device=self.device)
            if (1e-7 < bg < 1.0 - 1e-7 and len(self.members) > 1)
            else None
        )
        log_1m_bg = math.log(max(1e-12, 1.0 - bg)) if geo_buf is not None else 0.0
        log_bg = math.log(max(1e-12, bg)) if geo_buf is not None else 0.0
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            sz = j - i
            acc = out[i:j]
            m0 = self.members[0]
            m0._logits_chunk(hs[0][i:j], acc)
            if abs(self.inv_taus[0] - 1.0) > 1e-6:
                acc.mul_(self.inv_taus[0])
            acc.copy_(F.log_softmax(acc, dim=-1))
            sc = scratch[:sz]
            if len(self.members) == 1:
                continue
            if bg <= 1e-7:
                acc.add_(self.log_weights[0])
                for k in range(1, len(self.members)):
                    mk = self.members[k]
                    mk._logits_chunk(hs[k][i:j], sc)
                    if abs(self.inv_taus[k] - 1.0) > 1e-6:
                        sc.mul_(self.inv_taus[k])
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    sc.add_(self.log_weights[k])
                    torch.logaddexp(acc, sc, out=acc)
            elif bg >= 1.0 - 1e-7:
                acc.mul_(self.poe_weights[0])
                for k in range(1, len(self.members)):
                    mk = self.members[k]
                    mk._logits_chunk(hs[k][i:j], sc)
                    if abs(self.inv_taus[k] - 1.0) > 1e-6:
                        sc.mul_(self.inv_taus[k])
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    acc.add_(sc, alpha=self.poe_weights[k])
                acc.copy_(F.log_softmax(acc, dim=-1))
            else:
                gb = geo_buf[:sz]
                gb.copy_(acc).mul_(self.poe_weights[0])
                acc.add_(self.log_weights[0])
                for k in range(1, len(self.members)):
                    mk = self.members[k]
                    mk._logits_chunk(hs[k][i:j], sc)
                    if abs(self.inv_taus[k] - 1.0) > 1e-6:
                        sc.mul_(self.inv_taus[k])
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    gb.add_(sc, alpha=self.poe_weights[k])
                    sc.add_(self.log_weights[k])
                    torch.logaddexp(acc, sc, out=acc)
                gb.copy_(F.log_softmax(gb, dim=-1))
                acc.add_(log_1m_bg)
                gb.add_(log_bg)
                torch.logaddexp(acc, gb, out=acc)
        return out.view(B, T, self.vocab)


_INK_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def _prepack_inkling_eval_weights(m_net: Inkling2Mini) -> None:
    """Eval-only weight pre-packing for zero-overhead 5-way/3-way/2-way WGMMA GEMMs during 32K dev scoring."""
    with torch.no_grad():
        for blk in m_net.layers:
            dt = torch.bfloat16
            blk._w_qrs_bf16 = torch.cat(
                (blk.q_proj.weight, blk.sink_proj.weight, blk.rel_linear.weight), dim=0
            ).to(dt).contiguous()
            if blk.is_sliding:
                blk._w_qkvrs_bf16 = torch.cat(
                    (blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight,
                     blk.sink_proj.weight, blk.rel_linear.weight),
                    dim=0,
                ).to(dt).contiguous()
                blk._kv_sconv_packed = torch.cat((blk.k_sconv, blk.v_sconv), dim=-1).contiguous()
            else:
                blk._w_qkvrs_bf16 = None
                blk._kv_sconv_packed = None
            blk._w_gu_bf16 = torch.cat((blk.gate_proj.weight, blk.up_proj.weight), dim=0).to(dt).contiguous()


def _load_model_fast(m_cfg: dict, ckpt_path: str, device):
    """Zero-init meta-device loader (`assign=True`) dispatching `Inkling2Mini` and `MHGAU`."""
    dev = torch.device(device)
    is_ink = (str(m_cfg.get("arch", "mhgau")) == "inkling_2_mini")
    precast_bf16 = is_ink and ((dev.type == "cuda") or (os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"))
    with torch.device("meta"):
        m_net = Inkling2Mini(m_cfg, init_weights=False) if is_ink else MHGAU(m_cfg, init_weights=False)
    sd = torch.load(ckpt_path, map_location=dev)
    if "head_bias" not in sd:
        sd["head_bias"] = torch.zeros(int(m_cfg["vocab"]), dtype=torch.float32, device=dev)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            want_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_INK_BF16_PRECAST_SUFFIXES)) else torch.float32
            if v.device != dev or v.dtype != want_dt or not v.is_contiguous():
                sd[k] = v.to(device=dev, dtype=want_dt).contiguous()
    m_net.load_state_dict(sd, assign=True)
    if is_ink:
        _prepack_inkling_eval_weights(m_net)
    else:
        m_net._const_one = torch.ones(1, dtype=torch.float32, device=dev)
        m_net._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
        m_net._ws_dirty = True
    m_net.eval()
    return m_net


_load_mhgau_fast = _load_model_fast


def load(out_dir, device):
    custom_path = os.path.join(out_dir, "custom_tok.json")
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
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
        members, weights, inv_taus = [], [], []
        ctx = int(ens.get("context", cfg.get("model", {}).get("seq_len", 32768)))
        beta_geo = float(ens.get("beta_geo", 0.0))
        alpha_poe = float(ens.get("alpha_poe", 1.0))
        for spec in ens["members"]:
            m_cfg = spec["model"]
            m_net = _load_model_fast(m_cfg, os.path.join(out_dir, spec["path"]), device)
            members.append(_M(m_net, tok, device, ctx, num_passes=spec.get("eval_passes", None)))
            weights.append(float(spec.get("weight", 1.0)))
            inv_taus.append(float(spec.get("inv_tau", 1.0)))
        return _EnsembleM(members, weights, inv_taus, tok, device, ctx, beta_geo=beta_geo, alpha_poe=alpha_poe)

    model = _load_model_fast(cfg["model"], os.path.join(out_dir, "model.pt"), device)
    return _M(model, tok, device, cfg["model"]["seq_len"])
