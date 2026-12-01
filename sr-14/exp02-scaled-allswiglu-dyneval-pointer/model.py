"""sr-14/exp02: 32K-Native Scaled 368.6M All-SwiGLU + CopyGAU + Zero-FLOP Causal Multi-Order Engram Memory
+ GPU NVRTC 2-to-1 Gutter-Contracting Transducer-PPM* + Mid-Trunk Copy-Lookahead + Fused SMEM Candidate Logit Mixer
+ 2-Head 8-Order SessionPointer + Out-of-Fold CorpusNGram + Post-Pointer Joint (W_down + lm_head) 3TS DynEval + RenderCopy.

Builds-on:
  - `sr-69/exp01-hybrid-1h@221e792d` (32K-native 16Kx16 -> 32Kx8 -> 32Kx16 schedule + 1-win/sess + 8K ctx warmup)
  - `sr-45/scaled-pointer-stack@c63d73f` (2-head SessionPointer + CorpusNGram + RenderCopy residual bonus)
"""
import base64
import inspect
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cuda_kernels as CK
import triton_kernels as TK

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
    "<root>/marin_store_big/nanotb_public/dev/tokenizer/tokenizer.json",
    "<root>/marin_store_big/nanotb/tokenizer/tokenizer.json",
    "<root>/marin_store_big/synth_analysis/<private>/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    layers=16,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    mlp_inter=2304,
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
    use_engram=True,
    engram_buckets=65536,
    engram_dim=192,
    engram_layer=1,
    use_ppm_copy=True,
    lookahead_layer=7,
    cand_mixer_dim=128,
    use_bos_align=True,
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
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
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


def build_escape_forward_lut(tok, vocab_size: int):
    """Builds `(canon_lut [V] int32, esc_lut [V] int32, is_gutter_lut [V] uint8, gutter_nl_lut [V] int32)`
    for Causal Engram + 2-to-1 Gutter-Contracting Transducer-PPM* Suffix Matcher.
    Covers raw -> single-escaped, single-escaped -> double-escaped (`python -c \"...\"`), `cat -n` gutter -> `\\n`,
    and causal 2-to-1 `(gutter, indent) -> canon(\\n + indent)` contraction across multi-line `cat -n` outputs.
    """
    _, _, canon64, _ = build_transducer_conjugate_tables(tok, vocab_size)
    canon_i32 = canon64.astype(np.int32, copy=True)
    esc_i32 = np.full(vocab_size, -1, dtype=np.int32)
    is_gutter_u8 = np.zeros(vocab_size, dtype=np.uint8)
    gutter_nl_i32 = np.full(vocab_size, -1, dtype=np.int32)
    if not isinstance(tok, CopyTikTok):
        return canon_i32, esc_i32, is_gutter_u8, gutter_nl_i32
    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks
    for b_seq, tid in mr.items():
        ti = int(tid)
        if ti < 0 or ti >= vocab_size or ti in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != ti and dst not in specials_set:
                esc_i32[ti] = int(dst)
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            is_gutter_u8[ti] = 1
        elif b_seq[0] in (32, 9):
            nl_tid = mr.get(b"\n" + b_seq, -1)
            if 0 <= nl_tid < vocab_size and nl_tid not in specials_set:
                gutter_nl_i32[ti] = int(canon_i32[nl_tid])
            else:
                esc_nl_tid = mr.get(b"\\n" + rfc8259_escape_bytes(b_seq), -1)
                if 0 <= esc_nl_tid < vocab_size and esc_nl_tid not in specials_set:
                    gutter_nl_i32[ti] = int(canon_i32[esc_nl_tid])
    return canon_i32, esc_i32, is_gutter_u8, gutter_nl_i32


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


class CausalEngramMemory(nn.Module):
    """Zero-Matmul-FLOP Causal Multi-Order N-Gram Hash Memory (4 heads: Raw/Canonical 2-gram & 3-gram).
    Strictly `doc_keep`-masked across `<eos>` / window starts (`causal_max_diff == 0.0`).
    """

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        self.B_eng = int(c.get("engram_buckets", 32768))
        self.d_eng = int(c.get("engram_dim", 192))
        self.eps = float(c.get("eps", 1e-5))
        assert (self.B_eng & (self.B_eng - 1)) == 0, "engram_buckets must be a power of 2"
        self.mask = self.B_eng - 1
        self.table = nn.Embedding(4 * self.B_eng, self.d_eng)
        self.gate_proj = nn.Linear(D, 4, bias=True)
        self.out_proj = nn.Linear(4 * self.d_eng, D, bias=False)
        self.out_ln = nn.Parameter(torch.ones(D))
        self.scale = nn.Parameter(torch.full((1,), 0.15))

    def forward(self, x: torch.Tensor, x0: torch.Tensor, ids_flat: torch.Tensor, dk_flat: torch.Tensor, canon_lut: torch.Tensor):
        N = x.shape[0]
        if N == 0:
            return x
        dt = x.dtype
        V = canon_lut.shape[0]
        t0 = ids_flat.clamp(0, V - 1)
        has_p1 = dk_flat
        idx_m1 = torch.arange(N, device=x.device, dtype=torch.long) - 1
        t1 = torch.where(has_p1, t0.index_select(0, idx_m1.clamp(min=0)), torch.zeros_like(t0))

        dk_prev = torch.zeros_like(has_p1)
        if N > 1:
            dk_prev[1:] = has_p1[:-1]
        has_p2 = has_p1 & dk_prev
        idx_m2 = idx_m1 - 1
        t2 = torch.where(has_p2, t0.index_select(0, idx_m2.clamp(min=0)), torch.zeros_like(t0))

        c0 = canon_lut.index_select(0, t0).long()
        c1 = torch.where(has_p1, canon_lut.index_select(0, t1).long(), torch.zeros_like(c0))
        c2 = torch.where(has_p2, canon_lut.index_select(0, t2).long(), torch.zeros_like(c0))

        B = self.B_eng
        msk = self.mask
        h0 = ((t0 * 1000003) ^ (t1 * 1610612741)) & msk
        h1 = B + (((c0 * 1315423911) ^ (c1 * 805306457)) & msk)
        h2 = (2 * B) + (((t0 * 2654435761) ^ (t1 * 402653189) ^ (t2 * 201326611)) & msk)
        h3 = (3 * B) + (((c0 * 2246822519) ^ (c1 * 3266489917) ^ (c2 * 668265263)) & msk)
        idx4 = torch.stack([h0, h1, h2, h3], dim=-1)

        e4 = F.embedding(idx4, self.table.weight).to(dt)
        g4 = torch.sigmoid(F.linear(x0, self.gate_proj.weight.to(dt), self.gate_proj.bias.to(dt)))
        m2 = has_p1.to(dt).unsqueeze(-1)
        m3 = has_p2.to(dt).unsqueeze(-1)
        g_eff = g4 * torch.cat([m2, m2, m3, m3], dim=-1)
        e_cat = (e4 * g_eff.unsqueeze(-1)).reshape(N, 4 * self.d_eng)
        u_eng = F.linear(e_cat, self.out_proj.weight.to(dt))
        norm_u = TK.fused_rms_norm(u_eng, self.out_ln, self.eps) if TK._use_triton(u_eng) else rms_norm(u_eng, self.out_ln, self.eps)
        return x + norm_u * self.scale.to(dt)


class MidTrunkCopyLookahead(nn.Module):
    """Mid-Trunk Draft-Verify-Edit Copy-Lookahead injected after Global Layer `L//2 - 1`.
    Proposes normalized detached embeddings of top Transducer-PPM* continuations `(raw0, esc0, raw1)`
    so upper global/local layers compare draft copies against `<think>` edit instructions.
    """

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        self.D = D
        self.eps = float(c.get("eps", 1e-5))
        self.in_ln = nn.Parameter(torch.ones(D))
        self.w_gate = nn.Linear(D + 19, 3, bias=True)
        self.out_proj = nn.Linear(D, D, bias=False)
        self.out_ln = nn.Parameter(torch.ones(D))
        self.scale = nn.Parameter(torch.full((1,), 0.15))

    def forward(self, x: torch.Tensor, embed_weight: torch.Tensor, cand_ids: torch.Tensor, cand_feats: torch.Tensor):
        N, D = x.shape
        if N == 0 or cand_ids is None or cand_feats is None:
            return x
        dt = x.dtype
        V = embed_weight.shape[0]
        emb_det = embed_weight.detach()

        c_r0 = cand_ids[:, 0].long()
        c_e0_raw = cand_ids[:, 2].long()
        c_e0 = torch.where(c_e0_raw >= 0, c_e0_raw, c_r0)
        c_r1 = cand_ids[:, 3].long()

        v0 = ((c_r0 >= 0) & (c_r0 < V)).to(dt).unsqueeze(-1)
        v1 = ((c_r1 >= 0) & (c_r1 < V)).to(dt).unsqueeze(-1)

        e_r0 = F.rms_norm(F.embedding(c_r0.clamp(0, V - 1), emb_det).float(), (D,), eps=self.eps).to(dt) * v0
        e_e0 = F.rms_norm(F.embedding(c_e0.clamp(0, V - 1), emb_det).float(), (D,), eps=self.eps).to(dt) * v0
        e_r1 = F.rms_norm(F.embedding(c_r1.clamp(0, V - 1), emb_det).float(), (D,), eps=self.eps).to(dt) * v1

        h_norm = TK.fused_rms_norm(x, self.in_ln, self.eps) if TK._use_triton(x) else rms_norm(x, self.in_ln, self.eps)
        ag0 = (h_norm * e_r0).mean(dim=-1, keepdim=True)
        ag1 = (h_norm * e_e0).mean(dim=-1, keepdim=True)
        ag2 = (h_norm * e_r1).mean(dim=-1, keepdim=True)
        g_in = torch.cat([h_norm, cand_feats.to(dt), ag0, ag1, ag2], dim=-1)
        gates = torch.sigmoid(F.linear(g_in, self.w_gate.weight.to(dt), self.w_gate.bias.to(dt)))

        e_mix = gates[:, 0:1] * e_r0 + gates[:, 1:2] * e_e0 + gates[:, 2:3] * e_r1
        u_lh = F.linear(e_mix, self.out_proj.weight.to(dt))
        norm_u = TK.fused_rms_norm(u_lh, self.out_ln, self.eps) if TK._use_triton(u_lh) else rms_norm(u_lh, self.out_ln, self.eps)
        return x + (norm_u * v0) * self.scale.to(dt)


class CandidateLogitMixer(nn.Module):
    """Contextual PAQ Log-Odds Candidate Copy-Synthesis Head (`[h_final, cand_feats] -> cand_delta [N, 6]`).
    Zero-initialized output layer guarantees exact identity (`cand_delta == 0.0`) at step 0.
    """

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        m_dim = int(c.get("cand_mixer_dim", 128))
        self.fc1 = nn.Linear(D + 16, m_dim, bias=True)
        self.fc2 = nn.Linear(m_dim, 6, bias=True)

    def forward(self, h_final: torch.Tensor, cand_ids: torch.Tensor, cand_feats: torch.Tensor):
        N = h_final.shape[0]
        if N == 0 or cand_ids is None or cand_feats is None:
            return None
        dt = h_final.dtype
        inp = torch.cat([h_final, cand_feats.to(dt)], dim=-1)
        hid = F.silu(F.linear(inp, self.fc1.weight.to(dt), self.fc1.bias.to(dt)).float())
        raw = F.linear(hid, self.fc2.weight.float(), self.fc2.bias.float())
        bounded = 20.0 * torch.tanh(raw * 0.05)
        vmask = (cand_ids >= 0)
        return torch.where(vmask, bounded, torch.zeros_like(bounded))


class MHGAULayer(nn.Module):
    """Hybrid CopyGAU + SwiGLU block: CopyGAU (`ParHolo-PPM*`, `AtomBridge`, `LexMix-V`, `IsoCTW`) + SwiGLU synthesis."""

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

        self.dff = int(c.get("mlp_inter", 0))
        self.use_mlp = self.dff > 0
        if self.use_mlp:
            self.pre_mlp_layernorm = nn.Parameter(torch.ones(D))
            self.w_gate = nn.Linear(D, self.dff, bias=False)
            self.w_up = nn.Linear(D, self.dff, bias=False)
            self.w_down = nn.Linear(self.dff, D, bias=False)
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("pre_mlp_layernorm", None)
            self.w_gate = None
            self.w_up = None
            self.w_down = None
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
        x = _POST(
            x, u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.use_mlp:
            h_m = rms_norm(x, self.pre_mlp_layernorm, self.eps)
            m_out = TK.fused_swiglu_mlp(
                h_m, None, self.w_gate.weight, self.w_up.weight, None, self.w_down.weight, False
            )
            x = x + rms_norm(m_out, self.post_mlp_layernorm, self.eps)
        return x


class MHGAU(nn.Module):
    """32K-Native Hybrid CopyGAU + SwiGLU + CausalEngram + MidTrunkCopyLookahead + CandidateLogitMixer."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.engram_layer = int(c.get("engram_layer", 1))
        self.engram = CausalEngramMemory(c) if bool(c.get("use_engram", False)) else None
        self.use_ppm_copy = bool(c.get("use_ppm_copy", False))
        self.lookahead_layer = int(c.get("lookahead_layer", max(0, c["layers"] // 2 - 1)))
        self.lookahead = MidTrunkCopyLookahead(c) if self.use_ppm_copy else None
        self.cand_mixer = CandidateLogitMixer(c) if self.use_ppm_copy else None
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("canon_lut", torch.arange(V, dtype=torch.int32), persistent=True)
        self.register_buffer("esc_lut", torch.full((V,), -1, dtype=torch.int32), persistent=True)
        self.register_buffer("is_gutter_lut", torch.zeros(V, dtype=torch.uint8), persistent=True)
        self.register_buffer("gutter_nl_lut", torch.full((V,), -1, dtype=torch.int32), persistent=True)
        self.register_buffer("_one_buf", torch.ones((1,), dtype=torch.float32), persistent=False)
        self.register_buffer("_zero_buf", torch.zeros((1,), dtype=torch.float32), persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    @torch.no_grad()
    def set_transducer_luts(self, canon_np: np.ndarray, esc_np: np.ndarray, is_gutter_np: np.ndarray = None, gutter_nl_np: np.ndarray = None):
        V = self.c["vocab"]
        dev = self.canon_lut.device
        self.canon_lut.copy_(torch.from_numpy(canon_np[:V].astype(np.int32, copy=False)).to(dev))
        self.esc_lut.copy_(torch.from_numpy(esc_np[:V].astype(np.int32, copy=False)).to(dev))
        if is_gutter_np is not None:
            self.is_gutter_lut.copy_(torch.from_numpy(is_gutter_np[:V].astype(np.uint8, copy=False)).to(dev))
        if gutter_nl_np is not None:
            self.gutter_nl_lut.copy_(torch.from_numpy(gutter_nl_np[:V].astype(np.int32, copy=False)).to(dev))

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
                dff = self.layers[0].dff
                dev = self.embed.weight.device
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "w_uvqk": [torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_o": [torch.empty((D, EU), dtype=torch.bfloat16, device=dev) for _ in range(L)],
                    "w_gu": [torch.empty((2 * dff, D), dtype=torch.bfloat16, device=dev) for _ in range(L)] if dff > 0 else None,
                    "w_down": [torch.empty((D, dff), dtype=torch.bfloat16, device=dev) for _ in range(L)] if dff > 0 else None,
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
                if blk.use_mlp:
                    dff = blk.dff
                    ws["w_gu"][i][:dff].copy_(blk.w_gate.weight)
                    ws["w_gu"][i][dff:].copy_(blk.w_up.weight)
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
            blk.post_gau_layernorm.fill_(1.0)
            if blk.use_mlp:
                blk.pre_mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(1.0)
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        if self.engram is not None:
            self.engram.table.weight.copy_(tn(self.engram.table.weight.shape) * 0.02)
            self.engram.gate_proj.weight.copy_(tn(self.engram.gate_proj.weight.shape) / math.sqrt(D))
            self.engram.gate_proj.bias.fill_(-1.0)
            self.engram.out_proj.weight.copy_(
                tn(self.engram.out_proj.weight.shape) / math.sqrt(self.engram.out_proj.weight.shape[1])
            )
            self.engram.out_ln.fill_(1.0)
            self.engram.scale.fill_(0.15)
        if self.lookahead is not None:
            self.lookahead.in_ln.fill_(1.0)
            self.lookahead.w_gate.weight.copy_(
                tn(self.lookahead.w_gate.weight.shape) / math.sqrt(self.lookahead.w_gate.weight.shape[1])
            )
            self.lookahead.w_gate.bias.fill_(-1.5)
            self.lookahead.out_proj.weight.copy_(tn(self.lookahead.out_proj.weight.shape) / math.sqrt(D))
            self.lookahead.out_ln.fill_(1.0)
            self.lookahead.scale.fill_(0.15)
        if self.cand_mixer is not None:
            self.cand_mixer.fc1.weight.copy_(
                tn(self.cand_mixer.fc1.weight.shape) / math.sqrt(self.cand_mixer.fc1.weight.shape[1])
            )
            self.cand_mixer.fc1.bias.zero_()
            self.cand_mixer.fc2.weight.zero_()
            self.cand_mixer.fc2.bias.zero_()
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
        cand_ids=None, cand_feats=None,
        return_pre_final_mlp: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

        L = len(self.layers)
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
                    if blk.use_mlp:
                        W_uvqk_l, W_o_l, W_gu_l, W_dn_l = lv
                    else:
                        W_uvqk_l, W_o_l = lv
                        W_gu_l = W_dn_l = None
                else:
                    W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                    W_gu_l = ws["w_gu"][i] if blk.use_mlp else None
                    W_dn_l = ws["w_down"][i] if blk.use_mlp else None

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

                if blk.use_mlp:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._one_buf, self._zero_buf, None,
                        blk.pre_mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if return_pre_final_mlp and i == L - 1:
                        dt_m = h_mlp.dtype
                        wg = blk.w_gate.weight.to(dt_m)
                        wu = blk.w_up.weight.to(dt_m)
                        wd = blk.w_down.weight.to(dt_m)
                        z_mlp = F.silu(h_mlp @ wg.t()) * (h_mlp @ wu.t())
                        m_out = z_mlp @ wd.t()
                        x = TK.fused_rms_norm_add(x_mid, m_out, blk.post_mlp_layernorm, blk.eps)
                        if self.engram is not None and i == self.engram_layer:
                            x = self.engram(x, x0, ids_flat, dk_flat, self.canon_lut)
                        if self.lookahead is not None and i == self.lookahead_layer and cand_ids is not None:
                            x = self.lookahead(x, self.embed.weight, cand_ids, cand_feats)
                        return TK.fused_rms_norm(x, self.norm, self.c["eps"]), x_mid, z_mlp
                    m_out = TK.fused_swiglu_mlp(
                        h_mlp, W_gu_l,
                        None if direct_leaf else blk.w_gate.weight,
                        None if direct_leaf else blk.w_up.weight,
                        W_dn_l,
                        None if direct_leaf else blk.w_down.weight,
                        direct_leaf,
                    )
                    x = TK.fused_rms_norm_add(x_mid, m_out, blk.post_mlp_layernorm, blk.eps)
                    if self.engram is not None and i == self.engram_layer:
                        x = self.engram(x, x0, ids_flat, dk_flat, self.canon_lut)
                    if self.lookahead is not None and i == self.lookahead_layer and cand_ids is not None:
                        x = self.lookahead(x, self.embed.weight, cand_ids, cand_feats)
                    if i < n_enc:
                        skips.append(x)
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        sk_next = skips.pop() if (nxt.use_skip and skips) else None
                        h = TK.fused_gg_res_mix_norm(
                            x, x0, sk_next,
                            nxt.resid_scale, nxt.x0_scale,
                            nxt.skip_scale if sk_next is not None else None,
                            nxt.input_layernorm, nxt.eps,
                        )
                    else:
                        return TK.fused_rms_norm(x, self.norm, self.c["eps"])
                elif i < L - 1 and not (self.engram is not None and i == self.engram_layer) and not (self.lookahead is not None and i == self.lookahead_layer):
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
                else:
                    x, _ = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._one_buf, self._zero_buf, None,
                        blk.post_gau_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, direct_leaf, blk.eps,
                    )
                    if self.engram is not None and i == self.engram_layer:
                        x = self.engram(x, x0, ids_flat, dk_flat, self.canon_lut)
                    if self.lookahead is not None and i == self.lookahead_layer and cand_ids is not None:
                        x = self.lookahead(x, self.embed.weight, cand_ids, cand_feats)
                    if i < n_enc:
                        skips.append(x)
                    if i < L - 1:
                        nxt = self.layers[i + 1]
                        sk_next = skips.pop() if (nxt.use_skip and skips) else None
                        h = TK.fused_gg_res_mix_norm(
                            x, x0, sk_next,
                            nxt.resid_scale, nxt.x0_scale,
                            nxt.skip_scale if sk_next is not None else None,
                            nxt.input_layernorm, nxt.eps,
                        )
                    else:
                        h_fin = TK.fused_rms_norm(x, self.norm, self.c["eps"])
                        return (h_fin, None, None) if return_pre_final_mlp else h_fin

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if return_pre_final_mlp and i == L - 1 and blk.use_mlp:
                u, v, q, k = _PRE(
                    x, x0, sk,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                    blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_ve.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                    blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                x_mid = _POST(
                    x, u, av, v, blk.diag_beta, blk.w_o.weight,
                    blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                )
                h_m = rms_norm(x_mid, blk.pre_mlp_layernorm, blk.eps)
                dt_m = h_m.dtype
                z_mlp = F.silu(h_m @ blk.w_gate.weight.to(dt_m).t()) * (h_m @ blk.w_up.weight.to(dt_m).t())
                m_out = z_mlp @ blk.w_down.weight.to(dt_m).t()
                x = x_mid + rms_norm(m_out, blk.post_mlp_layernorm, blk.eps)
                if self.engram is not None and i == self.engram_layer:
                    x = self.engram(x, x0, ids_flat, dk_flat, self.canon_lut)
                if self.lookahead is not None and i == self.lookahead_layer and cand_ids is not None:
                    x = self.lookahead(x, self.embed.weight, cand_ids, cand_feats)
                return rms_norm(x, self.norm, self.c["eps"]), x_mid, z_mlp
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if self.engram is not None and i == self.engram_layer:
                x = self.engram(x, x0, ids_flat, dk_flat, self.canon_lut)
            if self.lookahead is not None and i == self.lookahead_layer and cand_ids is not None:
                x = self.lookahead(x, self.embed.weight, cand_ids, cand_feats)
            if i < n_enc:
                skips.append(x)
        h_fin = rms_norm(x, self.norm, self.c["eps"])
        return (h_fin, None, None) if return_pre_final_mlp else h_fin

    def forward_backbone(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
        return_pre_final_mlp: bool = False,
    ):
        if self.use_ppm_copy:
            cand_ids, cand_feats = CK.compute_causal_transducer_ppm(
                ids_flat, cu_seqlens,
                self.canon_lut, self.esc_lut, self.is_gutter_lut, self.gutter_nl_lut,
                int(self.c["vocab"]),
            )
        else:
            cand_ids = cand_feats = None
        if return_pre_final_mlp:
            h_final, x_mid, z_mlp = self.hidden(
                ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=bf16_layer_views, w_ve_all_leaf=w_ve_all_leaf,
                cand_ids=cand_ids, cand_feats=cand_feats,
                return_pre_final_mlp=True,
            )
            cand_delta = self.cand_mixer(h_final, cand_ids, cand_feats) if (self.cand_mixer is not None and cand_ids is not None) else None
            return h_final, x_mid, z_mlp, cand_ids, cand_feats, cand_delta
        h_final = self.hidden(
            ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
            log_pos=log_pos, sink_local=sink_local,
            bf16_layer_views=bf16_layer_views, w_ve_all_leaf=w_ve_all_leaf,
            cand_ids=cand_ids, cand_feats=cand_feats,
        )
        cand_delta = self.cand_mixer(h_final, cand_ids, cand_feats) if (self.cand_mixer is not None and cand_ids is not None) else None
        return h_final, cand_ids, cand_delta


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


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    """Precomputes token-byte metadata for the strictly causal left-to-right prefix turn scanner."""
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    pb = [b""] * vocab_size
    specials_set = set()
    if isinstance(tok, CopyTikTok):
        pb = list(tok.pb[:vocab_size])
        specials_set = set(tok.special_tokens.values())
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
    else:
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
        for tid in range(vocab_size):
            s = tok.id_to_token(tid)
            if s is not None:
                pb[tid] = s.encode("utf-8", errors="ignore")
    if bos_id is not None and 0 <= int(bos_id) < vocab_size:
        specials_set.add(int(bos_id))
    if eos_id is not None and 0 <= int(eos_id) < vocab_size:
        specials_set.add(int(eos_id))
    if eh_id is not None:
        specials_set.add(int(eh_id))
    if eot_id is not None:
        specials_set.add(int(eot_id))

    for tid in range(vocab_size):
        if tid in specials_set:
            has_lt_gt[tid] = True
            continue
        b = pb[tid]
        if not b:
            continue
        if b"<" in b or b">" in b:
            has_lt_gt[tid] = True
        for ch in b:
            if (65 <= ch <= 90) or (97 <= ch <= 122) or ch == 95:
                is_ident[tid] = True
                break
    return {
        "pb": pb,
        "is_ident": is_ident,
        "has_lt_gt": has_lt_gt,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }



def compute_causal_role_and_reset(
    ids_list,
    role_tbl: dict,
    w_think_ident: float = 0.12,
    w_tool_ident: float = 0.90,
    w_tool_other: float = 0.50,
):
    """Pure left-to-right causal finite-state scanner (`0` lookahead).
    Returns `(w, reset_on_tgt)`:
      - `w[i]` (`float32`): adaptation weight when `ids_list[i]` is predicted as target; depends ONLY on `ids_list[:i+1]`.
      - `reset_on_tgt[i]` (`bool`): True when `ids_list[i]` is `<eos>` / `<bos>`, resetting fast-weight traces across
        packed document boundaries (`causal_max_diff == 0.0` across multi-doc inputs).
    Separates `system` (`0.0`, freezing boilerplate drift) from `tool` / `<tool_response>` (`0.90`/`0.50`, capturing
    verbatim `str_replace` `old_str` copy sources) and freezes `<think>` (`0.12`/`0.0`), while remaining template-agnostic
    if `--mode final` uses ChatML or raw XML tags without `<|start_header_id|>`.
    """
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0
    sub = 0
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        b0 = pb[prev_id]
        tag_win = 10
        tail = b0[-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            prev_id = tid
            continue

        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            if has_lt_gt[tid]:
                tag_win = 10
            else:
                tag_win = max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"<|start_header_id|>assistant<|end_header_id|>") or tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>user<|end_header_id|>") or tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"<|start_header_id|>system<|end_header_id|>") or tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                chk_len = len(b_tok) + 16
                recent = tail[-chk_len:]
                if b"<|im_start|>system" in recent:
                    role = 3
                    sub = 0
                elif b"<|im_start|>assistant" in recent:
                    role = 1
                    sub = 0
                elif b"<|im_start|>user" in recent:
                    role = 2
                    sub = 0
                elif b"<|im_start|>tool" in recent:
                    role = 4
                    sub = 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0
                    is_ctrl = True

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = 1.0
        elif sub == 1:
            w[i] = w_think_ident if ident else 0.0
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = 0.65 if ident else 0.20
        elif role == 2:
            w[i] = 0.75 if ident else 0.30
        else:
            w[i] = 0.65 if ident else 0.25
        prev_id = tid
    return w, reset_on_tgt


def compute_causal_target_weights(ids_list, role_tbl: dict, w_ctx_ident: float = 0.25) -> np.ndarray:
    w, _ = compute_causal_role_and_reset(ids_list, role_tbl)
    return w


def _damped_hyperball_step(W_cur, W0, pn_ref, g, lr: float, decay: float, gn_floor: float = 0.04):
    """Contractive Hyperball geodesic step anchored to prior `W0` with soft-damped gradient norm."""
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Pure-CPU O(T/chunk) precomputation of per-chunk `<eos>` reset offsets and `<think>`/`system` activity gates.
    Eliminates ALL GPU->CPU `.item()` syncs inside the dynamic-eval chunk loop while preserving exact causality:
    chunk `[a, b)` (`b < T`) inspects ONLY `w_np[a+1 : b+1]` and `reset_np[a+1 : b+1]` (`max_idx == b`).
    """
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1:b + 1]
        has_rst = bool(r_sl.any())
        if has_rst:
            rst_pos = int(np.flatnonzero(r_sl)[-1]) + 1
        else:
            rst_pos = 0
        w_sl = w_np[a + 1 + rst_pos:b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
    return sched


def _add_cand_logits_inplace(logits_2d: torch.Tensor, cand_ids: torch.Tensor = None, cand_delta: torch.Tensor = None):
    if cand_ids is None or cand_delta is None:
        return logits_2d
    valid_c = (cand_ids >= 0) & (cand_ids < logits_2d.shape[1])
    safe_ids = torch.where(valid_c, cand_ids, 0).to(torch.long)
    safe_del = torch.where(valid_c, cand_delta.float(), torch.zeros_like(cand_delta, dtype=torch.float32))
    logits_2d.scatter_add_(1, safe_ids, safe_del)
    return logits_2d


def _gemm_chunk_aligned(x: torch.Tensor, w: torch.Tensor, chunk: int) -> torch.Tensor:
    """Row-padded GEMM `x @ w.t()` ensuring partial tail chunks `0 < m < chunk` dispatch the
    exact same SM90 WGMMA / cuBLAS kernel as full `chunk`-row tiles (`causal_max_diff == 0.0`).
    """
    m = x.shape[0]
    if m == 0:
        return x.new_empty((0, w.shape[0]))
    rem = m % chunk
    if rem == 0:
        return x @ w.t()
    x_pad = F.pad(x, (0, 0, 0, chunk - rem))
    return (x_pad @ w.t())[:m]


def _eval_cand_mixer_aligned(
    cand_mixer: nn.Module,
    h_c: torch.Tensor,
    cand_ids_c: torch.Tensor,
    cand_feats_c: torch.Tensor,
    chunk: int,
):
    if cand_mixer is None or cand_ids_c is None or cand_feats_c is None:
        return None
    m = h_c.shape[0]
    if m == 0:
        return None
    rem = m % chunk
    if rem == 0:
        return cand_mixer(h_c, cand_ids_c, cand_feats_c)
    pad_n = chunk - rem
    h_p = F.pad(h_c, (0, 0, 0, pad_n))
    ids_p = F.pad(cand_ids_c, (0, 0, 0, pad_n), value=-1)
    fts_p = F.pad(cand_feats_c, (0, 0, 0, pad_n))
    return cand_mixer(h_p, ids_p, fts_p)[:m]


def dyn_logits_from_h_static(
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    cand_ids: torch.Tensor = None,
    cand_delta: torch.Tensor = None,
    x_mid: torch.Tensor = None,
    z_mlp: torch.Tensor = None,
    W_dn0: torch.Tensor = None,
    post_mlp_ln: torch.Tensor = None,
    final_norm: torch.Tensor = None,
    norm_eps: float = 1e-6,
    cand_feats: torch.Tensor = None,
    cand_mixer: nn.Module = None,
    return_h: bool = False,
):
    """Zero-autograd, zero-GPU-sync, zero-KV-staleness chunked causal dynamic evaluation:
      - Adapts 3-timescale spherical `lm_head` (`eta_ultra`, `eta_fast`, `eta_slow`) AND optionally
        post-attention final-layer `SwiGLU.w_down` (`eta_mlp > 0`), updating both strictly AFTER
        emitting `out[a:b]` and `h_out[a:b]` from `ids_1d[a+1 : b+1]` (`max_idx == b`).
      - Uses `_gemm_chunk_aligned` so partial chunks `m < chunk` dispatch identical SM90 WGMMA tiles.
      - Never mutates `model` parameters.
    """
    T, D = h_static.shape
    dt = h_static.dtype
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return (out, h_static) if return_h else out

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(64, int(dyn_cfg.get("chunk", 128)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    use_mlp = (
        (head_mode == "sph_multits")
        and (eta_mlp > 0.0)
        and (x_mid is not None)
        and (z_mlp is not None)
        and (W_dn0 is not None)
        and (post_mlp_ln is not None)
        and (final_norm is not None)
    )
    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s + (eta_mlp if use_mlp else 0.0)) > 0.0)
    active_frob = (head_mode == "frob") and (lr_head > 0.0)

    if not active_sph and not active_frob:
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            j = min(T, i + 4096)
            sl = _gemm_chunk_aligned(h_static[i:j], W_dt, chunk).float()
            if cand_ids is not None and cand_delta is not None:
                _add_cand_logits_inplace(sl, cand_ids[i:j], cand_delta[i:j])
            out[i:j] = sl
        return (out, h_static) if return_h else out

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    if active_frob:
        decay = float(dyn_cfg.get("decay", 0.05))
        min_w_denom = float(dyn_cfg.get("min_w_denom", 8.0))
        Wh = Wh0.clone()
        pn_Wh = torch.linalg.matrix_norm(Wh0, keepdim=True).clamp(min=1e-8)
        frob_fsh = (head_fisher * 2.236068).clamp(0.40, 2.00) if head_fisher is not None else None
        for a, b, has_rst, rst_pos, _, do_upd in sched:
            m = b - a
            Wh_dt = Wh.to(dt)
            h_c = h_static[a:b]
            logits_c = _gemm_chunk_aligned(h_c, Wh_dt, chunk).float()
            if cand_ids is not None and cand_delta is not None:
                _add_cand_logits_inplace(logits_c, cand_ids[a:b], cand_delta[a:b])
            out[a:b] = logits_c
            if b < T:
                if has_rst:
                    Wh.copy_(Wh0)
                if do_upd:
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_sum = wc.sum().clamp(min=min_w_denom)
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl.mul_((wc / w_sum)[:, None])
                    g_Wh = torch.mm(dl.to(dt).t(), h_c).float()
                    if frob_fsh is not None:
                        g_Wh.mul_(frob_fsh[:, None])
                    Wh = _damped_hyperball_step(Wh, Wh0, pn_Wh, g_Wh, lr_head, decay)
        return (out, h_static) if return_h else out

    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = Wh0 / r0_head
    W_cur = Wh0.clone()

    use_u = eta_u > 0.0
    use_f = eta_f > 0.0
    use_s = eta_s > 0.0
    use_head_upd = use_u or use_f or use_s
    delta_u = torch.zeros_like(Wh0) if use_u else None
    delta_f = torch.zeros_like(Wh0) if use_f else None
    delta_s = torch.zeros_like(Wh0) if use_s else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    if use_mlp:
        dec_mlp = float(dyn_cfg.get("dec_mlp", 0.06))
        max_rel_tan_mlp = float(dyn_cfg.get("max_rel_tan_mlp", 0.06))
        step_clip_mlp = float(dyn_cfg.get("step_clip_mlp", 0.08))
        M_ff = int(W_dn0.shape[1])
        inv_M = 1.0 / float(M_ff)
        sat_scale_dn = 0.5 * float(M_ff)
        r0_dn = torch.linalg.vector_norm(W_dn0, dim=-1, keepdim=True).clamp(min=1e-10)
        w0_dn_unit = W_dn0 / r0_dn
        W_dn_cur = W_dn0.clone()
        delta_dn = torch.zeros_like(W_dn0)
        acc_g2_dn = torch.zeros(D, dtype=torch.float32, device=dev)
        post_ln_f = post_mlp_ln.detach().float()
        fin_ln_f = final_norm.detach().float()
        h_out = torch.empty_like(h_static) if return_h else None
    else:
        W_dn_cur = delta_dn = acc_g2_dn = post_ln_f = fin_ln_f = None
        h_out = h_static if return_h else None

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        if use_mlp:
            z_c = z_mlp[a:b]
            xm_f = x_mid[a:b].float()
            m_f = _gemm_chunk_aligned(z_c, W_dn_cur.to(dt), chunk).float()
            r_m = torch.rsqrt(m_f.square().mean(dim=-1, keepdim=True) + norm_eps)
            x_fin = xm_f + (m_f * r_m) * post_ln_f
            r_f = torch.rsqrt(x_fin.square().mean(dim=-1, keepdim=True) + norm_eps)
            h_c = ((x_fin * r_f) * fin_ln_f).to(dt)
            if h_out is not None:
                h_out[a:b] = h_c
            if cand_mixer is not None and cand_ids is not None and cand_feats is not None:
                c_del_c = _eval_cand_mixer_aligned(cand_mixer, h_c, cand_ids[a:b], cand_feats[a:b], chunk)
            else:
                c_del_c = cand_delta[a:b] if cand_delta is not None else None
        else:
            h_c = h_static[a:b]
            c_del_c = cand_delta[a:b] if cand_delta is not None else None

        W_cur_dt = W_cur.to(dt)
        logits_c = _gemm_chunk_aligned(h_c, W_cur_dt, chunk).float()
        if cand_ids is not None and c_del_c is not None:
            _add_cand_logits_inplace(logits_c, cand_ids[a:b], c_del_c)
        out[a:b] = logits_c
        if b >= T:
            break

        if has_rst:
            if delta_u is not None:
                delta_u.zero_()
            if delta_f is not None:
                delta_f.zero_()
            if delta_s is not None:
                delta_s.zero_()
            acc_g2.zero_()
            if use_mlp:
                delta_dn.zero_()
                acc_g2_dn.zero_()
            if not do_upd:
                W_cur.copy_(Wh0)
                if use_mlp:
                    W_dn_cur.copy_(W_dn0)
                continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1:b + 1]
        wc = w_tgt[a + 1:b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0

        inv_m = 1.0 / float(max(1, m))
        probs_c = torch.softmax(logits_c, dim=-1)
        if abs(gamma_neg - 1.0) > 1e-6:
            probs_c.mul_(gamma_neg)
        if use_conj:
            ct_c = bij_lut.index_select(0, tgt_c)
            has_c = ct_c >= 0
            tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
            conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
            dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
        else:
            dl = probs_c
            dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        dl.mul_((wc * inv_m)[:, None])
        dl_dt = dl.to(dt)

        if use_mlp:
            # Exact analytical backward through `W_cur_dt` -> `final_norm` -> `post_mlp_ln` -> `W_down`
            dh = torch.mm(dl_dt, W_cur_dt).float()
            u_f = dh * fin_ln_f
            dx_fin = r_f * (u_f - (r_f * r_f) * x_fin * (u_f * x_fin).mean(dim=-1, keepdim=True))
            u_m = dx_fin * post_ln_f
            dm_f = r_m * (u_m - (r_m * r_m) * m_f * (u_m * m_f).mean(dim=-1, keepdim=True))
            g_dn_raw = torch.mm(dm_f.to(dt).t(), z_c).float()
            z_rms = z_c.float().square().mean().sqrt().clamp(min=1e-6)
            g_dn = g_dn_raw / z_rms
            acc_g2_dn.add_(g_dn.square().sum(dim=-1), alpha=inv_M)
            row_pre_dn = torch.rsqrt(1.0 + sat_scale_dn * acc_g2_dn)
            u_dn = (g_dn * row_pre_dn[:, None]) * r0_dn
            u_dn_perp = u_dn - (u_dn * w0_dn_unit).sum(dim=-1, keepdim=True) * w0_dn_unit
            u_dn_norm = torch.linalg.vector_norm(u_dn_perp, dim=-1, keepdim=True)
            u_dn_perp.mul_(torch.clamp((step_clip_mlp * r0_dn) / u_dn_norm.clamp(min=1e-12), max=1.0))
            delta_dn.mul_(max(0.0, 1.0 - dec_mlp * eff_gate)).add_(u_dn_perp, alpha=-eta_mlp)
            delta_dn.sub_((delta_dn * w0_dn_unit).sum(dim=-1, keepdim=True) * w0_dn_unit)
            d_dn_norm = torch.linalg.vector_norm(delta_dn, dim=-1, keepdim=True)
            delta_dn.mul_(torch.clamp((max_rel_tan_mlp * r0_dn) / d_dn_norm.clamp(min=1e-12), max=1.0))
            W_dn_new = W_dn0 + delta_dn
            W_dn_cur = W_dn_new * (r0_dn / torch.linalg.vector_norm(W_dn_new, dim=-1, keepdim=True).clamp(min=1e-10))

        if use_head_upd:
            g_raw = torch.mm(dl_dt.t(), h_c).float()
            h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
            g = g_raw / h_rms

            acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
            row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
            u = (g * row_pre[:, None]) * r0_step

            u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
            u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
            u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

            delta_tot = None
            if delta_u is not None:
                delta_u.mul_(max(0.0, 1.0 - dec_u * eff_gate)).add_(u_perp, alpha=-eta_u)
                delta_tot = delta_u.clone()
            if delta_f is not None:
                delta_f.mul_(max(0.0, 1.0 - dec_f * eff_gate)).add_(u_perp, alpha=-eta_f)
                delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
            if delta_s is not None:
                delta_s.mul_(max(0.0, 1.0 - dec_s * eff_gate)).add_(u_perp, alpha=-eta_s)
                delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

            delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
            d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
            delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
            W_new = Wh0 + delta_tot
            W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return (out, h_out) if return_h else out


import rendercopy as RC
from pointer import SessionPointer, call_positions


class _M:
    """Spec §8.2 model wrapper supporting IsoHomoCopyTikTok + Causal Transducer-PPM*
    + Zero-Staleness Joint DynEval + 2-Head SessionPointer + CorpusNGram + RenderCopy + BOS Align.
    """

    def __init__(self, model: MHGAU, tok, device, context: int, dyn_cfg=None, head_fisher=None):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = int(model.c.get("bos_id", BOS_ID)) if bool(model.c.get("use_bos_align", False)) else None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.pointer = None
        self.corpus_ngram = None
        self.bonus = None
        if self.dyn_cfg.get("bonus"):
            self.bonus = RC.Bonus().to(device).eval()
            self.bonus.load_state_dict({k: torch.as_tensor(v, device=device) for k, v in self.dyn_cfg["bonus"].items()})
        self.tc_enter = tok.token_to_id("<tool_call>") if self._is_custom else None
        self.tc_leave = tok.token_to_id("</tool_call>") if self._is_custom else None
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None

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

    def _apply_post_experts_row(self, ids_r_1d: torch.Tensor, h_r: torch.Tensor, out_r: torch.Tensor, ids_r_list=None):
        if self.pointer is not None and self.tc_enter is not None and self.tc_leave is not None:
            all_ix = call_positions(ids_r_1d, self.tc_enter, self.tc_leave, self.eot_id)
            if all_ix.numel() > 0:
                state = self.pointer.prepare(ids_r_1d, h_r, corpus_ngram=self.corpus_ngram)
                for ix in all_ix.split(128):
                    n = ix.numel()
                    if n:
                        ix_pad = F.pad(ix, (0, 128 - n))
                        lm = out_r[ix_pad]
                        m = self.pointer(ids_r_1d, h_r, ix_pad, lm, state, corpus_ngram=self.corpus_ngram)
                        out_r[ix[:n]] = m[:n]
        if self.bonus is not None and self._is_custom:
            seq_list = ids_r_list if ids_r_list is not None else ids_r_1d.detach().cpu().tolist()
            RC.apply_bonus(seq_list, self.tok, out_r, self.bonus)

    @torch.no_grad()
    def logits(self, ids):
        orig_ids = ids
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        if T == 0:
            return torch.empty((B, 0, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)

        eta_mlp = float(self.dyn_cfg.get("eta_mlp", 0.0))
        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + eta_mlp
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = bool(self.dyn_cfg.get("enabled", False)) and (eta_sum > 0.0)
        if not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h, cand_ids, cand_delta = self.model.forward_backbone(
                ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local
            )
            W = self.model.lm_head.weight.to(h.dtype)
            N = B * T
            out = torch.empty(N, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, N, 4096):
                j = min(N, i + 4096)
                sl = (h[i:j] @ W.t()).float()
                if cand_ids is not None and cand_delta is not None:
                    _add_cand_logits_inplace(sl, cand_ids[i:j], cand_delta[i:j])
                out[i:j] = sl
            if (self.pointer is not None and self.tc_enter is not None and self.tc_leave is not None) or (
                self.bonus is not None and self._is_custom
            ):
                ids_cpu_b = (orig_ids if not orig_ids.is_cuda else orig_ids.cpu()) if (self.bonus is not None and self._is_custom) else None
                for r in range(B):
                    r_list = ids_cpu_b[r].tolist() if ids_cpu_b is not None else None
                    self._apply_post_experts_row(
                        ids[r], h[r * T : (r + 1) * T], out[r * T : (r + 1) * T], ids_r_list=r_list
                    )
            return out.view(B, T, -1)

        ids_cpu = orig_ids if not orig_ids.is_cuda else orig_ids.cpu()
        V = self.model.lm_head.weight.shape[0]
        Wh0 = self.model.lm_head.weight.detach().float()
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        last_idx = len(self.model.layers) - 1
        last_blk = self.model.layers[last_idx]
        use_mlp_dyn = (
            (eta_mlp > 0.0)
            and last_blk.use_mlp
            and (last_idx != self.model.engram_layer)
            and (last_idx != self.model.lookahead_layer)
        )
        W_dn0 = last_blk.w_down.weight.detach().float() if use_mlp_dyn else None
        post_ln = last_blk.post_mlp_layernorm if use_mlp_dyn else None
        fin_ln = self.model.norm if use_mlp_dyn else None
        norm_eps = float(self.model.c["eps"])
        need_h = self.pointer is not None and self.tc_enter is not None and self.tc_leave is not None

        outs = []
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            cos_r = self._rope[0].index_select(0, pos_r)
            sin_r = self._rope[1].index_select(0, pos_r)
            ids_r_1d = ids_r_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
            if use_mlp_dyn:
                h_static, x_mid_r, z_mlp_r, c_ids_r, c_fts_r, c_del_r = self.model.forward_backbone(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_pre_final_mlp=True,
                )
            else:
                h_static, c_ids_r, c_del_r = self.model.forward_backbone(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                )
                x_mid_r = z_mlp_r = c_fts_r = None
            r_list = ids_cpu[r].tolist()
            w_np, reset_np = compute_causal_role_and_reset(
                r_list, self._role_tbl, w_think_ident=w_think_ident
            )
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            dyn_res = dyn_logits_from_h_static(
                Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg,
                bij_lut=self._bij_lut, cand_ids=c_ids_r, cand_delta=c_del_r,
                x_mid=x_mid_r, z_mlp=z_mlp_r, W_dn0=W_dn0,
                post_mlp_ln=post_ln, final_norm=fin_ln, norm_eps=norm_eps,
                cand_feats=c_fts_r, cand_mixer=self.model.cand_mixer,
                return_h=need_h,
            )
            if need_h:
                out_r, h_r = dyn_res
            else:
                out_r, h_r = dyn_res, h_static
            self._apply_post_experts_row(ids_r_1d, h_r, out_r, ids_r_list=r_list)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None
    runner = _M(model, tok, device, cfg["model"]["seq_len"], dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if os.path.isfile(ptr_path):
        sd_ptr = torch.load(ptr_path, map_location=device)
        nl_k = int(sd_ptr["nl_key_buf"].item()) if "nl_key_buf" in sd_ptr else 0
        runner.pointer = SessionPointer(
            model.c["hidden"],
            sd_ptr["canon"],
            sd_ptr["emissions"],
            sd_ptr.get("is_gutter"),
            sd_ptr.get("gutter_nl"),
            nl_k,
        ).to(device)
        runner.pointer.load_state_dict(sd_ptr)
        runner.pointer.eval()
    ng_path = os.path.join(out_dir, "corpus_ngram.pt")
    if os.path.isfile(ng_path):
        from corpus_ngram import CorpusNGram

        sd_ng = torch.load(ng_path, map_location=device)
        ng_mod = CorpusNGram(
            int(tok.bos_id) if isinstance(tok, CopyTikTok) else BOS_ID,
            int(tok.eos_id) if isinstance(tok, CopyTikTok) else EOS_ID,
        ).to(device)
        ng_mod.load_state_dict(sd_ng)
        ng_mod.eval()
        runner.corpus_ngram = ng_mod
    return runner
