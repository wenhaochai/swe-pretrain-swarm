"""Inkling 2 Mini (1-pass unlooped) + Fourier-FA3 + Block AttnRes + SublayerScale + Boundary8 LexMix
+ `IsoHomoCopyTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Bidirectional/Gutter-Transducer Conjugate Tables + DualSurface Pure-Static Causal Scoring.

Pure Inkling 2 Mini trunk (`Inkling2Mini` / `InklingBlock` from `inkling_trunk.py`),
strictly causal and strictly stateless across `logits` calls.
"""
import base64
import inspect
import json
import math
import os
import re
import sys as _sys

_MODEL_HERE = os.path.dirname(os.path.abspath(__file__))
if _MODEL_HERE and _MODEL_HERE not in _sys.path:
    _sys.path.insert(0, _MODEL_HERE)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inkling_trunk import Inkling2Mini, InklingBlock, CONFIG_INKLING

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
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.single_text = tuple(b.decode("utf-8", errors="replace") for b in pb)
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
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        if isinstance(ids, (list, tuple)):
            if not ids:
                return ""
            if len(ids) == 1:
                return self.single_text[int(ids[0])]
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
        with torch.inference_mode(False), torch.enable_grad():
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




def build_member_model(mcfg: dict, device: torch.device, state_dict=None) -> nn.Module:
    if state_dict is not None:
        with torch.device("meta"):
            m = Inkling2Mini(mcfg, init_weights=False)
        m.load_state_dict(state_dict, assign=True)
        m.eval()
        if device.type == "cuda" and hasattr(m, "precast_eval_bf16_"):
            m.precast_eval_bf16_()
        return m
    return Inkling2Mini(mcfg).to(device)


class _M:
    """Strictly causal, stateless pure-static wrapper for 1 or more `Inkling2Mini` trunks."""

    def __init__(
        self,
        model: nn.Module,
        tok,
        device: torch.device,
        context: int,
        extra_models=None,
        ens_weights=None,
        ens_temps=None,
        member_id_inv_tau=None,
        ens_id_inv_tau=None,
        ens_beta_geom: float = 0.0,
    ):
        self.models = [model] + (list(extra_models) if extra_models else [])
        self.model = self.models[0]
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.context = context
        self.eos_id = int(model.c["eos_id"])
        n_m = len(self.models)

        self.eot_ids = [int(m.c.get("eot_id", -1)) for m in self.models]

        if ens_weights is not None and len(ens_weights) == n_m:
            w_sum = sum(float(x) for x in ens_weights)
            self.ens_weights = [float(x) / max(1e-12, w_sum) for x in ens_weights]
        else:
            self.ens_weights = [1.0 / n_m] * n_m
        if ens_temps is not None and len(ens_temps) == n_m:
            self.ens_temps = [max(0.05, float(x)) for x in ens_temps]
        else:
            self.ens_temps = [1.0] * n_m

        self.member_id_inv_tau = [None] * n_m
        if member_id_inv_tau is not None:
            for idx_m in range(min(n_m, len(member_id_inv_tau))):
                t_m = member_id_inv_tau[idx_m]
                if t_m is not None:
                    self.member_id_inv_tau[idx_m] = torch.as_tensor(t_m, dtype=torch.float32, device=device).contiguous()
        self.ens_id_inv_tau = (
            torch.as_tensor(ens_id_inv_tau, dtype=torch.float32, device=device).contiguous()
            if ens_id_inv_tau is not None
            else None
        )
        self.ens_beta_geom = float(ens_beta_geom)

        self._is_custom = isinstance(tok, CopyTikTok)
        if self.eot_ids[0] >= 0:
            self.eot_id = self.eot_ids[0]
        elif hasattr(tok, "token_to_id"):
            tid = tok.token_to_id("<|eot_id|>")
            self.eot_id = -1 if tid is None else int(tid)
        else:
            self.eot_id = -1

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids) -> str:
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def _head_weight_t(self, m: nn.Module, dtype: torch.dtype) -> torch.Tensor:
        cache = getattr(m, "_cached_wt", None)
        if cache is None or cache.dtype != dtype or cache.device != m.lm_head.weight.device:
            h_rows = getattr(m, "head_surface_rows", None)
            if h_rows is not None and h_rows.numel() > 0:
                import lexical
                w = lexical.compose_vocab(m.lm_head.weight.detach(), h_rows.detach())
            else:
                w = m.lm_head.weight.detach()
            cache = w.to(dtype).t().contiguous()
            m._cached_wt = cache
        return cache

    def _member_hidden(self, m_idx: int, ids_2d: torch.Tensor) -> torch.Tensor:
        import inkling_trunk as IT
        m = self.models[m_idx]
        cu, mx = IT.inkling_doc_boundaries(ids_2d, eos_id=int(m.c.get("eos_id", EOS_ID)))
        return m.hidden(ids_2d.reshape(-1), cu, max(1, mx))

    @torch.no_grad()
    def _run_one_seq(self, m_idx: int, ids_1d: torch.Tensor) -> torch.Tensor:
        T = int(ids_1d.numel())
        m = self.models[m_idx]
        V = int(m.c["vocab"])
        if T == 0:
            return torch.empty((0, V), dtype=torch.float32, device=self.device)
        h = self._member_hidden(m_idx, ids_1d.unsqueeze(0))
        Wt = self._head_weight_t(m, h.dtype)
        hb = getattr(m, "head_bias", None)
        hb_f = hb.detach().float() if hb is not None else None
        out = torch.empty((T, V), dtype=torch.float32, device=self.device)
        for i in range(0, T, 4096):
            chunk_l = (h[i : i + 4096] @ Wt).float()
            if hb_f is not None:
                chunk_l.add_(hb_f)
            out[i : i + 4096] = chunk_l
        return out

    @torch.no_grad()
    def logits(self, input_ids) -> torch.Tensor:
        ids = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        B, T = ids.shape
        V = int(self.models[0].c["vocab"])
        N = B * T
        if N == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)

        n_m = len(self.models)
        ids_flat = ids.reshape(-1)

        if n_m == 1:
            m0 = self.models[0]
            h_flat = self._member_hidden(0, ids)
            Wt0 = self._head_weight_t(m0, h_flat.dtype)
            hb0 = getattr(m0, "head_bias", None)
            hb0_f = hb0.detach().float() if hb0 is not None else None
            inv_t0 = 1.0 / self.ens_temps[0]
            tau0 = self.member_id_inv_tau[0]
            out = torch.empty((N, V), dtype=torch.float32, device=self.device)
            for i in range(0, N, 4096):
                chunk_l = (h_flat[i : i + 4096] @ Wt0).float()
                if hb0_f is not None:
                    chunk_l.add_(hb0_f)
                if abs(inv_t0 - 1.0) > 1e-6:
                    chunk_l.mul_(inv_t0)
                if tau0 is not None:
                    chunk_l.mul_(tau0.index_select(0, ids_flat[i : i + 4096]).unsqueeze(-1))
                out[i : i + 4096] = chunk_l
            return out.view(B, T, V)

        # Batched pure-static multi-model log-probability mixture across [B, T]
        hs = []
        Ws = []
        HBs = []
        active_members = []
        for m_i, w_i in enumerate(self.ens_weights):
            if w_i <= 0.0:
                continue
            m = self.models[m_i]
            h_m = self._member_hidden(m_i, ids)
            hs.append(h_m)
            Ws.append(self._head_weight_t(m, h_m.dtype))
            hb_m = getattr(m, "head_bias", None)
            HBs.append(hb_m.detach().float() if hb_m is not None else None)
            active_members.append(
                (len(hs) - 1, float(w_i), math.log(w_i), 1.0 / self.ens_temps[m_i], self.member_id_inv_tau[m_i])
            )

        use_geom = self.ens_beta_geom > 0.0 and len(active_members) >= 2
        bg = self.ens_beta_geom
        tau_ens = self.ens_id_inv_tau
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        for i in range(0, N, 4096):
            ids_c = ids_flat[i : i + 4096]
            mix_lp = None
            geo_lp = None
            for k_idx, w_i, log_w, inv_t, tau_m in active_members:
                l_c = (hs[k_idx][i : i + 4096] @ Ws[k_idx]).float()
                if HBs[k_idx] is not None:
                    l_c.add_(HBs[k_idx])
                if abs(inv_t - 1.0) > 1e-6:
                    l_c.mul_(inv_t)
                if tau_m is not None:
                    l_c.mul_(tau_m.index_select(0, ids_c).unsqueeze(-1))
                lp_m = F.log_softmax(l_c, dim=-1)
                lp_c = lp_m + log_w
                mix_lp = lp_c if mix_lp is None else torch.logaddexp(mix_lp, lp_c)
                if use_geom:
                    g_c = lp_m * w_i
                    geo_lp = g_c if geo_lp is None else (geo_lp + g_c)
            if use_geom:
                mix_lp = F.log_softmax((1.0 - bg) * mix_lp + bg * geo_lp, dim=-1)
            if tau_ens is not None:
                mix_lp = mix_lp * tau_ens.index_select(0, ids_c).unsqueeze(-1)
            out[i : i + 4096] = mix_lp
        return out.view(B, T, V)


def load(out_dir: str, device=None) -> _M:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tok_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(tok_path):
        tok = CopyTikTok.load(tok_path)
    else:
        from tokenizers import Tokenizer
        resolved_tok = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(resolved_tok)

    ens_cfg = cfg.get("ensemble")
    if ens_cfg and len(ens_cfg.get("members", [])) >= 2:
        models = []
        for idx, mem in enumerate(ens_cfg["members"]):
            wf = mem.get("weights_file", f"model_{idx}.pt")
            sd = torch.load(os.path.join(out_dir, wf), map_location=device)
            m_i = build_member_model(mem["model"], device, state_dict=sd)
            models.append(m_i)
        ens_weights = ens_cfg.get("weights", [1.0 / len(models)] * len(models))
        ens_temps = ens_cfg.get("temps", [1.0] * len(models))
        ens_beta_geom = float(ens_cfg.get("beta_geom", 0.0))
        context = max(int(m.c["seq_len"]) for m in models)
    else:
        sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
        model = build_member_model(cfg["model"], device, state_dict=sd)
        models = [model]
        ens_weights = [1.0]
        ens_temps = [1.0]
        ens_beta_geom = 0.0
        context = int(cfg["model"]["seq_len"])

    member_id_inv_tau = None
    ens_id_inv_tau = None
    tau_file = cfg.get("id_inv_tau_file")
    if tau_file:
        tau_path = os.path.join(out_dir, tau_file)
        if os.path.isfile(tau_path):
            tau_blob = torch.load(tau_path, map_location=device)
            member_id_inv_tau = tau_blob.get("member_id_inv_tau")
            ens_id_inv_tau = tau_blob.get("ens_id_inv_tau")

    return _M(
        models[0],
        tok,
        device,
        context,
        extra_models=models[1:] if len(models) > 1 else None,
        ens_weights=ens_weights,
        ens_temps=ens_temps,
        member_id_inv_tau=member_id_inv_tau,
        ens_id_inv_tau=ens_id_inv_tau,
        ens_beta_geom=ens_beta_geom,
    )
