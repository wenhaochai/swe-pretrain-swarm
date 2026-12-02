"""Pure-Static Hopper SM90 Hybrid `CED-CSA2` Causal Encoder-Decoder + Copy-GAU + SwiGLU (`MHGAU`).

Group A (`sr-14/exp05-ced-csa2-hybrid-900s`, New Trunks / Hybrid Attention):
  - Builds on `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`, `0.15143` in `834.9 s`)
    + `DeepSeek-V4.1-Flash` (`CED` Causal Encoder-Decoder + `CSA2` 2:1 Compressed Global Memory).
  - Eliminates the 5-layer `32K` global blind spot across Decoder SWA layers (`L6..L10`) by compressing
    Encoder exit (`L5` post-full-32K SwiGLU `x_enc` + `x0` surface bridge) 2:1 within each document into
    4 Quarter-Aligned GQA KV heads (`KV_ced = 4`: Quarter 0 unshifted semantic, Quarters 1..3 pre-pool
    1-hop `doc_keep` induction + `AtomBridge` + `LexMix-V` + decoupled softmax pair-pooling + `pair0`
    RoPE & recency) and fusing local SWA + global compressed KV in exact online-softmax Hopper FA3
    (`_FA3DualCSA2Fn`) with per-head learnable log-prior `ced_logit`.
  - Pure-static causal trunk (`test_time_adaptation = false`, strictly causal within-window &
    100% stateless across windows, 0.000 s inference post-processing overhead).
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

import lexical as LEX
from short_decode import decode as _short_decode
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
    use_attn_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    use_ced_csa2=True,
    ced_kv_heads=4,
    ced_layers=(6, 8, 10),
    ced_logit_init=-1.5,
    window_schedule=(1024, 2048, 4096, 8192, 2048, -1),
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}
_FA3_DUAL_CAPS = {}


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


def resolve_tokenizer_path(*extra_candidates) -> str:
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
        p_json = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p_json):
            return p_json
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


def build_comp2_plan(cu, N: int, max_seqlen: int):
    """Per-document causal 2:1 pair compression plan (`DeepSeek-V4.1-Flash` §3.4.3).
    Each document is compressed independently; trailing odd tokens & L=1 docs never leak across boundaries.
    Pure vectorized tensor ops with zero host-device syncs.
    """
    if N <= 0:
        z = torch.zeros(0, device=cu.device, dtype=torch.int64)
        zb = torch.zeros(0, device=cu.device, dtype=torch.bool)
        return z, z, z, zb, torch.zeros(1, device=cu.device, dtype=torch.int32), 1
    pos = torch.arange(N, device=cu.device, dtype=torch.int64)
    doc_id = torch.searchsorted(cu[1:].long(), pos, right=True)
    doc_start = cu[doc_id].long()
    doc_end = cu[doc_id + 1].long()
    off = pos - doc_start
    pair0 = pos[((off & 1) == 0) & (pos + 1 < doc_end)]
    q0_idx = pair0 + 1
    has_q1 = (pair0 + 2) < doc_end.index_select(0, pair0)
    q1_safe = torch.where(has_q1, pair0 + 2, q0_idx)
    m_doc = (cu[1:] - cu[:-1]) // 2
    m_pos = m_doc[m_doc > 0]
    cu_comp = F.pad(m_pos.cumsum(0), (1, 0)).to(torch.int32)
    return pair0, q0_idx, q1_safe, has_q1, cu_comp, max(1, int(max_seqlen) // 2)


def _sdpa_dual_csa2_fallback(q, k_loc, v_loc, k_comp, v_comp, beta, cu_seqlens, comp2_plan, window: int):
    """Exact FP32 reference joint softmax over local SWA `(k_loc, v_loc)` + 2:1 compressed global `(k_comp, v_comp)`
    with per-head log-prior `beta` (`[H]`). Supports arbitrary GQA ratios, L=1 docs, odd docs, and M=0.
    """
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    M = k_comp.shape[0]
    if M == 0:
        return _sdpa_varlen_fallback(q, k_loc, v_loc, cu_seqlens, window)
    KV_loc = k_loc.shape[1]
    KV_c = k_comp.shape[1]
    G_loc = H // KV_loc
    G_c = H // KV_c
    scale = hd ** -0.5
    bf = beta.float().view(1, H, 1)
    cu = cu_seqlens.tolist()
    outs = []
    m_off = 0
    for d in range(len(cu) - 1):
        a, b = cu[d], cu[d + 1]
        L = b - a
        if L == 0:
            continue
        m_d = L // 2
        qi = q[a:b].float()
        kl = k_loc[a:b].float()
        vl = v_loc[a:b].float()
        if G_loc > 1:
            kl = kl.repeat_interleave(G_loc, dim=1)
            vl = vl.repeat_interleave(G_loc, dim=1)
        idx = torch.arange(L, device=q.device)
        m_loc = idx[None, :] <= idx[:, None]
        if window >= 0 and window < L:
            m_loc = m_loc & ((idx[:, None] - idx[None, :]) <= window)
        s_loc = torch.einsum("qhd,khd->qhk", qi, kl) * scale
        s_loc = s_loc.masked_fill(~m_loc[:, None, :], float("-inf"))
        if m_d == 0:
            p_loc = torch.softmax(s_loc, dim=-1)
            yi = torch.einsum("qhk,khd->qhd", p_loc, vl)
        else:
            kc = k_comp[m_off : m_off + m_d].float()
            vc = v_comp[m_off : m_off + m_d].float()
            m_off += m_d
            if G_c > 1:
                kc = kc.repeat_interleave(G_c, dim=1)
                vc = vc.repeat_interleave(G_c, dim=1)
            pair_end = 2 * torch.arange(m_d, device=q.device) + 1
            m_glb = pair_end[None, :] <= idx[:, None]
            s_glb = torch.einsum("qhd,mhd->qhm", qi, kc) * scale + bf
            s_glb = s_glb.masked_fill(~m_glb[:, None, :], float("-inf"))
            s_all = torch.cat([s_loc, s_glb], dim=-1)
            p_all = torch.softmax(s_all, dim=-1)
            yi = (
                torch.einsum("qhk,khd->qhd", p_all[:, :, :L], vl)
                + torch.einsum("qhm,mhd->qhd", p_all[:, :, L:], vc)
            )
        outs.append(yi.to(q.dtype))
    return torch.cat(outs, dim=0)


class _FA3DualCSA2Fn(torch.autograd.Function):
    """Exact Hopper SM90 FlashAttention-3 Dual-Path Online-Softmax Attention (`CED-CSA2`):
    fuses local SWA `(k_loc, v_loc)` (`KV_loc = H`) with 2:1 compressed Encoder global memory `(k_comp, v_comp)`
    (`KV_c` Quarter-Aligned GQA) under per-head learnable log-prior `beta` (`[H]`).
    """

    @staticmethod
    def forward(
        ctx, q, k_loc, v_loc, k_comp, v_comp, beta,
        cu, max_seqlen: int, q0_idx, q1_safe, has_q1, cu_comp, max_comp: int,
        window: int, scale: float,
    ):
        fa3, _, _ = get_fa3_caps(q.shape[1], k_loc.shape[1], q.shape[2])
        iface = fa3.flash_attn_interface
        H, hd = q.shape[1], q.shape[2]
        KV_c = k_comp.shape[1]
        G_c = H // KV_c
        M = k_comp.shape[0]
        wl = int(window) if window > 0 else -1
        out_a, lse_a, _, _ = iface._flash_attn_forward(
            q, k_loc, v_loc, None, None, None, None, cu, cu, None, None, None, max_seqlen, max_seqlen,
            None, None, None, None, None, None, None, None, None, scale,
            causal=True, window_size_left=wl, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )
        bf = beta.float()
        if M == 0:
            lse_tot = lse_a.contiguous()
            out = out_a.contiguous()
            q_pair = q.new_empty((0, 2 * H, hd))
            out_p = q.new_empty((0, 2 * H, hd))
            lse_p = lse_a.new_empty((2 * H, 0))
        else:
            q0 = q.index_select(0, q0_idx).view(M, KV_c, G_c, hd)
            q1 = q.index_select(0, q1_safe).view(M, KV_c, G_c, hd)
            q_pair = torch.cat([q0, q1], dim=2).reshape(M, 2 * H, hd).contiguous()
            out_p, lse_p, _, _ = iface._flash_attn_forward(
                q_pair, k_comp, v_comp, None, None, None, None, cu_comp, cu_comp, None, None, None,
                max_comp, max_comp, None, None, None, None, None, None, None, None, None, scale,
                causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=None, sm_margin=0,
            )
            out_pv = out_p.view(M, KV_c, 2, G_c, hd)
            lse_pv = lse_p.view(KV_c, 2, G_c, M)
            lse_b = torch.full_like(lse_a, float("-inf"))
            out_b = torch.zeros_like(out_a, dtype=torch.float32)
            lse_b.index_copy_(1, q0_idx, lse_pv[:, 0, :, :].reshape(H, M))
            out_b.index_copy_(0, q0_idx, out_pv[:, :, 0, :, :].reshape(M, H, hd).float())
            q1_val = q1_safe[has_q1]
            if q1_val.numel() > 0:
                lse_b.index_copy_(1, q1_val, lse_pv[:, 1, :, has_q1].reshape(H, -1))
                out_b.index_copy_(0, q1_val, out_pv[has_q1, :, 1, :, :].reshape(-1, H, hd).float())
            lse_b_sh = lse_b + bf[:, None]
            lse_tot = torch.logaddexp(lse_a, lse_b_sh).contiguous()
            w_a = torch.exp(lse_a - lse_tot).transpose(0, 1).unsqueeze(-1)
            w_b = torch.exp(lse_b_sh - lse_tot).transpose(0, 1).unsqueeze(-1)
            out = (out_a.float() * w_a + out_b * w_b).to(q.dtype).contiguous()
        ctx.save_for_backward(
            q, k_loc, v_loc, k_comp, v_comp, q_pair, out_p, lse_p, out, lse_tot,
            beta, cu, q0_idx, q1_safe, has_q1, cu_comp,
        )
        ctx.max_seqlen = max_seqlen
        ctx.max_comp = max_comp
        ctx.wl = wl
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        (
            q, k_loc, v_loc, k_comp, v_comp, q_pair, out_p, lse_p, out, lse_tot,
            beta, cu, q0_idx, q1_safe, has_q1, cu_comp,
        ) = ctx.saved_tensors
        fa3, _, _ = get_fa3_caps(q.shape[1], k_loc.shape[1], q.shape[2])
        iface = fa3.flash_attn_interface
        H, hd = q.shape[1], q.shape[2]
        KV_c = k_comp.shape[1]
        G_c = H // KV_c
        M = k_comp.shape[0]
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk_loc = torch.empty_like(k_loc)
        dv_loc = torch.empty_like(v_loc)
        iface._flash_attn_backward(
            dout, q, k_loc, v_loc, out, lse_tot, cu, cu, None, None, ctx.max_seqlen, ctx.max_seqlen,
            dq, dk_loc, dv_loc, ctx.scale, True, ctx.wl, 0, 0.0, False, 0,
        )
        if M == 0:
            dk_comp = torch.zeros_like(k_comp)
            dv_comp = torch.zeros_like(v_comp)
            dbeta = torch.zeros_like(beta)
        else:
            bf = beta.float()
            lse_for_b = (lse_tot - bf[:, None]).contiguous()
            dout_0 = dout.index_select(0, q0_idx)
            out_0 = out.index_select(0, q0_idx)
            lse_0 = lse_for_b.index_select(1, q0_idx).view(KV_c, G_c, M)

            dout_1 = dout.index_select(0, q1_safe)
            out_1 = out.index_select(0, q1_safe)
            lse_1 = lse_for_b.index_select(1, q1_safe)
            lse_pv = lse_p.view(KV_c, 2, G_c, M)
            out_pv = out_p.view(M, KV_c, 2, G_c, hd)
            inv_m = ~has_q1
            if inv_m.any():
                dout_1 = dout_1.masked_fill(inv_m[:, None, None], 0.0)
                out_1 = out_1.masked_fill(inv_m[:, None, None], 0.0)
                lse_p1 = lse_pv[:, 1, :, :].reshape(H, M)
                lse_1 = torch.where(inv_m[None, :], lse_p1, lse_1)

            dout_p = torch.cat(
                [dout_0.view(M, KV_c, G_c, hd), dout_1.view(M, KV_c, G_c, hd)], dim=2
            ).reshape(M, 2 * H, hd).contiguous()
            out_pb = torch.cat(
                [out_0.view(M, KV_c, G_c, hd), out_1.view(M, KV_c, G_c, hd)], dim=2
            ).reshape(M, 2 * H, hd).contiguous()
            lse_pb = torch.cat(
                [lse_0.unsqueeze(1), lse_1.view(KV_c, 1, G_c, M)], dim=1
            ).reshape(2 * H, M).contiguous()

            dq_p = torch.empty_like(q_pair)
            dk_comp = torch.empty_like(k_comp)
            dv_comp = torch.empty_like(v_comp)
            iface._flash_attn_backward(
                dout_p, q_pair, k_comp, v_comp, out_pb, lse_pb, cu_comp, cu_comp, None, None,
                ctx.max_comp, ctx.max_comp, dq_p, dk_comp, dv_comp, ctx.scale, True, -1, 0, 0.0, False, 0,
            )
            dq_pv = dq_p.view(M, KV_c, 2, G_c, hd)
            dq.index_add_(0, q0_idx, dq_pv[:, :, 0, :, :].reshape(M, H, hd))
            q1_val = q1_safe[has_q1]
            if q1_val.numel() > 0:
                dq.index_add_(0, q1_val, dq_pv[has_q1, :, 1, :, :].reshape(-1, H, hd))

            lse_p0 = lse_pv[:, 0, :, :].reshape(H, M)
            out_p0 = out_pv[:, :, 0, :, :].reshape(M, H, hd).float()
            w0 = torch.exp(lse_p0 + bf[:, None] - lse_tot.index_select(1, q0_idx)).transpose(0, 1)
            db = (w0 * (dout_0.float() * (out_p0 - out_0.float())).sum(dim=-1)).sum(dim=0)
            if q1_val.numel() > 0:
                lse_p1v = lse_pv[:, 1, :, has_q1].reshape(H, -1)
                out_p1v = out_pv[has_q1, :, 1, :, :].reshape(-1, H, hd).float()
                dout_1v = dout.index_select(0, q1_val).float()
                out_1v = out.index_select(0, q1_val).float()
                w1 = torch.exp(lse_p1v + bf[:, None] - lse_tot.index_select(1, q1_val)).transpose(0, 1)
                db = db + (w1 * (dout_1v * (out_p1v - out_1v)).sum(dim=-1)).sum(dim=0)
            dbeta = db.to(beta.dtype)
        return dq, dk_loc, dv_loc, dk_comp, dv_comp, dbeta, None, None, None, None, None, None, None, None, None


def get_fa3_dual_caps(H: int = 16, KV_loc: int = 16, KV_c: int = 4, hd: int = 64):
    key = (H, KV_loc, KV_c, hd)
    if key in _FA3_DUAL_CAPS:
        return _FA3_DUAL_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_DUAL_CAPS[key] = False
        return False
    fa3, glob_ok, win_ok = get_fa3_caps(H, KV_loc, hd)
    if fa3 is None or not (glob_ok and win_ok) or not hasattr(fa3, "flash_attn_interface"):
        _FA3_DUAL_CAPS[key] = False
        return False
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            cu = torch.tensor([0, 19, 20, 64], device=dev, dtype=torch.int32)
            plan = build_comp2_plan(cu, 64, 44)
            M_p = int(plan[0].numel())
            q1 = torch.randn(64, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kl1 = torch.randn(64, KV_loc, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vl1 = torch.randn(64, KV_loc, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kc1 = torch.randn(M_p, KV_c, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vc1 = torch.randn(M_p, KV_c, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            b1 = torch.linspace(-1.5, 0.5, steps=H, device=dev, dtype=torch.float32, requires_grad=True)
            g_out = torch.randn(64, H, hd, device=dev, dtype=torch.bfloat16)

            o_fa3 = _FA3DualCSA2Fn.apply(
                q1, kl1, vl1, kc1, vc1, b1, cu, 44,
                plan[1], plan[2], plan[3], plan[4], plan[5], 8, hd ** -0.5,
            )
            grads_fa3 = torch.autograd.grad(o_fa3, (q1, kl1, vl1, kc1, vc1, b1), grad_outputs=g_out)

            q2 = q1.detach().clone().requires_grad_(True)
            kl2 = kl1.detach().clone().requires_grad_(True)
            vl2 = vl1.detach().clone().requires_grad_(True)
            kc2 = kc1.detach().clone().requires_grad_(True)
            vc2 = vc1.detach().clone().requires_grad_(True)
            b2 = b1.detach().clone().requires_grad_(True)
            o_ref = _sdpa_dual_csa2_fallback(q2, kl2, vl2, kc2, vc2, b2, cu, plan, 8)
            grads_ref = torch.autograd.grad(o_ref, (q2, kl2, vl2, kc2, vc2, b2), grad_outputs=g_out)

            ok = float((o_fa3.float() - o_ref.float()).abs().max().item()) < 5e-2
            for gf, gr in zip(grads_fa3, grads_ref):
                if float((gf.float() - gr.float()).abs().max().item()) >= 8e-2:
                    ok = False
                    break
        _FA3_DUAL_CAPS[key] = bool(ok)
    except Exception:
        _FA3_DUAL_CAPS[key] = False
    return _FA3_DUAL_CAPS[key]


def gau_dual_csa2_attn(q, k_loc, v_loc, k_comp, v_comp, beta, cu_seqlens, max_seqlen: int, comp2_plan, window: int):
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], q.shape[2]))
    if k_comp.shape[0] == 0:
        return gau_varlen_attn(q, k_loc, v_loc, cu_seqlens, max_seqlen, window)
    if q.is_cuda and get_fa3_dual_caps(q.shape[1], k_loc.shape[1], k_comp.shape[1], q.shape[2]):
        _, q0_idx, q1_safe, has_q1, cu_comp, max_comp = comp2_plan
        o = _FA3DualCSA2Fn.apply(
            q, k_loc, v_loc, k_comp, v_comp, beta,
            cu_seqlens, max_seqlen, q0_idx, q1_safe, has_q1, cu_comp, max_comp,
            window, q.shape[2] ** -0.5,
        )
        return _EnsureContigGrad.apply(o)
    return _sdpa_dual_csa2_fallback(q, k_loc, v_loc, k_comp, v_comp, beta, cu_seqlens, comp2_plan, window)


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


def compile_blocks(device=None, **kw):
    """No-op when custom Triton SM90 kernels are active (`0.0s` trunk Inductor compilation overhead)."""
    global _PRE, _POST
    _ = device
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


def _layer_window(c: dict, layer_idx: int) -> int:
    L = int(c["layers"])
    sched = c.get("window_schedule")
    if sched:
        w_raw = int(sched[layer_idx % len(sched)])
        return -1 if (w_raw < 0 or layer_idx == L - 1) else w_raw
    pat = c.get("window_pattern", "SSSL").upper()
    is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == L - 1)
    return -1 if is_long else int(c.get("short_window", -1))


def _resolve_ced_layers(c: dict) -> tuple:
    if not bool(c.get("use_ced_csa2", False)):
        return ()
    L = int(c["layers"])
    n_enc = L // 2
    if L < 2 or n_enc <= 0:
        return ()
    dec_swa = [i for i in range(n_enc, L) if _layer_window(c, i) > 0]
    if not dec_swa:
        return ()
    raw = c.get("ced_layers", (6, 8, 10))
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "none", "off"):
            return ()
        if s in ("all", "all_dec", "all_dec_swa"):
            return tuple(dec_swa)
        if s == "auto":
            auto = [i for i in dec_swa if (i - n_enc) % 2 == 0]
            return tuple(auto if auto else [dec_swa[0]])
        parsed = [int(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        parsed = [int(x) for x in raw]
    if not parsed:
        return ()
    valid = [i for i in dec_swa if i in set(parsed)]
    if valid:
        return tuple(valid)
    if all(x >= L for x in parsed):
        auto = [i for i in dec_swa if (i - n_enc) % 2 == 0]
        return tuple(auto if auto else [dec_swa[0]])
    return ()


def ced_comp2_kv(
    x_enc, x0, w_ced_kvve, ced_ln, ced_k_norm, ced_ve_gate, ced_atom_k, ced_pair_gate,
    cos, sin, dk_flat, lp_flat, pair0,
    KV_c: int, hd: int, r_dim: int, veg_dim: int,
    use_lexmix_v: bool, use_recency: bool, eps: float,
):
    """Encoder-exit 2:1 Softmax-Gated Quarter-Aligned GQA Global Memory Compressor (`CED-CSA2`).
    - Head 0 (Quarter 0): unshifted semantic + RoPE + recency.
    - Heads 1..3 (Quarters 1..3): pre-pool intra-document 1-hop `doc_keep` induction shift + `AtomBridge` + `LexMix-V`.
    - Decoupled per-head softmax pair pooling over `(pair0, pair0 + 1)` in unrotated space, followed by RMSNorm + RoPE +
      `(15, 31)` recency channels at `pair0` so global keys share exact 64-D inner-product geometry with Decoder `Q`.
    """
    N = x_enc.shape[0]
    dt = x_enc.dtype
    M = int(pair0.numel())
    if N == 0 or M == 0:
        z = x_enc.new_empty((0, KV_c, hd))
        return z, z
    EKV_c = KV_c * hd
    h_ced = rms_norm(x_enc, ced_ln, eps)
    w_c = w_ced_kvve.to(dt)
    kv_raw = F.linear(h_ced, w_c[: 2 * EKV_c])
    ve_ced = F.linear(x0, w_c[2 * EKV_c :])
    k_raw, v_raw = kv_raw[:, :EKV_c], kv_raw[:, EKV_c:]

    sig_v = torch.sigmoid(F.linear(h_ced[:, :veg_dim].float(), ced_ve_gate.float().view(KV_c, veg_dim)))
    g_ve = (2.0 * sig_v).unsqueeze(-1)
    ve_f = ve_ced.view(N, KV_c, hd).float()
    vr_f = v_raw.view(N, KV_c, hd).float()
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig_v)).unsqueeze(-1)
        v_tok = g_vr * vr_f + g_ve * ve_f
    else:
        v_tok = vr_f + g_ve * ve_f

    kf_tok = k_raw.view(N, KV_c, hd).float()
    if r_dim == 32 and hd == 64:
        k_lo = kf_tok[:, :, :32]
        ak = ced_atom_k.float().view(1, KV_c, 1)
        k_hi = kf_tok[:, :, 32:] + ak * ve_f[:, :, 32:]
        if KV_c >= 2 and N > 0:
            v1 = dk_flat.reshape(N).bool().clone()
            v1[0] = False
            k_ind = k_hi[:, 1:, :]
            k_ind_prev = torch.cat([torch.zeros_like(k_ind[:1]), k_ind[:-1]], dim=0)
            k_ind_sh = torch.where(v1.view(N, 1, 1), k_ind_prev, torch.zeros_like(k_ind))
            k_hi = torch.cat([k_hi[:, :1, :], k_ind_sh], dim=1)
        k_full = torch.cat([k_lo, k_hi], dim=-1)
    else:
        k_full = kf_tok

    p1 = pair0 + 1
    g_scores = F.linear(h_ced[:, :veg_dim].float(), ced_pair_gate.float().view(2 * KV_c, veg_dim))
    gk0, gv0 = g_scores.index_select(0, pair0).chunk(2, dim=-1)
    gk1, gv1 = g_scores.index_select(0, p1).chunk(2, dim=-1)
    wk = torch.softmax(torch.stack([gk0, gk1], dim=-1), dim=-1)
    wv = torch.softmax(torch.stack([gv0, gv1], dim=-1), dim=-1)

    k_pool = wk[:, :, 0:1] * k_full.index_select(0, pair0) + wk[:, :, 1:2] * k_full.index_select(0, p1)
    v_pool = wv[:, :, 0:1] * v_tok.index_select(0, pair0) + wv[:, :, 1:2] * v_tok.index_select(0, p1)

    kf_c = F.rms_norm(k_pool, (hd,), eps=eps) * ced_k_norm.float().view(1, KV_c, hd)
    cos_p = cos.index_select(0, pair0)
    sin_p = sin.index_select(0, pair0)
    kf_c = apply_partial_rope_f32(kf_c, cos_p, sin_p, r_dim)
    if use_recency and (lp_flat is not None) and (r_dim == 32):
        lp_p = lp_flat.reshape(N).index_select(0, pair0).float()
        t_lin = (torch.exp(lp_p) - 1.0) * (16.0 / 65536.0)
        t_log = lp_p * (1.0 / 8.31801025)
        kf_c = kf_c.clone()
        kf_c[:, :, 15] = t_lin.view(M, 1)
        kf_c[:, :, 31] = t_log.view(M, 1)

    return kf_c.to(dt).contiguous(), v_pool.to(dt).contiguous()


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
        self.use_attn_sink = bool(c.get("use_attn_sink", False))
        self.use_ctw = bool(c.get("use_ctw_isocopy", False)) and (g_u == 2) and (H == KV)
        self.holo_gammas = tuple(float(x) for x in c.get("holo_gammas", (0.35, 0.65, 0.82)))
        self.atom_init = float(c.get("atom_init", 0.25))
        self.s_iso_init = float(c.get("s_iso_init", 0.25))
        self.ctw0_diag_init = float(c.get("ctw0_diag_init", 0.5))
        self.ctw0_bias_init = float(c.get("ctw0_bias_init", -2.0))
        ced_active = _resolve_ced_layers(c)
        self.use_ced = (layer_idx in ced_active) and (self.window > 0)
        self.ced_logit_init = float(c.get("ced_logit_init", -1.5))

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
        if self.use_attn_sink:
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
        if self.use_ced:
            self.ced_logit = nn.Parameter(torch.full((H,), self.ced_logit_init, dtype=torch.float32))
        else:
            self.register_parameter("ced_logit", None)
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

    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int, ced_ctx=None):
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
        if self.use_ced and (ced_ctx is not None):
            k_ced, v_ced, comp2_plan = ced_ctx
            av = gau_dual_csa2_attn(
                q, k, v, k_ced, v_ced, self.ced_logit, cu_seqlens, max_seqlen, comp2_plan, self.window
            )
        else:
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
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW + CED-CSA2 Hybrid Copy-GAU+SwiGLU."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D = c["vocab"], c["hidden"]
        hd = int(c["head_dim"])
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(c, i) for i in range(c["layers"])])
        self.ced_layers = _resolve_ced_layers(c)
        self.use_ced_csa2 = len(self.ced_layers) > 0
        self.ced_kv_heads = int(c.get("ced_kv_heads", 4))
        assert int(c["heads"]) % self.ced_kv_heads == 0
        if self.use_ced_csa2:
            ec = self.ced_kv_heads * hd
            self.ced_ekv = ec
            self.ced_w_k = nn.Linear(D, ec, bias=False)
            self.ced_w_v = nn.Linear(D, ec, bias=False)
            self.ced_w_ve = nn.Linear(D, ec, bias=False)
            self.ced_ln = nn.Parameter(torch.ones(D))
            self.ced_k_norm = nn.Parameter(torch.ones(ec))
            self.ced_ve_gate = nn.Parameter(torch.zeros(self.ced_kv_heads * veg_dim))
            self.ced_atom_k = nn.Parameter(self._make_ced_atom_init())
            self.ced_pair_gate = nn.Parameter(torch.zeros(2 * self.ced_kv_heads * veg_dim))
        else:
            self.ced_ekv = 0
            self.ced_w_k = None
            self.ced_w_v = None
            self.ced_w_ve = None
            for nm in ("ced_ln", "ced_k_norm", "ced_ve_gate", "ced_atom_k", "ced_pair_gate"):
                self.register_parameter(nm, None)
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def _make_ced_atom_init(self) -> torch.Tensor:
        t = torch.zeros(self.ced_kv_heads, dtype=torch.float32)
        if self.ced_kv_heads >= 2:
            t[max(1, self.ced_kv_heads // 4) :] = float(self.c.get("atom_init", 0.25))
        return t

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
                    "w_ced_kvve": (
                        torch.empty((3 * self.ced_ekv, D), dtype=torch.bfloat16, device=dev)
                        if self.use_ced_csa2
                        else None
                    ),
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
            if self.use_ced_csa2:
                w_c = ws["w_ced_kvve"]
                ec = self.ced_ekv
                w_c[:ec].copy_(self.ced_w_k.weight)
                w_c[ec : 2 * ec].copy_(self.ced_w_v.weight)
                w_c[2 * ec :].copy_(self.ced_w_ve.weight)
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
            if blk.ced_logit is not None:
                blk.ced_logit.fill_(blk.ced_logit_init)
            blk.input_layernorm.fill_(1.0)
            blk.post_gau_layernorm.fill_(1.0)
            if blk.mlp_dim > 0:
                for lin in (blk.w_gate, blk.w_up, blk.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.mlp_layernorm.fill_(1.0)
                blk.post_mlp_layernorm.fill_(1.0)
        if self.use_ced_csa2:
            for lin in (self.ced_w_k, self.ced_w_v, self.ced_w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            self.ced_ln.fill_(1.0)
            self.ced_k_norm.fill_(1.0)
            self.ced_ve_gate.zero_()
            self.ced_atom_k.copy_(self._make_ced_atom_init().to(self.ced_atom_k.device))
            self.ced_pair_gate.zero_()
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

    def _build_ced_ctx(
        self, x_enc, x0, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen: int,
        w_ced_kvve_override=None, ws=None,
    ):
        if not self.use_ced_csa2:
            return None
        if w_ced_kvve_override is not None:
            w_ced_kvve = w_ced_kvve_override
        elif (not torch.is_grad_enabled()) and (ws is not None) and (ws.get("w_ced_kvve") is not None):
            w_ced_kvve = ws["w_ced_kvve"]
        else:
            w_ced_kvve = torch.cat(
                [self.ced_w_k.weight, self.ced_w_v.weight, self.ced_w_ve.weight], dim=0
            )
        comp2_plan = build_comp2_plan(cu_seqlens, int(x_enc.shape[0]), int(max_seqlen))
        b0 = self.layers[0]
        k_ced, v_ced = ced_comp2_kv(
            x_enc, x0, w_ced_kvve,
            self.ced_ln, self.ced_k_norm, self.ced_ve_gate, self.ced_atom_k, self.ced_pair_gate,
            cos, sin, dk_flat, lp_flat, comp2_plan[0],
            self.ced_kv_heads, b0.hd, b0.r_dim, b0.veg_dim,
            b0.use_lexmix_v, b0.use_recency, self.c["eps"],
        )
        return (k_ced, v_ced, comp2_plan)

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None, w_ced_kvve_leaf=None,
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
            ws = None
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
            ced_ctx = None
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
                if blk.use_ced and (ced_ctx is not None):
                    k_ced, v_ced, comp2_plan = ced_ctx
                    av = gau_dual_csa2_attn(
                        q, k, v, k_ced, v_ced, blk.ced_logit, cu_seqlens, max_seqlen, comp2_plan, blk.window
                    )
                else:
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
                        if self.use_ced_csa2 and i == n_enc - 1:
                            ced_ctx = self._build_ced_ctx(
                                x, x0, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen,
                                w_ced_kvve_override=w_ced_kvve_leaf, ws=ws,
                            )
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
                    if self.use_ced_csa2 and i == n_enc - 1:
                        ced_ctx = self._build_ced_ctx(
                            x, x0, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen,
                            w_ced_kvve_override=w_ced_kvve_leaf, ws=ws,
                        )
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
        ced_ctx = None
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(
                x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                ced_ctx=ced_ctx if blk.use_ced else None,
            )
            if i < n_enc:
                skips.append(x)
            if self.use_ced_csa2 and i == n_enc - 1:
                ced_ctx = self._build_ced_ctx(
                    x, x0, cos, sin, dk_flat, lp_flat, cu_seqlens, max_seqlen,
                    w_ced_kvve_override=w_ced_kvve_leaf,
                )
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



class _M:
    """Stateless pure-static causal scorer wrapper (`test_time_adaptation = false`)."""

    def __init__(self, model: MHGAU, tok, device, context: int):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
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
        self._mm_fp32_out = None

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
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        ids_flat = ids.reshape(-1)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
        h = self.model.hidden(
            ids_flat, cos, sin, doc_keep, cu, max(1, T),
            log_pos=log_pos, sink_local=sink_local,
        )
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
        return out.view(B, T, -1)


def load(out_dir, device):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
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
    return _M(model, tok, device, cfg["model"]["seq_len"])
