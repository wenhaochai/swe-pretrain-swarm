"""Gen-11 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW Hybrid GAU+SwiGLU (`MHGAU`)
+ `IsoHomoCopyTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Pure-FP32 Forward-First `last_swiglu_tta_logits_row` + Indented-Gutter-Coalesced `SessionPointer` + `UnixRenderCopy-V4`.

Literature & Design Issue: `#16ac5f3`
Builds-on:
  - `sr-38/exp05-sub010-nextgen` (Zero-pad SM90 ZeRO-1 MuonH hybrid trunk, dual-depth SessionPointer, post-TTA calibration)
  - `sr-37/exp03-scaled-327m-hybrid-stack` (`#56daeb5`, `#c15f19f`, Hyperball SWA, UnixRenderCopy-V4 packed-int extraction)
  - `sr-51/surface-embedding@67f5c8cf` (Compile-away lexical surface embedding channels)
  - `sr-29/exp02-zerostale-swa-ptr-rc-1h` (Zero-staleness TTA + SWA + pointer + RenderCopy integration)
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

import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001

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

    def encode_native(self, text: str):
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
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


def _gau_chunk_attn_single(q_c, k_in, v_in, window: int):
    """Exact causal (+optional sliding window) attention where q_c is [m, H, hd]
    and k_in, v_in are [P + m, KV, hd], aligned to the bottom-right (q[i] attends to k[0..P+i])."""
    m = q_c.shape[0]
    Lk = k_in.shape[0]
    P = Lk - m
    if m == 0:
        return q_c.new_empty((0, q_c.shape[1], q_c.shape[2]))
    if q_c.is_cuda:
        cu_q = torch.tensor([0, m], dtype=torch.int32, device=q_c.device)
        cu_k = torch.tensor([0, Lk], dtype=torch.int32, device=q_c.device)
        fa3, glob_ok, win_ok = get_fa3_caps(q_c.shape[1], k_in.shape[1], q_c.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(q_c, k_in, v_in, cu_q, cu_k, m, Lk, causal=True)
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q_c, k_in, v_in, cu_q, cu_k, m, Lk, causal=True, window_size=(window, 0)
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
    enable_gqa = q_c.shape[1] != k_in.shape[1]
    qi = q_c.transpose(0, 1).unsqueeze(0).float()
    ki = k_in.transpose(0, 1).unsqueeze(0).float()
    vi = v_in.transpose(0, 1).unsqueeze(0).float()
    if P == 0 and (window < 0 or window >= m):
        yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
    else:
        q_idx = torch.arange(m, device=q_c.device)[:, None] + P
        k_idx = torch.arange(Lk, device=q_c.device)[None, :]
        mask = k_idx <= q_idx
        if window > 0:
            mask = mask & ((q_idx - k_idx) <= window)
        yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q_c.dtype).contiguous()


def gau_chunk_attn(q_c, k_c, v_c, K_cache, V_cache, a: int, dk_c, doc_start_np, window: int):
    """KV-cached causal+window attention for chunk [a : a+m), handling multi-doc splits cleanly."""
    m = q_c.shape[0]
    if m == 0:
        return q_c
    inner_resets = (~dk_c[1:]).nonzero(as_tuple=False).reshape(-1)
    if inner_resets.numel() == 0:
        d0 = int(doc_start_np[a])
        lo = d0 if window < 0 else max(d0, a - window)
        if lo < a:
            k_in = torch.cat([K_cache[lo:a], k_c], dim=0)
            v_in = torch.cat([V_cache[lo:a], v_c], dim=0)
        else:
            k_in, v_in = k_c, v_c
        out = _gau_chunk_attn_single(q_c, k_in, v_in, window)
        K_cache[a : a + m].copy_(k_c.detach())
        V_cache[a : a + m].copy_(v_c.detach())
        return out
    cuts = [0] + [int(x.item()) + 1 for x in inner_resets] + [m]
    outs = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        ga = a + s0
        d0 = int(doc_start_np[ga])
        lo = d0 if window < 0 else max(d0, ga - window)
        qs = q_c[s0:s1]
        ks = k_c[s0:s1]
        vs = v_c[s0:s1]
        if lo < ga:
            k_in = torch.cat([K_cache[lo:ga], ks], dim=0)
            v_in = torch.cat([V_cache[lo:ga], vs], dim=0)
        else:
            k_in, v_in = ks, vs
        outs.append(_gau_chunk_attn_single(qs, k_in, v_in, window))
        K_cache[ga : ga + (s1 - s0)].copy_(ks.detach())
        V_cache[ga : ga + (s1 - s0)].copy_(vs.detach())
    return torch.cat(outs, dim=0)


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


def _complex_linear_scan(x_c: torch.Tensor, a_c: torch.Tensor, dk: torch.Tensor, s_init=None):
    """Exact O(log m) Kogge-Stone parallel prefix scan for complex64 recurrence with state carryover."""
    m = x_c.shape[0]
    if m == 0:
        return x_c, s_init
    zero_c = torch.zeros((1, 1, 1), dtype=x_c.dtype, device=x_c.device)
    A = torch.where(dk.view(m, 1, 1), a_c.unsqueeze(0).expand(m, -1, -1), zero_c)
    if s_init is not None:
        b0 = x_c[:1] + A[:1] * s_init.unsqueeze(0)
        B = torch.cat([b0, x_c[1:]], dim=0) if m > 1 else b0
    else:
        B = x_c
    stride = 1
    while stride < m:
        A_hi = A[stride:]
        B = torch.cat([B[:stride], A_hi * B[:-stride] + B[stride:]], dim=0)
        A = torch.cat([A[:stride], A_hi * A[:-stride]], dim=0)
        stride <<= 1
    return B, B[-1].detach()


def _apply_holo_chunk(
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
    state=None,
):
    """Exact chunked Spectral Negacyclic Holo-PPM* + AtomBridge with state carryover (sq, sk, yk_last)."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, state
    q_sz = H // 4
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    a_c = torch.complex(g * cr, g * ci)

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xq_c = torch.complex(xq[:, :, :16].contiguous(), xq[:, :, 16:].contiguous())
    xk_c = torch.complex(xk[:, :, :16].contiguous(), xk[:, :, 16:].contiguous())

    sq_init, sk_init, yk_last = state if state is not None else (None, None, None)
    sq_c, sq_next = _complex_linear_scan(xq_c, a_c, dk, sq_init)
    sk_c, sk_next = _complex_linear_scan(xk_c, a_c, dk, sk_init)

    sqr, sqi = sq_c.real, sq_c.imag
    skr, ski = sk_c.real, sk_c.imag
    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    if yk_last is None:
        yk_last = torch.zeros((H_holo, 32), dtype=torch.float32, device=qf.device)
    yk_prev = torch.cat([yk_last.unsqueeze(0), yk[:-1]], dim=0)
    k_hi_out = torch.where(dk.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), (sq_next, sk_next, yk[-1].detach())


def gau_pre_chunk(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
    holo_state=None,
):
    """Exact chunked pre-attention GAU projection with Holo-PPM* / KeyShift state carryover."""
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

    next_state = holo_state
    if has_holo:
        qf, kf, next_state = _apply_holo_chunk(
            qf, kf, ve.view(N, KV, hd).float(), doc_keep.reshape(-1),
            log_pos, ss_gain, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k,
            state=holo_state,
        )
    elif do_shift and r_dim < hd and N > 0:
        k_hi = kf[:, :, r_dim:]
        k_prev0 = holo_state if holo_state is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k_prev0, k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)
        next_state = k_hi[-1:].detach()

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
    return u, v, q_out, k_out, next_state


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
            and (layer_idx >= 2 and (self.window < 0 or self.window >= 2048))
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

    def forward(
        self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int,
        drop_p: float = 0.0, return_pre_mlp: bool = False,
    ):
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
            if return_pre_mlp:
                return x_mid, h_mlp
            if self.training and drop_p > 0.0:
                h_mlp = F.dropout(h_mlp, p=drop_p, training=True)
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            return x_mid + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
        return x_mid


class MHGAU(nn.Module):
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW Hybrid Copy-GAU+SwiGLU."""

    def __init__(self, c: dict):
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
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.drop_p = 0.0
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

    def embed_tokens(self, ids):
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        from lexical import embed as lexical_embed
        return lexical_embed(ids, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if getattr(self, "surface_rows", None) is None:
            return
        ids = torch.arange(len(self.embed.weight), device=self.embed.weight.device)
        self.embed.weight.copy_(self.embed_tokens(ids))
        self.surface_rows = None

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
        return_pre_last_mlp: bool = False,
        return_mid: bool = False,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        drop_p = float(self.drop_p) if self.training else 0.0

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

                if drop_p > 0.0:
                    h = F.dropout(h, p=drop_p * 0.5, training=True)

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
                    if return_pre_last_mlp and i == L - 1:
                        if return_mid:
                            if h_mid is None:
                                h_mid = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), eps=self.c["eps"]).to(x_mid.dtype)
                            return x_mid, h_mlp, h_mid
                        return x_mid, h_mlp
                    if drop_p > 0.0:
                        h_mlp = F.dropout(h_mlp, p=drop_p, training=True)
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
                        if return_mid and i == mid_idx:
                            h_mid = F.rms_norm(x.float(), (x.shape[-1],), eps=self.c["eps"]).to(x.dtype)
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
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
                    if return_mid and i == mid_idx:
                        h_mid = F.rms_norm(x.float(), (x.shape[-1],), eps=self.c["eps"]).to(x.dtype)
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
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
            if return_pre_last_mlp and i == L - 1 and blk.mlp_dim > 0:
                x_mid, h_mlp = blk(
                    x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    drop_p=0.0, return_pre_mlp=True,
                )
                if return_mid:
                    if h_mid is None:
                        h_mid = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), eps=self.c["eps"]).to(x_mid.dtype)
                    return x_mid, h_mlp, h_mid
                return x_mid, h_mlp
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen, drop_p=drop_p)
            if return_mid and i == mid_idx:
                h_mid = F.rms_norm(x.float(), (x.shape[-1],), eps=self.c["eps"]).to(x.dtype)
            if i < n_enc:
                skips.append(x)
        h_final = rms_norm(x, self.norm, self.c["eps"])
        if return_mid:
            return h_final, (h_mid if h_mid is not None else h_final)
        return h_final

    @torch.no_grad()
    def hidden_prefix(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        stop_layer: int, log_pos=None, sink_local=None,
    ):
        """Runs frozen prefix layers `0 .. stop_layer-1` once statically (fast Triton on GPU, eager on CPU)
        and returns `(x_out, x0, enc_outs_dict, dk_flat, lp_flat, sink_global, sink_loc)`.
        """
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        L = len(self.layers)
        n_enc = L // 2
        stop_layer = max(0, min(int(stop_layer), L))
        enc_outs = {}
        if stop_layer == 0:
            x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
            return raw, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc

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
            ws = self._refresh_packed_bf16() if (self._ws_dirty or self._packed_ws is None) else self._packed_ws
            w_ve_all = ws["w_ve_all"]
            w_ve_params = ws["w_ve_params"]
            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, False, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            skips = []
            x = raw
            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None, b0.resid_scale, b0.x0_scale, None, b0.input_layernorm, b0.eps,
            )
            for i in range(stop_layer):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]
                proj, q, k, v = TK._GGPreFn.apply(
                    h, None, ve_all_det, dve_box,
                    W_uvqk_l, blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, False, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                is_last_prefix = (i == stop_layer - 1)
                nxt = self.layers[i + 1] if (i + 1 < L) else b0
                if (not is_last_prefix) and nxt.use_skip:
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
                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, blk.w_o.weight, blk.post_gau_layernorm,
                        x0, None, self._const_one, self._const_zero, None, blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, False, blk.eps,
                    )
                    x, h = TK._SwiGLUPostPreFusedFn.apply(
                        x_mid, h_mlp,
                        W_gu_l, blk.w_gate.weight, blk.w_up.weight,
                        W_down_l, blk.w_down.weight, blk.post_mlp_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm, skip_is_self, False, blk.eps,
                    )
                else:
                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, blk.w_o.weight, blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale, nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, False, blk.eps,
                    )
                if i < n_enc:
                    enc_outs[i] = x
                    if not skip_is_self:
                        skips.append(x)
            return x, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        x = raw
        for i in range(stop_layer):
            blk = self.layers[i]
            sk = enc_outs.get(L - 1 - i) if blk.use_skip else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                enc_outs[i] = x
        return x, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc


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
    profile: str = "default",
):
    """Pure left-to-right causal finite-state scanner (`0` lookahead).
    Returns `(w, reset_on_tgt)`:
      - `w[i]` (`float32`): adaptation weight when `ids_list[i]` is predicted as target; depends ONLY on `ids_list[:i+1]`.
      - `reset_on_tgt[i]` (`bool`): True when `ids_list[i]` is `<eos>` / `<bos>`, resetting fast-weight traces across
        packed document boundaries (`causal_max_diff == 0.0` across multi-doc inputs).
    Profiles:
      - `"default"`: strong tool/ident emphasis, frozen system & think-non-ident (3TS head TTA).
      - `"all_code"`: uniform high session/code weight, frozen system (Deep TTA / Last-SwiGLU TTA).
      - `"tc_focus"`: concentrated on `<tool_call>` + `<tool_response>`.
      - `"uniform_nosys"`: 1.0 everywhere except system (`0.0`) and `<think>` (`0.25`).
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
        if profile == "all_code":
            if role == 3:
                w[i] = 0.0
            elif sub == 2:
                w[i] = 1.0
            elif sub == 3 or role == 4:
                w[i] = 1.0 if ident else 0.85
            elif sub == 1:
                w[i] = 0.35 if ident else 0.15
            else:
                w[i] = 0.85 if ident else 0.50
        elif profile == "tc_focus":
            if role == 3 or sub == 1:
                w[i] = 0.0
            elif sub == 2:
                w[i] = 1.0
            elif sub == 3 or role == 4:
                w[i] = 0.80 if ident else 0.40
            elif role == 2:
                w[i] = 0.50 if ident else 0.15
            else:
                w[i] = 0.40 if ident else 0.10
        elif profile == "uniform_nosys":
            if role == 3:
                w[i] = 0.0
            elif sub == 1:
                w[i] = 0.25
            else:
                w[i] = 1.0
        else:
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
) -> torch.Tensor:
    """Zero-autograd, zero-GPU-sync chunked causal dynamic evaluation on cached `h_static` (`[T, D]` BF16),
    unifying Bijective Escape-Conjugate Margin Coupling (`gamma_conj`, `bij_lut`) and Cache-Tilted Spherical
    Retraction (`gamma_neg`, `r0_pow`) over Multi-Rate 3TS Krause-RMS traces.

    Guaranteed `causal_max_diff == 0.0`: chunk `[a, b)` emits `out[a:b]` strictly before updating local cloned state
    from `ids_1d[a+1 : b+1]` (`max_idx == b`). `model` parameters are never mutated.
    """
    T, D = h_static.shape
    dt = h_static.dtype
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(64, int(dyn_cfg.get("chunk", 128)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    active_frob = (head_mode == "frob") and (lr_head > 0.0)

    if (not active_sph and not active_frob) or T <= chunk:
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i:i + 4096] = (h_static[i:i + 4096] @ W_dt.t()).float()
        return out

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
            h_c = h_static[a:b]
            logits_c = F.linear(h_c.float(), Wh)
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
        return out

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
    delta_u = torch.zeros_like(Wh0) if use_u else None
    delta_f = torch.zeros_like(Wh0) if use_f else None
    delta_s = torch.zeros_like(Wh0) if use_s else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        h_c = h_static[a:b]
        logits_c = F.linear(h_c.float(), W_cur)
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
            if not do_upd:
                W_cur.copy_(Wh0)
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

        g_raw = torch.mm(dl.to(dt).t(), h_c).float()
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

    return out


_ADAPT_LIN_ATTRS_GAU = ("w_u", "w_v", "w_q", "w_k", "w_o", "w_ve")
_ADAPT_LIN_ATTRS_SWIGLU = ("w_gate", "w_up", "w_down")
_ADAPT_LIN_ATTRS_ALL = _ADAPT_LIN_ATTRS_GAU + _ADAPT_LIN_ATTRS_SWIGLU
_ADAPT_LIN_ATTRS_NONSTALE = ("w_u", "w_q", "w_o", "w_gate", "w_up", "w_down")


def _precompute_deep_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Precompute per-chunk (a, b, has_reset, w_sum_raw, eff_gate) on CPU for Deep-TTA / Last-SwiGLU TTA.

    Returns exact raw target weight sum `w_sum_raw` so chunk CE normalization matches `estimate_trunk_fisher`
    1-to-1, plus `eff_gate in [0, 1]` for spring decay. Strictly causal: chunk `[a, b)` inspects only `<= b`.
    """
    sched = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        m = b - a
        if b >= T:
            sched.append((a, b, False, 0.0, 0.0))
            continue
        if bool(reset_np[a + 1 : b + 1].any()):
            sched.append((a, b, True, 0.0, 0.0))
            continue
        w_sum = float(w_np[a + 1 : b + 1].sum())
        eff_gate = min(1.0, w_sum / max(1.0, 0.25 * float(m)))
        sched.append((a, b, False, w_sum, eff_gate))
    return sched


def _init_krause_state(
    mat_specs,
    dev,
    trunk_fisher,
    chunk: int,
    damp_trunk: float,
    damp_head: float,
    dt: torch.dtype,
):
    """Register adapted & static matrices with chunk-scaled mean-damped per-row Fisher RMS priors."""
    W0, delta, acc_g2, w_rms, w0_norm, g2_glob, is_adapt_key = {}, {}, {}, {}, {}, {}, {}
    has_fisher = isinstance(trunk_fisher, dict) and len(trunk_fisher) > 0
    fisher_chunk = float(trunk_fisher.get("_meta_chunk", 1024)) if has_fisher else 1024.0
    fisher_scale = fisher_chunk / float(chunk)

    for key, p, adaptable in mat_specs:
        w0 = p.detach().float()
        W0[key] = w0
        is_adapt_key[key] = adaptable
        if not adaptable:
            continue
        delta[key] = torch.zeros_like(w0)
        acc_g2[key] = torch.zeros((w0.shape[0], 1), dtype=torch.float32, device=dev)
        wn = float(w0.norm().item())
        w0_norm[key] = max(wn, 1e-8)
        w_rms[key] = max(wn / math.sqrt(max(1, w0.numel())), 1e-6)
        if has_fisher and key in trunk_fisher:
            gf = trunk_fisher[key].to(device=dev, dtype=torch.float32)
            if gf.ndim == 1:
                gf = gf.unsqueeze(1)
            gf = gf * fisher_scale
            g2_bar = float(gf.mean().item())
            damp = damp_head if key == "lm_head" else damp_trunk
            if g2_bar > 0.0:
                gf = gf + max(damp * g2_bar, 1e-14)
            else:
                gf = torch.full_like(gf, 1e-8)
            g2_glob[key] = gf
        else:
            g2_glob[key] = None

    W_static_dt = {key: w0.to(dt) for key, w0 in W0.items() if not is_adapt_key[key]}
    return W0, delta, acc_g2, w_rms, w0_norm, g2_glob, is_adapt_key, W_static_dt


def _apply_krause_step(
    delta, acc_g2, g2_glob, w_rms, w0_norm, w_leaf,
    lr_trunk: float, lr_head: float,
    dec_trunk: float, dec_head: float,
    max_rel_trunk: float, max_rel_head: float,
    alpha_loc: float, beta_acc: float, eff_gate: float,
):
    with torch.no_grad():
        for key in delta:
            g = w_leaf[key].grad
            if g is None:
                continue
            gf = g.float()
            g2_row = gf.square().mean(dim=1, keepdim=True)
            acc_g2[key].mul_(beta_acc).add_(g2_row)
            g2_g = g2_glob[key]
            if g2_g is not None:
                denom = torch.sqrt(g2_g + alpha_loc * acc_g2[key] + 1e-12)
            else:
                denom = torch.sqrt(acc_g2[key] + (g2_row.mean() * 0.25).clamp_min(1e-10))
            step = (gf / denom) * w_rms[key]
            is_head = (key == "lm_head")
            lr_k = lr_head if is_head else lr_trunk
            dec_k = dec_head if is_head else dec_trunk
            max_rel_k = max_rel_head if is_head else max_rel_trunk
            d_cur = delta[key]
            d_cur.mul_(max(0.0, 1.0 - dec_k * eff_gate)).add_(step, alpha=-lr_k)
            dn = torch.linalg.matrix_norm(d_cur).clamp_min(1e-8)
            cap = max_rel_k * w0_norm[key]
            d_cur.mul_(torch.clamp(cap / dn, max=1.0))


def last_swiglu_tta_logits_row(
    model: MHGAU,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    cu_seqlens: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    dyn_cfg: dict,
    trunk_fisher=None,
    precomputed_pre_mlp=None,
    return_h_static: bool = False,
    return_mid: bool = False,
):
    """Zero-KV-staleness, zero-attention-recompute Fast Last-Layer SwiGLU + lm_head Causal Deep-TTA.

    Runs the entire fused Triton trunk ONCE via `model.hidden(..., return_pre_last_mlp=True)` to obtain
    `(x_mid_all, h_mlp_all)` (and optionally `h_mid_all` at layer `L//2 - 1`), then adapts ONLY layer
    `L-1`'s nonlinear SwiGLU synthesis MLP (`w_gate, w_up, w_down`) + `lm_head` chunk-by-chunk with
    Krause-RMS preconditioning. Never mutates `model` parameters. Strictly causal (`causal_max_diff == 0.0`).
    """
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    eps = float(model.c["eps"])
    dev = ids_1d.device
    if T == 0:
        empty_out = torch.empty((0, V), dtype=torch.float32, device=dev)
        if return_h_static:
            return empty_out, torch.empty((0, 2 * D if return_mid else D), dtype=torch.float32, device=dev)
        return empty_out

    L = len(model.layers)
    last_l = L - 1
    blk = model.layers[last_l]
    assert blk.mlp_dim > 0, "last_swiglu_tta_logits_row requires blk.mlp_dim > 0"

    chunk = max(32, int(dyn_cfg.get("chunk", 512)))
    lr_trunk = float(dyn_cfg.get("lr_trunk", 0.0012))
    lr_head = float(dyn_cfg.get("lr_head", 0.0030))
    dec_trunk = float(dyn_cfg.get("dec_trunk", 0.04))
    dec_head = float(dyn_cfg.get("dec_head", 0.04))
    alpha_loc = float(dyn_cfg.get("alpha_loc", 0.25))
    beta_acc = float(dyn_cfg.get("beta_acc", 0.85))
    damp_trunk = float(dyn_cfg.get("damp_trunk", 0.25))
    damp_head = float(dyn_cfg.get("damp_head", 0.50))
    max_rel_trunk = float(dyn_cfg.get("max_rel_trunk", 0.06))
    max_rel_head = float(dyn_cfg.get("max_rel_head", 0.10))
    denom_floor = float(dyn_cfg.get("denom_floor", 32.0))
    adapt_trunk = lr_trunk > 0.0
    adapt_head = lr_head > 0.0

    h_mid_all = None
    if precomputed_pre_mlp is not None:
        if len(precomputed_pre_mlp) == 3:
            x_mid_all, h_mlp_all, h_mid_all = precomputed_pre_mlp
        else:
            x_mid_all, h_mlp_all = precomputed_pre_mlp
    else:
        with torch.no_grad():
            res = model.hidden(
                ids_1d, cos, sin, doc_keep, cu_seqlens, max(1, T),
                log_pos=log_pos, sink_local=sink_local,
                return_pre_last_mlp=True, return_mid=return_mid,
            )
            if return_mid:
                x_mid_all, h_mlp_all, h_mid_all = res
            else:
                x_mid_all, h_mlp_all = res
    dt = x_mid_all.dtype

    h_static = None
    if return_h_static:
        with torch.no_grad():
            wg0_dt = blk.w_gate.weight.detach().to(dt)
            wu0_dt = blk.w_up.weight.detach().to(dt)
            wd0_dt = blk.w_down.weight.detach().to(dt)
            h_static = torch.empty((T, D), dtype=dt, device=dev)
            for i in range(0, T, 4096):
                xm_i = x_mid_all[i : i + 4096]
                hm_i = h_mlp_all[i : i + 4096]
                act_i = (F.silu(F.linear(hm_i, wg0_dt).float()) * F.linear(hm_i, wu0_dt).float()).to(dt)
                om_i = F.linear(act_i, wd0_dt)
                xo_i = xm_i + F.rms_norm(om_i.float(), (D,), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                h_static[i : i + 4096] = F.rms_norm(xo_i.float(), (D,), weight=model.norm, eps=eps).to(dt)
            if return_mid and h_mid_all is not None:
                h_static = torch.cat([h_static, h_mid_all.to(dt)], dim=-1)

    mat_specs = [
        (f"L{last_l}.w_gate", blk.w_gate.weight, adapt_trunk),
        (f"L{last_l}.w_up", blk.w_up.weight, adapt_trunk),
        (f"L{last_l}.w_down", blk.w_down.weight, adapt_trunk),
        ("lm_head", model.lm_head.weight, adapt_head),
    ]
    W0, delta, acc_g2, w_rms, w0_norm, g2_glob, is_adapt_key, W_static_dt = _init_krause_state(
        mat_specs, dev, trunk_fisher, chunk, damp_trunk, damp_head, dt,
    )

    k_gate, k_up, k_down = f"L{last_l}.w_gate", f"L{last_l}.w_up", f"L{last_l}.w_down"
    sched = _precompute_deep_sched(w_np, reset_np, T, chunk)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    post_ln_f = blk.post_mlp_layernorm.detach().float()
    norm_f = model.norm.detach().float()

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    try:
        for (a, b, has_reset, w_sum, eff_gate) in sched:
            is_last = b >= T
            # 1. Pure IEEE float32 (`allow_tf32=False`) forward-first emission: invariant to `need_grad`,
            #    `has_reset`, `<eos>` injection at `> p`, and BF16 7-bit RMSNorm ULP boundary (`#83ee95c`).
            with torch.no_grad():
                if dev.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = False
                xm_f = x_mid_all[a:b].float()
                hm_f = h_mlp_all[a:b].float()
                wg_f = (W0[k_gate] + delta[k_gate]) if is_adapt_key[k_gate] else W0[k_gate]
                wu_f = (W0[k_up] + delta[k_up]) if is_adapt_key[k_up] else W0[k_up]
                wd_f = (W0[k_down] + delta[k_down]) if is_adapt_key[k_down] else W0[k_down]
                wh_f = (W0["lm_head"] + delta["lm_head"]) if is_adapt_key["lm_head"] else W0["lm_head"]
                act_f = F.silu(F.linear(hm_f, wg_f)) * F.linear(hm_f, wu_f)
                om_f = F.linear(act_f, wd_f)
                xc_f = xm_f + F.rms_norm(om_f, (D,), weight=post_ln_f, eps=blk.eps)
                hc_f = F.rms_norm(xc_f, (D,), weight=norm_f, eps=eps)
                out[a:b] = F.linear(hc_f, wh_f)
                if dev.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            if is_last or not (adapt_trunk or adapt_head):
                continue

            # 2. Causal fast-weight update strictly AFTER emission (`max_idx == b`):
            a_upd = a
            w_upd = w_sum
            gate_upd = eff_gate
            if has_reset:
                with torch.no_grad():
                    for key in delta:
                        delta[key].zero_()
                        acc_g2[key].zero_()
                rst_rel = int(np.flatnonzero(reset_np[a + 1 : b + 1])[-1]) + 1
                a_upd = a + rst_rel
                if a_upd < b:
                    w_upd = float(w_np[a_upd + 1 : b + 1].sum())
                    gate_upd = min(1.0, w_upd / max(1.0, 0.25 * float(b - a_upd)))
                else:
                    w_upd = 0.0

            if a_upd < b and w_upd > 1e-6:
                with torch.enable_grad():
                    w_leaf = {}
                    for key, w0 in W0.items():
                        if not is_adapt_key[key]:
                            w_leaf[key] = W_static_dt[key]
                        else:
                            w_leaf[key] = (w0 + delta[key]).to(dt).detach().requires_grad_(True)
                    xm_c = x_mid_all[a_upd:b]
                    hm_c = h_mlp_all[a_upd:b]
                    g_c = F.linear(hm_c, w_leaf[k_gate])
                    up_c = F.linear(hm_c, w_leaf[k_up])
                    act_c = (F.silu(g_c.float()) * up_c.float()).to(dt)
                    o_mlp_c = F.linear(act_c, w_leaf[k_down])
                    x_c = xm_c + F.rms_norm(o_mlp_c.float(), (D,), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                    h_c = F.rms_norm(x_c.float(), (D,), weight=model.norm, eps=eps)
                    logits_c = F.linear(h_c, w_leaf["lm_head"].float())
                    tgt_c = ids_1d[a_upd + 1 : b + 1]
                    w_c = w_tgt[a_upd + 1 : b + 1]
                    ce_c = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    loss = (ce_c * w_c).sum() / (w_upd + denom_floor)
                    loss.backward()
                    _apply_krause_step(
                        delta, acc_g2, g2_glob, w_rms, w0_norm, w_leaf,
                        lr_trunk, lr_head, dec_trunk, dec_head,
                        max_rel_trunk, max_rel_head, alpha_loc, beta_acc, gate_upd,
                    )
                    del w_leaf
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    if return_h_static:
        return out, h_static
    return out


def deep_tta_logits_row(
    model: MHGAU,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    cu_seqlens: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    dyn_cfg: dict,
    trunk_fisher=None,
    precomputed_prefix=None,
):
    """Strictly causal, stateless Deep Top-K Hybrid GAU+SwiGLU + lm_head Krause-RMS Dynamic Evaluation.

    Adapts `layers[start_layer : L]` linear projections (`mat_subset` in `"swiglu_only"`, `"non_stale"`, `"all"`)
    + `lm_head` online across chunks `[a, b)` using exact KV cache + exact Holo-PPM* state carryover +
    chunk-scaled mean-damped per-row Fisher RMS preconditioning + local online RMS damping + spring decay
    to theta_0, with branchless GPU-only Frobenius trust-region clamping. Never mutates `model` parameters.
    """
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    eps = float(model.c["eps"])
    dev = ids_1d.device
    if T == 0:
        return torch.empty((0, V), dtype=torch.float32, device=dev)

    L = len(model.layers)
    n_enc = L // 2
    start_layer = max(0, min(int(dyn_cfg.get("start_layer", max(0, L - 4))), L))
    chunk = max(32, int(dyn_cfg.get("chunk", 1024)))
    lr_trunk = float(dyn_cfg.get("lr_trunk", 0.0008))
    lr_head = float(dyn_cfg.get("lr_head", 0.0030))
    dec_trunk = float(dyn_cfg.get("dec_trunk", 0.04))
    dec_head = float(dyn_cfg.get("dec_head", 0.04))
    alpha_loc = float(dyn_cfg.get("alpha_loc", 0.25))
    beta_acc = float(dyn_cfg.get("beta_acc", 0.85))
    damp_trunk = float(dyn_cfg.get("damp_trunk", 0.25))
    damp_head = float(dyn_cfg.get("damp_head", 0.50))
    max_rel_trunk = float(dyn_cfg.get("max_rel_trunk", 0.06))
    max_rel_head = float(dyn_cfg.get("max_rel_head", 0.10))
    denom_floor = float(dyn_cfg.get("denom_floor", 32.0))
    mat_subset = str(dyn_cfg.get("mat_subset", "non_stale"))
    if mat_subset == "swiglu_only":
        adapt_attrs = _ADAPT_LIN_ATTRS_SWIGLU
    elif mat_subset == "non_stale":
        adapt_attrs = _ADAPT_LIN_ATTRS_NONSTALE
    else:
        adapt_attrs = _ADAPT_LIN_ATTRS_ALL
    adapt_trunk = (start_layer < L) and (lr_trunk > 0.0)
    adapt_head = lr_head > 0.0

    if precomputed_prefix is not None:
        x_pre, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc = precomputed_prefix
    else:
        x_pre, x0, enc_outs, dk_flat, lp_flat, sink_global, sink_loc = model.hidden_prefix(
            ids_1d, cos, sin, doc_keep, cu_seqlens, max(1, T),
            stop_layer=start_layer, log_pos=log_pos, sink_local=sink_local,
        )
    dt = x_pre.dtype

    dk_np = dk_flat.detach().cpu().numpy()
    starts_np = ~dk_np
    starts_np[0] = True
    pos_s = np.flatnonzero(starts_np)
    doc_start_np = pos_s[np.cumsum(starts_np) - 1]

    mat_specs = []
    for l in range(start_layer, L):
        blk = model.layers[l]
        for attr in _ADAPT_LIN_ATTRS_GAU:
            mat_specs.append((f"L{l}.{attr}", getattr(blk, attr).weight, adapt_trunk and (attr in adapt_attrs)))
        if blk.mlp_dim > 0:
            for attr in _ADAPT_LIN_ATTRS_SWIGLU:
                mat_specs.append((f"L{l}.{attr}", getattr(blk, attr).weight, adapt_trunk and (attr in adapt_attrs)))
    mat_specs.append(("lm_head", model.lm_head.weight, adapt_head))

    W0, delta, acc_g2, w_rms, w0_norm, g2_glob, is_adapt_key, W_static_dt = _init_krause_state(
        mat_specs, dev, trunk_fisher, chunk, damp_trunk, damp_head, dt,
    )

    K_cache = {}
    V_cache = {}
    holo_states = {}
    for l in range(start_layer, L):
        blk = model.layers[l]
        K_cache[l] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
        V_cache[l] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
        holo_states[l] = None

    sched = _precompute_deep_sched(w_np, reset_np, T, chunk)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)

    for (a, b, has_reset, w_sum, eff_gate) in sched:
        is_last = b >= T
        need_grad = (not is_last) and (not has_reset) and (w_sum > 1e-6) and (adapt_trunk or adapt_head)
        ctx_mgr = torch.enable_grad() if need_grad else torch.no_grad()
        with ctx_mgr:
            w_leaf = {}
            for key, w0 in W0.items():
                if not is_adapt_key[key]:
                    w_leaf[key] = W_static_dt[key]
                else:
                    w_eff = (w0 + delta[key]).to(dt)
                    if need_grad:
                        w_eff = w_eff.detach().requires_grad_(True)
                    w_leaf[key] = w_eff

            x_c = x_pre[a:b]
            x0_c = x0[a:b]
            cos_c = cos[a:b]
            sin_c = sin[a:b]
            dk_c = dk_flat[a:b]
            lp_c = lp_flat[a:b]
            sg_c = sink_global[a:b]
            sl_c = sink_loc[a:b]

            chunk_enc = {}
            for l_prev, t_prev in enc_outs.items():
                chunk_enc[l_prev] = t_prev[a:b]

            for l in range(start_layer, L):
                blk = model.layers[l]
                sk_c = chunk_enc.get(L - 1 - l) if blk.use_skip else None
                sk_mask_c = sg_c if blk.window < 0 else sl_c
                u_c, v_c, q_c, k_c, holo_states[l] = gau_pre_chunk(
                    x_c, x0_c, sk_c,
                    blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                    w_leaf[f"L{l}.w_u"], w_leaf[f"L{l}.w_v"], w_leaf[f"L{l}.w_q"],
                    w_leaf[f"L{l}.w_k"], w_leaf[f"L{l}.w_ve"],
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    cos_c, sin_c, dk_c, lp_c, sk_mask_c,
                    blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                    blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
                    holo_state=holo_states[l],
                )
                av_c = gau_chunk_attn(q_c, k_c, v_c, K_cache[l], V_cache[l], a, dk_c, doc_start_np, blk.window)
                x_c = gau_post(
                    x_c, u_c, av_c, v_c, blk.diag_beta, w_leaf[f"L{l}.w_o"],
                    blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                )
                if blk.mlp_dim > 0:
                    hm_c = F.rms_norm(x_c.float(), (D,), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
                    g_c = F.linear(hm_c, w_leaf[f"L{l}.w_gate"])
                    up_c = F.linear(hm_c, w_leaf[f"L{l}.w_up"])
                    act_c = (F.silu(g_c.float()) * up_c.float()).to(dt)
                    o_mlp_c = F.linear(act_c, w_leaf[f"L{l}.w_down"])
                    x_c = x_c + F.rms_norm(o_mlp_c.float(), (D,), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
                if l < n_enc:
                    chunk_enc[l] = x_c

            h_c = F.rms_norm(x_c.float(), (D,), weight=model.norm, eps=eps).to(dt)
            logits_c = (h_c @ w_leaf["lm_head"].t()).float()
            out[a:b] = logits_c.detach()

            if not is_last:
                if has_reset:
                    with torch.no_grad():
                        for key in delta:
                            delta[key].zero_()
                            acc_g2[key].zero_()
                elif need_grad:
                    tgt_c = ids_1d[a + 1 : b + 1]
                    w_c = w_tgt[a + 1 : b + 1]
                    ce_c = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    loss = (ce_c * w_c).sum() / (w_sum + denom_floor)
                    loss.backward()
                    _apply_krause_step(
                        delta, acc_g2, g2_glob, w_rms, w0_norm, w_leaf,
                        lr_trunk, lr_head, dec_trunk, dec_head,
                        max_rel_trunk, max_rel_head, alpha_loc, beta_acc, eff_gate,
                    )
        del w_leaf

    return out


class _M:
    """Spec §6 model wrapper supporting IsoHomoCopyTikTok + SessionPointer + Last-SwiGLU/Deep/Head Causal TTA."""

    def __init__(
        self, model: MHGAU, tok, device, context: int, dyn_cfg=None,
        head_fisher=None, trunk_fisher=None, pointer=None, rc_bonus=None,
        dual_depth: bool = False, temp_cfg=None,
    ):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = context
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(context, r_dim, model.c["rope_theta"], device)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.head_fisher = head_fisher.to(device=device, dtype=torch.float32) if head_fisher is not None else None
        self.trunk_fisher = trunk_fisher if isinstance(trunk_fisher, dict) else None
        self.pointer = pointer
        self.rc_bonus = rc_bonus
        self.dual_depth = bool(dual_depth)
        self.temp_cfg = dict(temp_cfg) if isinstance(temp_cfg, dict) else None
        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        self._tc_enter = int(tok.token_to_id("<tool_call>")) if tok.token_to_id("<tool_call>") is not None else -1
        self._tc_leave = int(tok.token_to_id("</tool_call>")) if tok.token_to_id("</tool_call>") is not None else -1
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None

    def _apply_pointer_row(self, seq: torch.Tensor, hr: torch.Tensor, out_r: torch.Tensor) -> torch.Tensor:
        if self.pointer is None or self._tc_enter < 0 or self._tc_leave < 0:
            return out_r
        return self.pointer.apply_to_logits(
            seq, hr, out_r, self._tc_enter, self._tc_leave, self.eot_id,
            eos_id=self.eos_id, q_chunk=512, inplace=True,
        )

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
    def logits_and_h_row(self, ids_r_1d: torch.Tensor, ids_r_list: list, dyn_cfg=None, return_mid: bool = False):
        """Computes strictly-causal, stateless `(logits [T, V] fp32, h_feat [T, D or 2*D])` for a single row
        WITHOUT applying `self.pointer` (used by `_EnsembleM` to combine members before the joint pointer).
        """
        cfg = self.dyn_cfg if dyn_cfg is None else dyn_cfg
        T = int(ids_r_1d.shape[0])
        ids_r_2d = ids_r_1d.view(1, T)
        cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
        cos_r = self._rope[0].index_select(0, pos_r)
        sin_r = self._rope[1].index_select(0, pos_r)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)

        mode = str(cfg.get("mode", "head"))
        eta_sum = (
            float(cfg.get("eta_ultra", 0.0))
            + float(cfg.get("eta_fast", 0.0))
            + float(cfg.get("eta_slow", 0.0))
            + float(cfg.get("lr_head", 0.0))
            + float(cfg.get("lr_trunk", 0.0))
        )
        use_dyn = (
            bool(cfg.get("enabled", False))
            and (eta_sum > 0.0 or bool(cfg.get("force_chunk_eval", False)))
            and (mode in ("deep_tta", "last_swiglu") or T > int(cfg.get("chunk", 128)))
        )
        if not use_dyn:
            if return_mid:
                h_static, h_mid = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
            else:
                h_static = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r,
                )
                h_mid = None
            W = self.model.lm_head.weight.to(h_static.dtype)
            out_r = torch.empty((T, W.shape[0]), dtype=torch.float32, device=self.device)
            for i in range(0, T, 4096):
                out_r[i : i + 4096] = (h_static[i : i + 4096] @ W.t()).float()
            h_out = torch.cat([h_static, h_mid], dim=-1) if (return_mid and h_mid is not None) else h_static
            return out_r, h_out

        if mode == "last_swiglu" and self.model.layers[-1].mlp_dim > 0:
            profile = str(cfg.get("profile", "all_code"))
            w_np, reset_np = compute_causal_role_and_reset(ids_r_list, self._role_tbl, profile=profile)
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out_r, h_out = last_swiglu_tta_logits_row(
                self.model, ids_r_1d, cos_r, sin_r, dk_r, cu_r, lp_r, sl_r,
                w_tgt, w_np, reset_np, cfg, trunk_fisher=self.trunk_fisher,
                return_h_static=True, return_mid=return_mid,
            )
            return out_r, h_out

        if mode == "deep_tta":
            profile = str(cfg.get("profile", "all_code"))
            w_np, reset_np = compute_causal_role_and_reset(ids_r_list, self._role_tbl, profile=profile)
            w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
            out_r = deep_tta_logits_row(
                self.model, ids_r_1d, cos_r, sin_r, dk_r, cu_r, lp_r, sl_r,
                w_tgt, w_np, reset_np, cfg, trunk_fisher=self.trunk_fisher,
            )
            if return_mid:
                h_static, h_mid = self.model.hidden(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
                return out_r, torch.cat([h_static, h_mid], dim=-1)
            h_static = self.model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
            return out_r, h_static

        Wh0 = self.model.lm_head.weight.detach().float()
        w_think_ident = float(cfg.get("w_think_ident", 0.12))
        if return_mid:
            h_static, h_mid = self.model.hidden(
                ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                log_pos=lp_r, sink_local=sl_r, return_mid=True,
            )
        else:
            h_static = self.model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
            h_mid = None
        w_np, reset_np = compute_causal_role_and_reset(ids_r_list, self._role_tbl, w_think_ident=w_think_ident)
        w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
        out_r = dyn_logits_from_h_static(
            Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, cfg,
            bij_lut=self._bij_lut,
        )
        h_out = torch.cat([h_static, h_mid], dim=-1) if (return_mid and h_mid is not None) else h_static
        return out_r, h_out

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        V = self.model.lm_head.weight.shape[0]
        use_mid = self.dual_depth and (self.pointer is not None)
        outs = []
        for r in range(B):
            ids_r_1d = ids[r]
            ids_r_list = ids_cpu[r].tolist()
            out_r, h_r = self.logits_and_h_row(ids_r_1d, ids_r_list, return_mid=use_mid)
            if self.pointer is not None:
                self._apply_pointer_row(ids_r_1d, h_r, out_r)
            if self.rc_bonus is not None:
                from rendercopy import apply_bonus
                apply_bonus(ids_r_list, self.tok, out_r, self.rc_bonus, eos_id=self.eos_id, inplace=True)
            if self.temp_cfg is not None and self.temp_cfg.get("mode", "none") != "none":
                from pointer import apply_causal_temp_mix
                apply_causal_temp_mix(
                    ids_r_1d, out_r, self._tc_enter, self._tc_leave, self.eot_id,
                    self.eos_id, self.temp_cfg, inplace=True,
                )
            outs.append(out_r.view(1, T, V))
        return outs[0] if B == 1 else torch.cat(outs, dim=0)


class _EnsembleM:
    """Strictly-causal, stateless probability-space ensemble of diverse MHGAU members sharing
    `IsoHomoCopyTikTok`, composed with per-member causal TTA, a joint 2-head dual-depth 6-view
    `SessionPointer`, `<eos>`-safe `RenderCopy+User+t2`, and gated causal post-stack temperature mixing.
    """

    def __init__(
        self, members: list, tok, device, context: int, ens_w: list, ens_tau: list,
        pointer=None, rc_bonus=None, dual_depth: bool = False, temp_cfg=None,
        beta_geo: float = 0.0,
    ):
        self.members = list(members)
        self.tok = tok
        self.device = device
        self.context = int(context)
        self.bos_id = None
        self.eos_id = self.members[0].eos_id
        self.eot_id = self.members[0].eot_id
        self._is_custom = isinstance(tok, CopyTikTok)
        w_arr = [max(0.0, float(x)) for x in ens_w]
        w_sum = sum(w_arr)
        self.ens_w = [x / w_sum for x in w_arr] if w_sum > 0.0 else [1.0 / len(self.members)] * len(self.members)
        self.ens_tau = [max(0.25, float(x)) for x in ens_tau]
        self.beta_geo = min(1.0, max(0.0, float(beta_geo)))
        self.pointer = pointer
        self.rc_bonus = rc_bonus
        self.dual_depth = bool(dual_depth)
        self.temp_cfg = dict(temp_cfg) if isinstance(temp_cfg, dict) else None
        self._tc_enter = self.members[0]._tc_enter
        self._tc_leave = self.members[0]._tc_leave

    def tokenize(self, text: str):
        return self.members[0].tokenize(text)

    def token_offsets(self, text: str):
        return self.members[0].token_offsets(text)

    def detokenize(self, ids):
        return self.members[0].detokenize(ids)

    def _apply_pointer_row(self, seq: torch.Tensor, h_cat: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
        if self.pointer is None or self._tc_enter < 0 or self._tc_leave < 0:
            return log_p
        return self.pointer.apply_to_logits(
            seq, h_cat, log_p, self._tc_enter, self._tc_leave, self.eot_id,
            eos_id=self.eos_id, q_chunk=512, inplace=True,
        )

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        V = self.members[0].model.lm_head.weight.shape[0]
        need_h = self.pointer is not None
        use_mid = need_h and self.dual_depth
        b_geo = self.beta_geo
        use_arith = b_geo < 1.0 - 1e-6
        use_geo = b_geo > 1e-6
        outs = []
        for r in range(B):
            ids_r_1d = ids[r]
            ids_r_list = ids_cpu[r].tolist()
            hs = []
            log_p_arith = None
            log_p_geo = None
            for mk, wk, tk in zip(self.members, self.ens_w, self.ens_tau):
                out_k, h_k = mk.logits_and_h_row(ids_r_1d, ids_r_list, return_mid=use_mid)
                if need_h:
                    hs.append(h_k)
                else:
                    del h_k
                if wk <= 1e-9:
                    del out_k
                    continue
                if abs(tk - 1.0) > 1e-4:
                    out_k.mul_(1.0 / tk)
                out_k = F.log_softmax(out_k, dim=-1)
                if use_geo:
                    if log_p_geo is None:
                        log_p_geo = out_k * wk if use_arith else out_k.mul_(wk)
                    else:
                        log_p_geo.add_(out_k, alpha=wk)
                        if not use_arith:
                            del out_k
                if use_arith:
                    out_k.add_(math.log(wk))
                    if log_p_arith is None:
                        log_p_arith = out_k
                    else:
                        torch.logaddexp(log_p_arith, out_k, out=log_p_arith)
                        del out_k
            if use_geo:
                log_p_geo = F.log_softmax(log_p_geo, dim=-1)
                if use_arith:
                    log_p_arith.add_(math.log(1.0 - b_geo))
                    log_p_geo.add_(math.log(b_geo))
                    torch.logaddexp(log_p_arith, log_p_geo, out=log_p_arith)
                    del log_p_geo
                    log_p_ens = log_p_arith
                else:
                    log_p_ens = log_p_geo
            else:
                log_p_ens = log_p_arith
            if self.pointer is not None:
                h_cat = hs[0] if len(hs) == 1 else torch.cat(hs, dim=-1)
                del hs
                self._apply_pointer_row(ids_r_1d, h_cat, log_p_ens)
                del h_cat
            if self.rc_bonus is not None:
                from rendercopy import apply_bonus
                apply_bonus(ids_r_list, self.tok, log_p_ens, self.rc_bonus, eos_id=self.eos_id, inplace=True)
            if self.temp_cfg is not None and self.temp_cfg.get("mode", "none") != "none":
                from pointer import apply_causal_temp_mix
                apply_causal_temp_mix(
                    ids_r_1d, log_p_ens, self._tc_enter, self._tc_leave, self.eot_id,
                    self.eos_id, self.temp_cfg, inplace=True,
                )
            outs.append(log_p_ens.view(1, T, V))
        return outs[0] if B == 1 else torch.cat(outs, dim=0)


def load(out_dir, device):
    ens_path = os.path.join(out_dir, "ensemble.json")
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(ens_path):
        ecfg = json.load(open(ens_path))
        if os.path.isfile(custom_path):
            tok = CopyTikTok.load(custom_path)
        else:
            from tokenizers import Tokenizer
            tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), ecfg.get("tokenizer_path", ""))
            tok = Tokenizer.from_file(tok_path)
        members = []
        tot_dim = 0
        for m_spec in ecfg["members"]:
            m = MHGAU(m_spec["model"]).to(device)
            sd = torch.load(os.path.join(out_dir, m_spec["weights"]), map_location=device, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            tot_dim += int(m.c["hidden"])
            hf_p = os.path.join(out_dir, m_spec.get("head_fisher", ""))
            head_fisher = torch.load(hf_p, map_location=device, weights_only=True) if (m_spec.get("head_fisher") and os.path.isfile(hf_p)) else None
            tf_p = os.path.join(out_dir, m_spec.get("trunk_fisher", ""))
            trunk_fisher = torch.load(tf_p, map_location="cpu", weights_only=True) if (m_spec.get("trunk_fisher") and os.path.isfile(tf_p)) else None
            dyn_cfg = m_spec.get("dyn_eval", ecfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0}))
            members.append(_M(
                m, tok, device, int(m_spec["model"]["seq_len"]),
                dyn_cfg=dyn_cfg, head_fisher=head_fisher, trunk_fisher=trunk_fisher, pointer=None,
            ))
        dual_depth = bool(ecfg.get("dual_depth", False))
        ptr_in_dim = int(ecfg.get("ptr_in_dim", tot_dim * (2 if dual_depth else 1)))
        ptr_heads = int(ecfg.get("ptr_heads", 2))
        ptr_head_dim = int(ecfg.get("ptr_head_dim", 64))
        norm_chunk = int(ecfg.get("ptr_norm_chunk", members[0].model.c["hidden"]))
        pointer = None
        ptr_file = ecfg.get("pointer", "pointer_ens.pt")
        ptr_path = os.path.join(out_dir, ptr_file) if ptr_file else ""
        if ptr_path and os.path.isfile(ptr_path):
            from pointer import SessionPointer
            ptr_sd = torch.load(ptr_path, map_location=device, weights_only=True)
            pointer = SessionPointer(
                ptr_in_dim, ptr_sd["canon"], ptr_sd["emissions"],
                gut_flags=ptr_sd.get("gut_flags"), gut_luts=ptr_sd.get("gut_luts"),
                n_heads=ptr_heads, head_dim=ptr_head_dim, norm_chunk=norm_chunk,
            ).to(device)
            pointer.load_state_dict(ptr_sd)
            pointer.eval()
        rc_bonus = None
        rc_file = ecfg.get("rc_bonus", "rendercopy_ens.pt")
        rc_path = os.path.join(out_dir, rc_file) if rc_file else ""
        if rc_path and os.path.isfile(rc_path):
            from rendercopy import Bonus
            rc_bonus = Bonus().to(device)
            rc_bonus.load_state_dict(torch.load(rc_path, map_location=device, weights_only=True))
            rc_bonus.eval()
        return _EnsembleM(
            members, tok, device, int(ecfg.get("seq_len", members[0].context)),
            ens_w=ecfg.get("ens_w", [1.0 / len(members)] * len(members)),
            ens_tau=ecfg.get("ens_tau", [1.0] * len(members)),
            pointer=pointer,
            rc_bonus=rc_bonus,
            dual_depth=dual_depth,
            temp_cfg=ecfg.get("temp_cfg", None),
            beta_geo=float(ecfg.get("ens_beta_geo", 0.0)),
        )

    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device, weights_only=True) if os.path.isfile(fisher_path) else None
    tfisher_path = os.path.join(out_dir, "trunk_fisher.pt")
    trunk_fisher = torch.load(tfisher_path, map_location="cpu", weights_only=True) if os.path.isfile(tfisher_path) else None
    dual_depth = bool(cfg.get("dual_depth", False))
    ptr_in_dim = int(cfg.get("ptr_in_dim", int(model.c["hidden"]) * (2 if dual_depth else 1)))
    ptr_heads = int(cfg.get("ptr_heads", 2))
    ptr_head_dim = int(cfg.get("ptr_head_dim", 64))
    pointer = None
    ptr_file = cfg.get("pointer", "pointer.pt")
    ptr_path = os.path.join(out_dir, ptr_file) if ptr_file else ""
    if ptr_path and os.path.isfile(ptr_path):
        from pointer import SessionPointer
        ptr_sd = torch.load(ptr_path, map_location=device, weights_only=True)
        pointer = SessionPointer(
            ptr_in_dim, ptr_sd["canon"], ptr_sd["emissions"],
            gut_flags=ptr_sd.get("gut_flags"), gut_luts=ptr_sd.get("gut_luts"),
            n_heads=ptr_heads, head_dim=ptr_head_dim, norm_chunk=int(model.c["hidden"]),
        ).to(device)
        pointer.load_state_dict(ptr_sd)
        pointer.eval()
    rc_bonus = None
    rc_file = cfg.get("rc_bonus", "rendercopy.pt")
    rc_path = os.path.join(out_dir, rc_file) if rc_file else ""
    if rc_path and os.path.isfile(rc_path):
        from rendercopy import Bonus
        rc_bonus = Bonus().to(device)
        rc_bonus.load_state_dict(torch.load(rc_path, map_location=device, weights_only=True))
        rc_bonus.eval()
    return _M(
        model, tok, device, cfg["model"]["seq_len"],
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, trunk_fisher=trunk_fisher,
        pointer=pointer, rc_bonus=rc_bonus, dual_depth=dual_depth,
        temp_cfg=cfg.get("temp_cfg", None),
    )
