"""Orthogonal Dual-Trunk AttnRes-DeltaCopy + MultiScale-GAU Ensemble + SurfaceEmb + OOF DualPointer5V + RenderCopyV2 + 3TS DynEval:
- Member 0 (`AttnRes-DeltaCopy-16L`): `4 x [Local Copy-GAU(1024), Holo Copy-GAU(2048), NegEig-GDN + SiTU-GLU, Global-32K Copy-GAU(-1) + SiTU-GLU]`
- Member 1 (`AttnRes-MultiScale-Hybrid-16L`): `4 x [Local Copy-GAU(1024), Holo Copy-GAU(2048), Medium-Holo Copy-GAU(4096, SSMax+Recency) + SwiGLU, Global-32K Copy-GAU(-1, SSMax+Recency) + SwiGLU]`
- Compile-away 4-channel `SurfaceEmbedding`, 2-stage Wolpert OOF `DualSessionPointer5V`, `<eos>`-safe `RenderCopyV2`, and Per-Trunk 3TS Krause-RMS Spherical DynEval.

Builds-on: `sr-02/exp01-attnres-deltacopy-32k@5b57b50` (see literature `#52bb0ae`, `#99d2796`).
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

import lexical as LX
from pointer import (
    DualSessionPointer5V,
    tables as pointer_tables,
    build_zone_ids,
    call_positions,
    concat_member_hidden,
)
import rendercopy as RC
import triton_kernels as TK

BOS_ID, EOS_ID = 128000, 128001

# TrueIsoCopyTikTok (`PAT_TRUE_SYM`):
#   1. `[\r\n]+ *\p{N}{1,6}\t` collapses interior `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens,
#      preventing `\t` from absorbing Python/C/JS indentation spaces while aligning line-to-line RoPE distances.
#   2. Isolates `[\r\n]+`, `(?:\\[nrt])+`, and `(?:\\\\[nrt])+` WITHOUT greedily swallowing leading indentation spaces,
#      and mirrors ` ?["\']+` symmetrically with ` ?(?:\\["\'\\])+` and ` ?(?:\\\\["\'\\])+` so raw `("` and JSON `(\"`
#      tokenize homomorphically across `<tool_response>` and `<tool_call>` (+7.5% exact pointer matches, 3.3x faster BPE fit).
PAT_TRUE_SYM = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"\']*| ?["\']+[^\s\\\p{L}\p{N}"\']*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\'\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s"\'\\\p{L}\p{N}]+|\\+|\t+| +|\s+'
)
ISO_HOMO_COPY_BPE_PAT = PAT_TRUE_SYM
HOMO_COPY_BPE_PAT = PAT_TRUE_SYM
COPY_BPE_PAT = PAT_TRUE_SYM

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/data/train/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=768,
    d_ff=2048,
    layers=16,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    res_block=2,
    use_attn_res=True,
    bos_align=True,
    unet_skips=True,
    global_shift_nope=True,
    diag_beta_low=0.05,
    diag_beta_high=0.80,
    use_ctw_isocopy=True,
    use_holo=True,
    use_lexmix_v=True,
    use_ssmax=True,
    use_ptr_sink=True,
    use_recency=True,
    use_lexsym_init=True,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, -1, -1),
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
        valid_str = [None] * self.vocab_size
        repl_str = [""] * self.vocab_size
        for idx, b in enumerate(pb):
            repl_str[idx] = b.decode("utf-8", errors="replace")
            try:
                s_dec = b.decode("utf-8")
                char_len[idx] = len(s_dec)
                valid_str[idx] = s_dec
            except UnicodeDecodeError:
                char_len[idx] = -1
                valid_str[idx] = None
        self.char_len = char_len
        self._valid_str = valid_str
        self._repl_str = repl_str

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        if isinstance(ids, list):
            n = len(ids)
            if n == 1:
                return self._repl_str[ids[0]]
            if n == 2:
                a, b = ids[0], ids[1]
                sa = self._valid_str[a]
                if sa is not None:
                    sb = self._valid_str[b]
                    if sb is not None:
                        return sa + sb
                pb = self.pb
                return (pb[a] + pb[b]).decode("utf-8", errors="replace")
            if n == 0:
                return ""
            return self._enc.decode_bytes(ids).decode("utf-8", errors="replace")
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


def _recency_scales(seq_len: int):
    sl = float(max(1, int(seq_len)))
    return 16.0 / sl, 1.0 / (0.75 * math.log(sl + 1.0))


def gau_pre(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
    rec_lin_scale: float = 16.0 / 32768.0, rec_log_scale: float = 1.0 / 7.79792865,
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
        t_lin = (torch.exp(lp_1d) - 1.0) * float(rec_lin_scale)
        t_log = lp_1d * float(rec_log_scale)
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


def gau_post_delta(
    u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Eager/CPU fallback post-attention GAU readout returning pure sublayer delta `RMSNorm(o, ln_post)`."""
    N = av.shape[0]
    dt = av.dtype
    tot_g = G_q * g_u
    if w_ctw0 is not None and s_iso is not None and G_q == 1 and g_u == 2 and N > 0:
        av_f = av.float()
        v_f = v.float()
        e = 0.5 * torch.log((av_f * av_f).mean(dim=-1) + 1e-4)
        p0 = torch.sigmoid(F.linear(e, w_ctw0.view(KV, KV).float(), b_ctw0.float()))
        c0 = (p0 * s_iso.float().view(1, KV)).unsqueeze(-1)
        c1 = (2.0 * torch.sigmoid(F.linear(e, w_ctw1.view(KV, KV).float(), b_ctw1.float()))).unsqueeze(-1)
        db = diag_beta.view(1, KV, 2).to(dt).float()
        u_f = u.view(N, KV, 2, hd).float()
        g0 = ((u_f[:, :, 0, :] + c0) * (av_f + db[:, :, 0:1] * v_f)).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f)).to(dt)
        gated = torch.stack([g0, g1], dim=2).reshape(N, -1)
        o = F.linear(gated, wo.to(dt))
        return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)
    elif G_q == 1:
        av_eff = av.unsqueeze(2) + diag_beta.view(1, KV, g_u, 1).to(dt) * v.unsqueeze(2)
    else:
        av_e = av.view(N, KV, G_q, 1, hd).expand(N, KV, G_q, g_u, hd).reshape(N, KV, tot_g, hd)
        av_eff = av_e + diag_beta.view(1, KV, tot_g, 1).to(dt) * v.unsqueeze(2)
    o = F.linear(u * av_eff.reshape(N, -1), wo.to(dt))
    return F.rms_norm(o.float(), (o.shape[-1],), weight=ln_post, eps=eps).to(dt)


def _apply_attn_res_scaled(v: torch.Tensor, res_norm: torch.Tensor, res_proj: torch.Tensor, eps: float) -> torch.Tensor:
    """Kimi-K3 Scale-Matched Block Attention Residuals (`weights = K * softmax(scores)`).
    At `res_proj == 0` step-0 initialization, `weights == 1.0` across all `K` slots (`h_res == v.sum(dim=1)`).
    """
    N, K, D = v.shape
    if K == 1 or res_norm is None or res_proj is None:
        return v[:, 0, :] if K == 1 else v.sum(dim=1)
    dt = v.dtype
    if TK._use_triton(v) and dt == torch.bfloat16:
        k_norm = TK.fused_rms_norm(v.reshape(N * K, D), res_norm, eps).view(N, K, D)
    else:
        k_norm = F.rms_norm(v.float(), (D,), weight=res_norm.float(), eps=eps).to(dt)
    scores = torch.matmul(k_norm.float(), res_proj.float())
    weights = float(K) * torch.softmax(scores, dim=-1)
    return torch.bmm(weights.unsqueeze(1), v.float()).squeeze(1).to(dt)


class SiTUGLU(nn.Module):
    """Gated FFN supporting both `SiTU` (`phi(x) = x * sigmoid(b1 * x) * tanh(b2 * x)`) and `SwiGLU` (`silu`) + annealed dropout."""

    def __init__(self, c: dict):
        super().__init__()
        self.D = int(c["hidden"])
        self.d_ff = int(c.get("d_ff", 2048))
        self.eps = float(c["eps"])
        self.act_type = str(c.get("ffn_act", "situ")).lower()
        self.beta1 = float(c.get("situ_beta1", 4.0))
        self.beta2 = float(c.get("situ_beta2", 25.0))
        self.cur_dropout = 0.0
        self.w_gate = nn.Linear(self.D, self.d_ff, bias=False)
        self.w_up = nn.Linear(self.D, self.d_ff, bias=False)
        self.w_down = nn.Linear(self.d_ff, self.D, bias=False)
        self.pre_ln = nn.Parameter(torch.ones(self.D))
        self.post_ln = nn.Parameter(torch.ones(self.D))

    def _act(self, gu: torch.Tensor) -> torch.Tensor:
        if self.act_type == "silu":
            g, u = gu.split(self.d_ff, dim=-1)
            out = (F.silu(g.float()) * u.float()).to(gu.dtype)
        else:
            out = TK.fused_situ_glu(gu, self.beta1, self.beta2)
        if self.training and self.cur_dropout > 0.0:
            out = F.dropout(out, p=self.cur_dropout, training=True)
        return out

    def forward_delta(self, x_mid: torch.Tensor, W_gu_bf16=None, W_down_bf16=None, direct_leaf: bool = False) -> torch.Tensor:
        dt = x_mid.dtype
        if W_gu_bf16 is not None and W_down_bf16 is not None and dt == torch.bfloat16:
            h = TK.fused_rms_norm(x_mid, self.pre_ln, self.eps)
            gu_params = () if direct_leaf else (self.w_gate.weight, self.w_up.weight)
            dn_params = () if direct_leaf else (self.w_down.weight,)
            gu = TK._PackedLinearFn.apply(h, W_gu_bf16, direct_leaf, (self.d_ff, self.d_ff), *gu_params)
            act = self._act(gu)
            o = TK._PackedLinearFn.apply(act, W_down_bf16, direct_leaf, (self.D,), *dn_params)
            return TK.fused_rms_norm(o, self.post_ln, self.eps)
        h = F.rms_norm(x_mid.float(), (self.D,), weight=self.pre_ln.float(), eps=self.eps).to(dt)
        gu = torch.cat([F.linear(h, self.w_gate.weight.to(dt)), F.linear(h, self.w_up.weight.to(dt))], dim=-1)
        act = self._act(gu)
        o = F.linear(act, self.w_down.weight.to(dt))
        return F.rms_norm(o.float(), (self.D,), weight=self.post_ln.float(), eps=self.eps).to(dt)


def gdn_chunk_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_step: torch.Tensor,
    beta: torch.Tensor,
    doc_id_2d: torch.Tensor,
) -> torch.Tensor:
    """Chunk-64 WY Gated-DeltaNet with `allow_neg_eigval=True` (`beta in (0, 2)`) and exact `<eos>` isolation.
    Inputs: `q, k, v` `[B, T, H, hd]`, `g_step <= 0` `[B, T, H]`, `beta` `[B, T, H]`, `doc_id_2d` `[B, T]` int32.
    """
    B, T_row, H, hd = q.shape
    dt = q.dtype
    if T_row == 0:
        return q.new_empty((0, H * hd))
    C = 64
    pad = (C - (T_row % C)) % C
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        g_step = F.pad(g_step, (0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
        neg_ids = (-1 - torch.arange(pad, dtype=torch.int32, device=q.device)).unsqueeze(0).expand(B, pad)
        doc_id_2d = torch.cat([doc_id_2d.to(torch.int32), neg_ids], dim=1)

    T_pad = q.shape[1]
    NC = T_pad // C
    q_c = q.view(B, NC, C, H, hd).permute(0, 3, 1, 2, 4).contiguous()
    k_c = k.view(B, NC, C, H, hd).permute(0, 3, 1, 2, 4).contiguous()
    v_c = v.view(B, NC, C, H, hd).permute(0, 3, 1, 2, 4).contiguous()
    g_raw = g_step.float().clamp(min=-20.0, max=0.0).view(B, NC, C, H).permute(0, 3, 1, 2).contiguous()
    beta_c = beta.float().view(B, NC, C, H).permute(0, 3, 1, 2).contiguous()
    d_c = doc_id_2d.to(torch.int32).view(B, NC, C).contiguous()

    same_doc = d_c.unsqueeze(-1) == d_c.unsqueeze(-2)
    tril_same = torch.tril(same_doc).unsqueeze(1)
    strict_same = torch.tril(same_doc, diagonal=-1).unsqueeze(1)

    g_cum = torch.matmul(tril_same.to(torch.float32), g_raw.unsqueeze(-1)).squeeze(-1)
    g_pair = torch.where(tril_same, (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0), 0.0)
    gamma = torch.where(tril_same, torch.exp(g_pair), 0.0)
    gamma_strict = torch.where(strict_same, gamma, 0.0)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2)).float()
    eye = torch.eye(C, dtype=torch.float32, device=q.device)
    A = eye + beta_c.unsqueeze(-1) * gamma_strict * kk

    rhs_v = beta_c.unsqueeze(-1) * v_c.float()
    rhs_k = beta_c.unsqueeze(-1) * torch.exp(g_cum.clamp(max=0.0)).unsqueeze(-1) * k_c.float()
    uw = torch.linalg.solve_triangular(A, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True)
    u_c = uw[..., :hd].to(dt)
    w_c = uw[..., hd:].to(dt)

    q_scaled = (q_c.float() * (hd ** -0.5)).to(dt)
    o_inter, v_new = TK.gdn_chunk_scan(q_scaled, k_c, w_c, u_c, g_cum, d_c)
    qk = torch.matmul(q_scaled, k_c.transpose(-1, -2)).float()
    attn = (qk * gamma).to(dt)
    o_c = o_inter + torch.matmul(attn, v_new)

    o_pad = o_c.permute(0, 2, 3, 1, 4).reshape(B, T_pad, H * hd)
    if pad > 0:
        o_pad = o_pad[:, :T_row, :]
    return o_pad.reshape(B * T_row, H * hd)


class NegEigGDNLayer(nn.Module):
    """Negative-Eigenvalue Householder Gated-DeltaNet (`beta in (0, 2)`) + 4-tap Doc-ShortConv + `LexMix-V` + `SiTU-GLU`."""

    layer_type = "gdn"

    def __init__(self, c: dict, layer_idx: int, has_ffn: bool = True):
        super().__init__()
        D, H, hd = int(c["hidden"]), int(c["heads"]), int(c["head_dim"])
        veg_dim = min(int(c.get("ve_gate_dim", 32)), D)
        E = H * hd
        self.layer_idx = layer_idx
        self.D, self.H, self.KV, self.hd = D, H, H, hd
        self.E = self.EQ = self.EKV = E
        self.veg_dim = veg_dim
        self.eps = float(c["eps"])
        self.window = -1
        self.do_shift = False
        self.use_holo = False
        self.use_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)
        self.use_attn_res = bool(c.get("use_attn_res", True)) and (layer_idx > 0)

        self.q_proj = nn.Linear(D, E, bias=False)
        self.k_proj = nn.Linear(D, E, bias=False)
        self.v_proj = nn.Linear(D, E, bias=False)
        self.g_proj = nn.Linear(D, E, bias=False)
        self.o_proj = nn.Linear(E, D, bias=False)
        self.w_ve = nn.Linear(D, E, bias=False)

        self.a_proj = nn.Linear(D, H, bias=False)
        self.b_proj = nn.Linear(D, H, bias=False)
        self.A_log = nn.Parameter(torch.zeros(H))
        self.dt_bias = nn.Parameter(torch.ones(H))
        self.b_bias = nn.Parameter(torch.full((H,), -1.0))
        self.conv_w = nn.Parameter(torch.zeros(3 * E, 4))
        self.ve_gate = nn.Parameter(torch.zeros(H * veg_dim))
        self.o_norm = nn.Parameter(torch.ones(E))

        self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
        self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
        if self.use_skip:
            self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
        else:
            self.register_parameter("skip_scale", None)
        if self.use_attn_res:
            self.res_norm = nn.Parameter(torch.ones(D))
            self.res_proj = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("res_norm", None)
            self.register_parameter("res_proj", None)

        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gdn_layernorm = nn.Parameter(torch.ones(D))
        self.ffn = SiTUGLU(c) if has_ffn else None

    def _make_init_stats(self):
        a_init = torch.linspace(1.0, 16.0, steps=self.H, dtype=torch.float32).log()
        dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), steps=self.H, dtype=torch.float32))
        dt_b = dt + torch.log(-torch.expm1(-dt))
        return a_init, dt_b

    def forward_attn_delta(
        self,
        h: torch.Tensor,
        ve_slice: torch.Tensor,
        doc_id_flat: torch.Tensor,
        sink_mask_flat: torch.Tensor,
        n_seqs: int,
        W_qkvg_bf16=None,
        W_o_bf16=None,
        direct_leaf: bool = False,
    ) -> torch.Tensor:
        N, D = h.shape
        dt = h.dtype
        B = max(1, int(n_seqs)) if N > 0 else 1
        if N > 0 and N % B != 0:
            B = 1
        T_row = N // B if N > 0 else 0

        if W_qkvg_bf16 is not None and dt == torch.bfloat16:
            qkvg_params = () if direct_leaf else (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight)
            qkvg = TK._PackedLinearFn.apply(h, W_qkvg_bf16, direct_leaf, (self.E, self.E, self.E, self.E), *qkvg_params)
        else:
            qkvg = torch.cat(
                [
                    F.linear(h, self.q_proj.weight.to(dt)),
                    F.linear(h, self.k_proj.weight.to(dt)),
                    F.linear(h, self.v_proj.weight.to(dt)),
                    F.linear(h, self.g_proj.weight.to(dt)),
                ],
                dim=-1,
            )

        qkv_raw, g_out = qkvg[:, : 3 * self.E], qkvg[:, 3 * self.E :]
        qkv_conv = TK.doc_shortconv4_silu(qkv_raw, self.conv_w, doc_id_flat)
        q_raw, k_raw, v_raw = qkv_conv.split(self.E, dim=-1)

        sig_ve = torch.sigmoid(F.linear(h[:, : self.veg_dim].float(), self.ve_gate.view(self.H, self.veg_dim)))
        g_ve = (2.0 * sig_ve).to(dt).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig_ve)).to(dt).unsqueeze(-1)
        v_mix = (g_vr * v_raw.view(N, self.H, self.hd) + g_ve * ve_slice.view(N, self.H, self.hd)).reshape(N, self.E)

        q_l2 = F.normalize(q_raw.view(N, self.H, self.hd).float(), p=2.0, dim=-1, eps=1e-6).to(dt)
        k_l2 = F.normalize(k_raw.view(N, self.H, self.hd).float(), p=2.0, dim=-1, eps=1e-6).to(dt)

        a_lin = F.linear(h.float(), self.a_proj.weight.float())
        b_lin = F.linear(h.float(), self.b_proj.weight.float())
        g_step = -torch.exp(self.A_log.float()).unsqueeze(0) * F.softplus(a_lin + self.dt_bias.float().unsqueeze(0))
        beta = 2.0 * torch.sigmoid(b_lin + self.b_bias.float().unsqueeze(0))

        if sink_mask_flat is not None and N > 0:
            sm = sink_mask_flat.reshape(N, 1)
            v_mix = torch.where(sm, torch.zeros_like(v_mix), v_mix)
            beta = torch.where(sm, torch.zeros_like(beta), beta)
            g_step = torch.where(sm, torch.zeros_like(g_step), g_step)

        o_rec = gdn_chunk_core(
            q_l2.view(B, T_row, self.H, self.hd),
            k_l2.view(B, T_row, self.H, self.hd),
            v_mix.view(B, T_row, self.H, self.hd),
            g_step.view(B, T_row, self.H),
            beta.view(B, T_row, self.H),
            doc_id_flat.view(B, T_row) if N > 0 else doc_id_flat.view(1, 0),
        )
        o_normed = (
            F.rms_norm(o_rec.view(N, self.H, self.hd).float(), (self.hd,), eps=self.eps).reshape(N, self.E)
            * self.o_norm.float().unsqueeze(0)
            * F.silu(g_out.float())
        ).to(dt)

        if W_o_bf16 is not None and dt == torch.bfloat16:
            o_params = () if direct_leaf else (self.o_proj.weight,)
            o = TK._PackedLinearFn.apply(o_normed, W_o_bf16, direct_leaf, (D,), *o_params)
            return TK.fused_rms_norm(o, self.post_gdn_layernorm, self.eps)
        o = F.linear(o_normed, self.o_proj.weight.to(dt))
        return F.rms_norm(o.float(), (D,), weight=self.post_gdn_layernorm.float(), eps=self.eps).to(dt)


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

    layer_type = "gau"

    def __init__(self, c: dict, layer_idx: int, has_ffn: bool = False):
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
        self.rec_lin_scale, self.rec_log_scale = _recency_scales(c.get("seq_len", 32768))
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
        self.use_attn_res = bool(c.get("use_attn_res", True)) and (layer_idx > 0)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and ((layer_idx % 4) >= 1 or self.window < 0 or self.window >= 2048)
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.use_ssmax = bool(c.get("use_ssmax", False)) and (self.window < 0 or self.window >= 4096)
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
        if self.use_attn_res:
            self.res_norm = nn.Parameter(torch.ones(D))
            self.res_proj = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("res_norm", None)
            self.register_parameter("res_proj", None)
        self.ffn = SiTUGLU(c) if has_ffn else None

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

    def forward_delta(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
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
            self.rec_lin_scale, self.rec_log_scale,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        return gau_post_delta(
            u, av, v, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )

    def forward(self, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int):
        return x + self.forward_delta(x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen)


class MHGAU(nn.Module):
    """AttnRes-DeltaCopy Hybrid Trunk: Scale-Matched Block `AttnRes` + `NegEig-GDN` + SM90 `Copy-GAU` + `SiTU-GLU`."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        V, D, L = int(c["vocab"]), int(c["hidden"]), int(c["layers"])
        self.use_attn_res = bool(c.get("use_attn_res", True))
        self.res_block = max(1, int(c.get("res_block", 2)))

        ltypes = c.get("layer_types")
        if not ltypes:
            ltypes = [("gdn" if (i % 4 == 2) else "gau") for i in range(L)]
        ffn_set = set(c.get("ffn_layers", [i for i in range(L) if (i % 4) in (2, 3)]))

        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        blocks = []
        for i in range(L):
            lt = str(ltypes[i % len(ltypes)]).lower()
            has_ffn = i in ffn_set
            if lt == "gdn":
                blocks.append(NegEigGDNLayer(c, i, has_ffn=has_ffn))
            else:
                blocks.append(MHGAULayer(c, i, has_ffn=has_ffn))
        self.layers = nn.ModuleList(blocks)
        if self.use_attn_res:
            self.final_res_norm = nn.Parameter(torch.ones(D))
            self.final_res_proj = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("final_res_norm", None)
            self.register_parameter("final_res_proj", None)
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self.reset_parameters()

    def set_surface_rows(self, rows: torch.Tensor):
        self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long) if rows is not None else None

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None:
            return LX.embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is None:
            return
        all_ids = torch.arange(self.embed.num_embeddings, device=self.embed.weight.device, dtype=torch.long)
        folded = LX.embed(all_ids, self.embed.weight, self.surface_rows)
        self.embed.weight.copy_(folded)
        self.surface_rows = None

    def set_dropout(self, p: float):
        p_val = max(0.0, float(p))
        for blk in self.layers:
            if blk.ffn is not None:
                blk.ffn.cur_dropout = p_val

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def _refresh_packed_bf16(self):
        with torch.no_grad():
            D = self.c["hidden"]
            L = len(self.layers)
            EKV = self.layers[0].EKV
            dev = self.embed.weight.device
            if self._packed_ws is None:
                layer_views = []
                ffn_views = []
                for blk in self.layers:
                    if blk.layer_type == "gau":
                        EU, EQ = blk.EU, blk.EQ
                        layer_views.append((
                            torch.empty((EU + EKV + EQ + EKV, D), dtype=torch.bfloat16, device=dev),
                            torch.empty((D, EU), dtype=torch.bfloat16, device=dev),
                        ))
                    else:
                        E = blk.E
                        layer_views.append((
                            torch.empty((4 * E, D), dtype=torch.bfloat16, device=dev),
                            torch.empty((D, E), dtype=torch.bfloat16, device=dev),
                        ))
                    if blk.ffn is not None:
                        dff = blk.ffn.d_ff
                        ffn_views.append((
                            torch.empty((2 * dff, D), dtype=torch.bfloat16, device=dev),
                            torch.empty((D, dff), dtype=torch.bfloat16, device=dev),
                        ))
                    else:
                        ffn_views.append(None)
                self._packed_ws = {
                    "w_ve_all": torch.empty((L * EKV, D), dtype=torch.bfloat16, device=dev),
                    "w_ve_params": tuple(blk.w_ve.weight for blk in self.layers),
                    "layer_views": layer_views,
                    "ffn_views": ffn_views,
                }
            ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            for i, blk in enumerate(self.layers):
                w_ve_all[i * EKV : (i + 1) * EKV].copy_(blk.w_ve.weight)
                if blk.layer_type == "gau":
                    w_uvqk, w_o = ws["layer_views"][i]
                    EU, EQ = blk.EU, blk.EQ
                    w_uvqk[:EU].copy_(blk.w_u.weight)
                    w_uvqk[EU : EU + EKV].copy_(blk.w_v.weight)
                    w_uvqk[EU + EKV : EU + EKV + EQ].copy_(blk.w_q.weight)
                    w_uvqk[EU + EKV + EQ :].copy_(blk.w_k.weight)
                    w_o.copy_(blk.w_o.weight)
                else:
                    w_qkvg, w_o_gdn = ws["layer_views"][i]
                    E = blk.E
                    w_qkvg[:E].copy_(blk.q_proj.weight)
                    w_qkvg[E : 2 * E].copy_(blk.k_proj.weight)
                    w_qkvg[2 * E : 3 * E].copy_(blk.v_proj.weight)
                    w_qkvg[3 * E :].copy_(blk.g_proj.weight)
                    w_o_gdn.copy_(blk.o_proj.weight)
                if blk.ffn is not None:
                    w_gu, w_dn = ws["ffn_views"][i]
                    dff = blk.ffn.d_ff
                    w_gu[:dff].copy_(blk.ffn.w_gate.weight)
                    w_gu[dff:].copy_(blk.ffn.w_up.weight)
                    w_dn.copy_(blk.ffn.w_down.weight)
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
        if self.final_res_norm is not None:
            self.final_res_norm.fill_(1.0)
            self.final_res_proj.zero_()
        self.norm.fill_(1.0)

        for blk in self.layers:
            if blk.res_norm is not None:
                blk.res_norm.fill_(1.0)
                blk.res_proj.zero_()
            blk.resid_scale.fill_(1.1)
            blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            blk.input_layernorm.fill_(1.0)

            if blk.layer_type == "gau":
                for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.ve_gate.zero_()
                blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
                blk.q_norm.fill_(1.0)
                blk.k_norm.fill_(1.0)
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
                blk.post_gau_layernorm.fill_(1.0)
            else:
                for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.g_proj, blk.o_proj, blk.w_ve, blk.a_proj, blk.b_proj):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                a_init, dt_b = blk._make_init_stats()
                blk.A_log.copy_(a_init.to(blk.A_log.device, dtype=blk.A_log.dtype))
                blk.dt_bias.copy_(dt_b.to(blk.dt_bias.device, dtype=blk.dt_bias.dtype))
                blk.b_bias.fill_(-1.0)
                cw = tn(blk.conv_w.shape) * 0.02
                cw[:, 3] += 1.0
                blk.conv_w.copy_(cw.to(blk.conv_w.dtype))
                blk.ve_gate.zero_()
                blk.o_norm.fill_(1.0)
                blk.post_gdn_layernorm.fill_(1.0)

            if blk.ffn is not None:
                for lin in (blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down):
                    lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
                blk.ffn.pre_ln.fill_(1.0)
                blk.ffn.post_ln.fill_(1.0)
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
        bf16_layer_views=None, bf16_ffn_views=None, w_ve_all_leaf=None,
        n_seqs: int = 1,
    ):
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed_tokens(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        doc_id_flat = (
            torch.cumsum(sink_global.to(torch.int32), dim=0)
            if ids_flat.numel() > 0
            else torch.zeros(0, dtype=torch.int32, device=ids_flat.device)
        )

        L = len(self.layers)
        eps = float(self.c["eps"])
        n_enc = L // 2
        res_blk = self.res_block
        use_ar = self.use_attn_res

        use_triton_fast = (
            L > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers if blk.layer_type == "gau")
        )
        if use_triton_fast:
            direct_leaf = (bf16_layer_views is not None) and (w_ve_all_leaf is not None)
            if direct_leaf:
                w_ve_all = w_ve_all_leaf
                w_ve_params = ()
                l_views = bf16_layer_views
                f_views = bf16_ffn_views
            else:
                if torch.is_grad_enabled() or self._ws_dirty or self._packed_ws is None:
                    ws = self._refresh_packed_bf16()
                else:
                    ws = self._packed_ws
                w_ve_all = ws["w_ve_all"]
                w_ve_params = ws["w_ve_params"]
                l_views = ws["layer_views"]
                f_views = ws["ffn_views"]

            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, eps)
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, self.layers[0].EKV, direct_leaf, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None, L]
            skips = []

            if use_ar:
                block_residual = raw.unsqueeze(1)
                prefix_sum = None
            else:
                x_cur = raw

            for i, blk in enumerate(self.layers):
                if use_ar:
                    if i > 0 and (i % res_blk == 0):
                        block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
                        prefix_sum = None
                    v_slots = block_residual if prefix_sum is None else torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
                    x_agg = _apply_attn_res_scaled(v_slots, blk.res_norm, blk.res_proj, eps)
                else:
                    x_agg = x_cur

                sk = skips.pop() if (blk.use_skip and skips) else None
                h = TK.fused_gg_res_mix_norm(
                    x_agg, x0, sk,
                    blk.resid_scale, blk.x0_scale,
                    blk.skip_scale if sk is not None else None,
                    blk.input_layernorm, blk.eps,
                )

                if blk.layer_type == "gau":
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    W_uvqk_l, W_o_l = l_views[i]
                    proj, q, k, v = TK._GGPreFn.apply(
                        h,
                        ve_all,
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
                        blk.rec_lin_scale, blk.rec_log_scale,
                    )
                    av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                    delta_attn = TK._GGPostDeltaFn.apply(
                        proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )
                else:
                    W_qkvg_l, W_o_gdn_l = l_views[i]
                    ve_slice = TK._VESliceFn.apply(
                        ve_all,
                        ve_all_det, dve_box, blk.layer_idx, blk.EKV,
                    )
                    delta_attn = blk.forward_attn_delta(
                        h, ve_slice, doc_id_flat, sink_global, n_seqs,
                        W_qkvg_bf16=W_qkvg_l, W_o_bf16=W_o_gdn_l, direct_leaf=direct_leaf,
                    )

                if blk.ffn is not None:
                    W_gu_l, W_dn_l = f_views[i]
                    delta_ffn = blk.ffn.forward_delta(
                        x_agg + delta_attn, W_gu_bf16=W_gu_l, W_down_bf16=W_dn_l, direct_leaf=direct_leaf,
                    )
                    delta_layer = delta_attn + delta_ffn
                else:
                    delta_layer = delta_attn

                if i < n_enc:
                    skips.append(x_agg + delta_layer)

                if use_ar:
                    prefix_sum = delta_layer if prefix_sum is None else (prefix_sum + delta_layer)
                else:
                    x_cur = x_agg + delta_layer

            if use_ar:
                if prefix_sum is not None:
                    block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
                x_final = _apply_attn_res_scaled(block_residual, self.final_res_norm, self.final_res_proj, eps)
            else:
                x_final = x_cur
            return TK.fused_rms_norm(x_final, self.norm, eps)

        x0 = rms_norm(raw, self.emb_norm, eps)
        skips = []
        if use_ar:
            block_residual = raw.unsqueeze(1)
            prefix_sum = None
        else:
            x_cur = raw

        for i, blk in enumerate(self.layers):
            if use_ar:
                if i > 0 and (i % res_blk == 0):
                    block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
                    prefix_sum = None
                v_slots = block_residual if prefix_sum is None else torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
                x_agg = _apply_attn_res_scaled(v_slots, blk.res_norm, blk.res_proj, eps)
            else:
                x_agg = x_cur

            sk = skips.pop() if (blk.use_skip and skips) else None
            if blk.layer_type == "gau":
                sk_mask = sink_global if blk.window < 0 else sink_loc
                delta_attn = blk.forward_delta(x_agg, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            else:
                x_in = x_agg * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
                if sk is not None:
                    x_in = x_in + sk * blk.skip_scale.to(dt)
                h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm.float(), eps=blk.eps).to(dt)
                ve_slice = F.linear(x0, blk.w_ve.weight.to(dt))
                delta_attn = blk.forward_attn_delta(h, ve_slice, doc_id_flat, sink_global, n_seqs)

            if blk.ffn is not None:
                delta_layer = delta_attn + blk.ffn.forward_delta(x_agg + delta_attn)
            else:
                delta_layer = delta_attn

            if i < n_enc:
                skips.append(x_agg + delta_layer)

            if use_ar:
                prefix_sum = delta_layer if prefix_sum is None else (prefix_sum + delta_layer)
            else:
                x_cur = x_agg + delta_layer

        if use_ar:
            if prefix_sum is not None:
                block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
            x_final = _apply_attn_res_scaled(block_residual, self.final_res_norm, self.final_res_proj, eps)
        else:
            x_final = x_cur
        return rms_norm(x_final, self.norm, eps)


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
            Wh_dt = Wh.to(dt)
            h_c = h_static[a:b]
            logits_c = (h_c @ Wh_dt.t()).float()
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

    Wh0_c = Wh0.contiguous()
    Wh0_dt = Wh0_c.to(dt)
    r0_head = torch.linalg.vector_norm(Wh0_c, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = Wh0_c / r0_head
    W_cur_dt = Wh0_dt.clone()

    use_u = eta_u > 0.0
    use_f = eta_f > 0.0
    use_s = eta_s > 0.0
    delta_u = torch.zeros_like(Wh0_c) if use_u else None
    delta_f = torch.zeros_like(Wh0_c) if use_f else None
    delta_s = torch.zeros_like(Wh0_c) if use_s else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = (head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)).contiguous()

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        h_c = h_static[a:b]
        logits_c = torch.mm(h_c, W_cur_dt.t()).float()
        out[a:b] = logits_c
        if b >= T:
            break

        if has_rst and not do_upd:
            if delta_u is not None:
                delta_u.zero_()
            if delta_f is not None:
                delta_f.zero_()
            if delta_s is not None:
                delta_s.zero_()
            acc_g2.zero_()
            W_cur_dt.copy_(Wh0_dt)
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

        g_raw = torch.mm(dl.to(dt).t(), h_c)
        h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
        TK.sph_3ts_step_inplace(
            g_raw,
            Wh0_c,
            w0_unit,
            r0_head,
            r0_step,
            phi_prior,
            h_rms,
            acc_g2,
            delta_u,
            delta_f,
            delta_s,
            W_cur_dt,
            inv_D,
            sat_scale,
            step_clip_rel,
            max_rel_tan,
            max(0.0, 1.0 - dec_u * eff_gate),
            eta_u,
            max(0.0, 1.0 - dec_f * eff_gate),
            eta_f,
            max(0.0, 1.0 - dec_s * eff_gate),
            eta_s,
            has_rst,
        )

    return out


class _M:
    """Spec §6 model wrapper supporting 1-or-N Trunk Probability Ensemble + Per-Trunk 3TS DynEval + DualPointer5V + RenderCopyV2."""

    def __init__(
        self,
        models,
        tok,
        device,
        context: int,
        member_weights=None,
        dyn_cfg=None,
        head_fishers=None,
        pointer=None,
        rc_bonus=None,
    ):
        if isinstance(models, MHGAU):
            models = [models]
        self.models = list(models)
        self.model = self.models[0]
        self.tok = tok
        self.device = device
        self.context = int(context)
        n_m = len(self.models)
        if member_weights is None or len(member_weights) != n_m:
            w_raw = [1.0 / float(max(1, n_m))] * n_m
        else:
            s_w = sum(max(1e-8, float(w)) for w in member_weights)
            w_raw = [max(1e-8, float(w)) / s_w for w in member_weights]
        self.member_weights = w_raw
        self.log_member_weights = [math.log(w) for w in w_raw]

        m0 = self.model
        self.bos_id = int(m0.c.get("bos_id", BOS_ID)) if bool(m0.c.get("bos_align", False)) else None
        self.eos_id = int(m0.c.get("eos_id", EOS_ID))
        self._is_custom = isinstance(tok, CopyTikTok)
        if self._is_custom:
            self.tokenize = tok.encode
            self.token_offsets = tok.token_offsets
            self.detokenize = tok.decode

        self._ropes = [
            rope_tables(
                self.context,
                int(m.c.get("rope_dim", m.c["head_dim"] // 2)),
                m.c["rope_theta"],
                device,
            )
            for m in self.models
        ]
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        if head_fishers is None:
            self.head_fishers = [None] * n_m
        elif isinstance(head_fishers, torch.Tensor):
            self.head_fishers = [head_fishers.to(device=device, dtype=torch.float32)] + [None] * (n_m - 1)
        else:
            self.head_fishers = [
                hf.to(device=device, dtype=torch.float32) if hf is not None else None
                for hf in head_fishers
            ]

        V = int(m0.c["vocab"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, m0.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(m0.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        _, bij_np, _, _ = build_transducer_conjugate_tables(tok, V)
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None

        self.pointer = pointer
        self.rc_bonus = rc_bonus
        self._zids = build_zone_ids(tok) if self._is_custom else {
            "eos": self.eos_id, "eot": self.eot_id, "tc_enter": -1, "tc_leave": -1
        }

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

    def _apply_pointer_and_rendercopy(self, ids_r_1d: torch.Tensor, ids_r_list: list, h_list: list, out_r: torch.Tensor) -> torch.Tensor:
        if self.pointer is not None and ids_r_1d.numel() > 0:
            pos_tc = call_positions(
                ids_r_1d,
                self._zids["tc_enter"],
                self._zids["tc_leave"],
                self._zids["eot"],
                self._zids["eos"],
            )
            if pos_tc.numel() > 0:
                h_cat = concat_member_hidden(h_list)
                state = self.pointer.prepare(ids_r_1d, h_cat)
                for q0 in range(0, pos_tc.numel(), 256):
                    p_sub = pos_tc[q0:q0 + 256]
                    out_r[p_sub] = self.pointer(ids_r_1d, h_cat, p_sub, out_r.index_select(0, p_sub), state)
        if self.rc_bonus is not None and self._is_custom and len(ids_r_list) > 0:
            out_r = RC.apply_bonus(ids_r_list, self.tok, out_r, self.rc_bonus)
        return out_r

    @torch.no_grad()
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context

        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        n_m = len(self.models)
        V = int(self.model.lm_head.weight.shape[0])

        # Fast batched static path when single trunk and no session-level pointer/rendercopy/dyn_eval
        if (not use_dyn) and n_m == 1 and self.pointer is None and self.rc_bonus is None:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._ropes[0][0].index_select(0, pos_ids)
            sin = self._ropes[0][1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local, n_seqs=B)
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, V, dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            return out.view(B, T, V)

        Wh0_list = [m.lm_head.weight.detach().float() for m in self.models] if use_dyn else None
        w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
        outs = []
        for r in range(B):
            ids_r_2d = ids[r:r + 1]
            ids_r_1d = ids_r_2d.reshape(-1)
            ids_r_list = ids_cpu[r].tolist()
            cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)

            h_list = []
            for m, (rcos, rsin) in zip(self.models, self._ropes):
                cos_r = rcos.index_select(0, pos_r)
                sin_r = rsin.index_select(0, pos_r)
                hm = m.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r, n_seqs=1)
                h_list.append(hm)

            if use_dyn:
                w_np, reset_np = compute_causal_role_and_reset(
                    ids_r_list, self._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
                if n_m == 1:
                    out_r = dyn_logits_from_h_static(
                        Wh0_list[0], h_list[0], ids_r_1d, w_tgt, w_np, reset_np, self.head_fishers[0], self.dyn_cfg,
                        bij_lut=self._bij_lut,
                    )
                else:
                    out_r = None
                    for m_i in range(n_m):
                        lg_m = dyn_logits_from_h_static(
                            Wh0_list[m_i], h_list[m_i], ids_r_1d, w_tgt, w_np, reset_np, self.head_fishers[m_i], self.dyn_cfg,
                            bij_lut=self._bij_lut,
                        )
                        lw_m = self.log_member_weights[m_i]
                        for c0 in range(0, T, 4096):
                            c1 = min(T, c0 + 4096)
                            lp_c = F.log_softmax(lg_m[c0:c1], dim=-1) + lw_m
                            if m_i == 0:
                                lg_m[c0:c1] = lp_c
                            else:
                                out_r[c0:c1] = torch.logaddexp(out_r[c0:c1], lp_c)
                        if m_i == 0:
                            out_r = lg_m
                        else:
                            del lg_m
            else:
                out_r = torch.empty(T, V, dtype=torch.float32, device=self.device)
                if n_m == 1:
                    W0 = self.models[0].lm_head.weight.to(h_list[0].dtype)
                    for c0 in range(0, T, 4096):
                        c1 = min(T, c0 + 4096)
                        out_r[c0:c1] = (h_list[0][c0:c1] @ W0.t()).float()
                else:
                    W_dt = [m.lm_head.weight.to(hm.dtype) for m, hm in zip(self.models, h_list)]
                    for c0 in range(0, T, 4096):
                        c1 = min(T, c0 + 4096)
                        acc_c = None
                        for m_i in range(n_m):
                            lg_c = (h_list[m_i][c0:c1] @ W_dt[m_i].t()).float()
                            lp_c = F.log_softmax(lg_c, dim=-1) + self.log_member_weights[m_i]
                            acc_c = lp_c if acc_c is None else torch.logaddexp(acc_c, lp_c)
                        out_r[c0:c1] = acc_c

            out_r = self._apply_pointer_and_rendercopy(ids_r_1d, ids_r_list, h_list, out_r)
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    members_spec = cfg.get("members")
    models = []
    member_weights = []
    head_fishers = []
    if members_spec:
        for idx, mspec in enumerate(members_spec):
            m = MHGAU(mspec["config"]).to(device)
            sd = torch.load(os.path.join(out_dir, mspec["file"]), map_location=device)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
            member_weights.append(float(mspec.get("weight", 1.0)))
            ff = mspec.get("fisher_file", f"head_fisher_{idx}.pt")
            fp = os.path.join(out_dir, ff) if ff else ""
            head_fishers.append(torch.load(fp, map_location=device) if (fp and os.path.isfile(fp)) else None)
        seq_len = int(members_spec[0]["config"]["seq_len"])
    else:
        m = MHGAU(cfg["model"]).to(device)
        sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
        member_weights.append(1.0)
        fisher_path = os.path.join(out_dir, "head_fisher.pt")
        head_fishers.append(torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None)
        seq_len = int(cfg["model"]["seq_len"])

    pointer = None
    ptr_cfg = cfg.get("pointer", {})
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if bool(ptr_cfg.get("enabled", False)) and os.path.isfile(ptr_path) and isinstance(tok, CopyTikTok):
        total_d = sum(int(m.c["hidden"]) for m in models)
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, int(models[0].c["vocab"]))
        zids = build_zone_ids(tok)
        pointer = DualSessionPointer5V(total_d, *pointer_tables(tok, canon_lut), zone_ids=zids).to(device)
        pointer.load_state_dict(torch.load(ptr_path, map_location=device))
        pointer.eval()

    rc_bonus = None
    rc_cfg = cfg.get("rendercopy", {})
    rc_path = os.path.join(out_dir, "rendercopy.pt")
    if bool(rc_cfg.get("enabled", False)) and os.path.isfile(rc_path) and isinstance(tok, CopyTikTok):
        rc_bonus = RC.Bonus().to(device)
        rc_bonus.load_state_dict(torch.load(rc_path, map_location=device))
        rc_bonus.eval()

    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    return _M(
        models,
        tok,
        device,
        seq_len,
        member_weights=member_weights,
        dyn_cfg=dyn_cfg,
        head_fishers=head_fishers,
        pointer=pointer,
        rc_bonus=rc_bonus,
    )
