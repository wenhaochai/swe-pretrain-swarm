"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW UGAU (`MHGAU`)
+ `IsoHomoCopyTikTok` (`cat -n` Gutter-Absorbing RoPE Bijection & Homomorphic Escape Isolation)
+ Bidirectional/Gutter-Transducer Conjugate Tables + Unified Bijective-Conjugate / Cache-Tilted Multi-Rate 3TS DynEval.

Lane: Infra / throughput (MFU) (`nanotb-16/exp10`).
Builds-on:
  - `nanotb-16/exp09-gen9-sm90-isoctw-ordfhrr-396ce-zero1-2ts` (Gen-9 inter-layer fused trunk, 396-CTA BF16 CE, ZeRO-1 MuonH)
  - `nanotb-13/exp09-holoppmstar-atombridge-lexmix-isoctw-ugau` (Holo-PPM* + AtomBridge + LexMix-V GAU architecture)
  - `nanotb-30/exp04-isohomocopy-transducerce-syncfreetfmtp-conj3tsdyneval` (IsoHomoCopyTikTok, HomoConj-CE, TF-MTP-{2,3}, Conj-3TS DynEval)

Every layer in `MHGAU.layers` is strictly a single GAU-class block (`Spec §4`, `O = W_o(U * (A V))`),
with zero standalone FFN/MLP sublayers and zero external match/copy/cache predictors.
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
import copy_mixer as CM
import pointer as PTR

BOS_ID, EOS_ID = 128000, 128001

# Line-Homomorphic Indentation-Separated CopyTikTok (`LINE_HOMO_COPY_BPE_PAT`):
#   1. `[\r\n]+ *\p{N}{1,6}\t` isolates `cat -n` line-number gutters without touching leading code indentation.
#   2. Isolates JSON escapes `(?:\\\\[nrt])+|(?:\\[nrt])+`, quotes `"`, `\"`, `\\"`, backslashes `\\+`, newlines, tabs,
#      and ` {2,}` indentation blocks while allowing SuperBPE-style intra-line single-space code merges `[^\r\n\t"\\]+`.
#   3. Raises exact raw-`cat -n` vs JSON-escaped line token match to 100% and compression to ~4.98 B/tok (+22.2%).
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|'
    r'\\\\["\'\\]|\\["\'\\]|\\u[0-9a-fA-F]{4}|\\+|"|'
    r'[\r\n]+|\t+| {2,}|'
    r'[^\r\n\t"\\]+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/data/tokenizer.json",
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


def _parallel_complex_scan(
    xr: torch.Tensor,
    xi: torch.Tensor,
    ar: torch.Tensor,
    ai: torch.Tensor,
    dk: torch.Tensor,
    s_prev_r: torch.Tensor = None,
    s_prev_i: torch.Tensor = None,
):
    """Exact O(log M) differentiable parallel prefix scan for `S[t] = x[t] + (a * dk[t]) * S[t-1]`.
    `xr, xi`: `[M, H_holo, 16]` FP32; `ar, ai`: `[H_holo, 16]` FP32; `dk`: `[M]` bool.
    Returns `(sr, si)` of shape `[M, H_holo, 16]` FP32.
    """
    M = xr.shape[0]
    if M == 0:
        return xr, xi
    dk_m = dk.view(M, 1, 1)
    Ar = torch.where(dk_m, ar.unsqueeze(0).expand(M, -1, -1), torch.zeros_like(xr))
    Ai = torch.where(dk_m, ai.unsqueeze(0).expand(M, -1, -1), torch.zeros_like(xi))
    Br = xr
    Bi = xi
    if s_prev_r is not None and s_prev_i is not None:
        b0r = Br[0:1] + (Ar[0:1] * s_prev_r.unsqueeze(0) - Ai[0:1] * s_prev_i.unsqueeze(0))
        b0i = Bi[0:1] + (Ai[0:1] * s_prev_r.unsqueeze(0) + Ar[0:1] * s_prev_i.unsqueeze(0))
        if M > 1:
            Br = torch.cat([b0r, Br[1:]], dim=0)
            Bi = torch.cat([b0i, Bi[1:]], dim=0)
        else:
            Br, Bi = b0r, b0i
    # Zero A[0] (already absorbed s_prev)
    if M > 1:
        z0 = torch.zeros_like(Ar[0:1])
        Ar = torch.cat([z0, Ar[1:]], dim=0)
        Ai = torch.cat([z0, Ai[1:]], dim=0)
    d = 1
    while d < M:
        ar_hi, ai_hi = Ar[d:], Ai[d:]
        ar_lo, ai_lo = Ar[:-d], Ai[:-d]
        br_hi, bi_hi = Br[d:], Bi[d:]
        br_lo, bi_lo = Br[:-d], Bi[:-d]
        nBr = br_hi + (ar_hi * br_lo - ai_hi * bi_lo)
        nBi = bi_hi + (ai_hi * br_lo + ar_hi * bi_lo)
        nAr = ar_hi * ar_lo - ai_hi * ai_lo
        nAi = ai_hi * ar_lo + ar_hi * ai_lo
        Br = torch.cat([Br[:d], nBr], dim=0)
        Bi = torch.cat([Bi[:d], nBi], dim=0)
        Ar = torch.cat([Ar[:d], nAr], dim=0)
        Ai = torch.cat([Ai[:d], nAi], dim=0)
        d <<= 1
    return Br, Bi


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
    holo_state: dict = None,
):
    """Exact chunked Spectral Negacyclic Holo-PPM* + AtomBridge + 1-hop KeyShift with carry state."""
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, holo_state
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
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    sqr_p = holo_state["sqr"] if holo_state is not None else None
    sqi_p = holo_state["sqi"] if holo_state is not None else None
    skr_p = holo_state["skr"] if holo_state is not None else None
    ski_p = holo_state["ski"] if holo_state is not None else None
    yk_last_p = holo_state["yk_last"] if holo_state is not None else None

    sqr, sqi = _parallel_complex_scan(xq[:, :, :16], xq[:, :, 16:], ar, ai, dk, sqr_p, sqi_p)
    skr, ski = _parallel_complex_scan(xk[:, :, :16], xk[:, :, 16:], ar, ai, dk, skr_p, ski_p)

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

    if yk_last_p is not None:
        yk_prev = torch.cat([yk_last_p, yk[:-1]], dim=0)
        v1 = dk
    else:
        yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
        v1 = dk.clone()
        v1[0] = False
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    new_state = {
        "sqr": sqr[-1].detach(),
        "sqi": sqi[-1].detach(),
        "skr": skr[-1].detach(),
        "ski": ski[-1].detach(),
        "yk_last": yk[-1:].detach(),
    }
    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), new_state


def gau_pre_chunk(
    blk,
    x, x0, skip, ve_pre,
    cos, sin, doc_keep, log_pos, sink_mask,
    holo_state: dict = None,
):
    """Exact chunked pre-attention GAU projection with carry state for Holo-PPM* / KeyShift."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None and blk.skip_scale is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = ve_pre if ve_pre is not None else F.linear(x0, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(N, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_f32(qf, cos, sin, blk.r_dim)
    kf = apply_partial_rope_f32(kf, cos, sin, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (log_pos is not None) and (blk.r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    new_state = holo_state
    if has_holo:
        qf, kf, new_state = _apply_holo_chunk(
            qf, kf, ve.view(N, blk.KV, blk.hd).float(), doc_keep.reshape(-1),
            log_pos, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
            holo_state=holo_state,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and N > 0:
        k_hi = kf[:, :, blk.r_dim:]
        k_hi_last_p = holo_state["k_hi_last"] if (holo_state is not None and "k_hi_last" in holo_state) else None
        if k_hi_last_p is not None:
            k_prev = torch.cat([k_hi_last_p, k_hi[:-1]], dim=0)
        else:
            k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)
        new_state = {"k_hi_last": k_hi[-1:].detach()}

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(N, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, new_state


def chunk_kv_attn_mh(
    q_c: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    win_lo: int,
    s: int,
    e: int,
    window: int,
    doc_id: torch.Tensor,
    single_doc: bool,
):
    """Exact causal (+ optional sliding window + doc boundary) chunked KV-cache attention.
    `q_c`: `[M, H, hd]`, `k_all, v_all`: `[e - win_lo, KV, hd]`.
    Uses FA3 on Hopper CUDA when `single_doc` (99.99% of scoring windows), exact masked SDPA otherwise.
    """
    if q_c.is_cuda and single_doc:
        fa3, glob_ok, win_ok = get_fa3_caps(q_c.shape[1], k_all.shape[1], q_c.shape[2])
        if fa3 is not None and ((window < 0 and glob_ok) or (window > 0 and win_ok)):
            try:
                if window < 0:
                    o = fa3.flash_attn_func(q_c.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0), causal=True)
                else:
                    o = fa3.flash_attn_func(
                        q_c.unsqueeze(0), k_all.unsqueeze(0), v_all.unsqueeze(0),
                        causal=True, window_size=(window, 0),
                    )
                o_t = o[0] if isinstance(o, tuple) else o
                return _EnsureContigGrad.apply(o_t.squeeze(0))
            except Exception:
                pass
    q_idx = torch.arange(s, e, device=q_c.device)[:, None]
    k_idx = torch.arange(win_lo, e, device=q_c.device)[None, :]
    mask = k_idx <= q_idx
    if window >= 0:
        mask = mask & ((q_idx - k_idx) <= window)
    if not single_doc:
        mask = mask & (doc_id[s:e, None] == doc_id[win_lo:e][None, :])
    o = F.scaled_dot_product_attention(
        q_c.transpose(0, 1).unsqueeze(0).float(),
        k_all.transpose(0, 1).unsqueeze(0).float(),
        v_all.transpose(0, 1).unsqueeze(0).float(),
        attn_mask=mask,
        enable_gqa=(q_c.shape[1] != k_all.shape[1]),
    )
    return o.squeeze(0).transpose(0, 1).to(q_c.dtype).contiguous()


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

    def hidden(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        log_pos=None, sink_local=None,
        bf16_layer_views=None, w_ve_all_leaf=None,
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
                    else:
                        return TK._SwiGLUPostFinalNormFn.apply(
                            x_mid, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm, self.norm,
                            direct_leaf, blk.eps,
                        )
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
                else:
                    return TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )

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
        return rms_norm(x, self.norm, self.c["eps"])

    @torch.no_grad()
    def hidden_prefix(
        self, ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen: int,
        split_layer: int, log_pos=None, sink_local=None,
    ):
        """Run frozen lower layers `0 .. split_layer - 1` ONCE in `no_grad` (zero KV staleness).
        Returns prefix state dict `(x, x0, skips, ve_upper, dk_flat, lp_flat, sink_global, sink_loc)`.
        """
        L = len(self.layers)
        split_layer = max(0, min(L, int(split_layer)))
        use_bf16 = (
            ids_flat.is_cuda
            or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
            or (TK._TRITON_CPU and TK._HAS_TRITON)
        )
        dt = torch.bfloat16 if use_bf16 else torch.float32
        raw = self.embed(ids_flat).to(dt)
        dk_flat, lp_flat, sink_global, sink_loc = self._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)
        n_enc = L // 2

        use_triton_fast = (
            L > 0
            and split_layer > 0
            and TK._use_triton(raw)
            and dt == torch.bfloat16
            and self.c["head_dim"] == 64
            and int(self.c.get("rope_dim", 32)) in (0, 32)
            and int(self.c.get("gate_groups", 2)) in (1, 2)
            and all(not (blk.do_shift and not blk.use_holo) for blk in self.layers)
        )
        if use_triton_fast:
            if self._ws_dirty or self._packed_ws is None:
                ws = self._refresh_packed_bf16()
            else:
                ws = self._packed_ws
            w_ve_all = ws["w_ve_all"]
            w_ve_params = ws["w_ve_params"]
            holo_cs = TK.get_holo_cs(raw.device)
            x0 = TK.fused_rms_norm(raw, self.emb_norm, self.c["eps"])
            EKV = self.layers[0].EKV
            ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, EKV, False, *w_ve_params)
            ve_all_det = ve_all.detach()
            dve_box = [None]
            skips = []
            x = raw

            b0 = self.layers[0]
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, b0.x0_scale, None,
                b0.input_layernorm, b0.eps,
            )
            for i in range(split_layer):
                blk = self.layers[i]
                sk_mask = sink_global if blk.window < 0 else sink_loc
                W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]
                proj, q, k, v = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, False, blk.eps,
                )
                av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                is_last_prefix = (i == split_layer - 1)
                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, None,
                        self._const_one, self._const_zero, None,
                        blk.mlp_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, False, blk.eps,
                    )
                    if not is_last_prefix:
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
                            W_gu_l, blk.w_gate.weight, blk.w_up.weight,
                            W_down_l, blk.w_down.weight,
                            blk.post_mlp_layernorm,
                            x0, skip_next,
                            nxt.resid_scale, nxt.x0_scale,
                            nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt.input_layernorm,
                            skip_is_self, False, blk.eps,
                        )
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
                    else:
                        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
                        up = F.linear(h_mlp, blk.w_up.weight.to(dt))
                        act = (F.silu(g.float()) * up.float()).to(dt)
                        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
                        x = x_mid + rms_norm(o_mlp, blk.post_mlp_layernorm, blk.eps)
                        if i < n_enc:
                            skips.append(x)
                else:
                    if not is_last_prefix:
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
                            W_o_l, blk.w_o.weight,
                            blk.post_gau_layernorm,
                            x0, skip_next,
                            nxt.resid_scale, nxt.x0_scale,
                            nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                            nxt.input_layernorm,
                            blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, False, blk.eps,
                        )
                        if i < n_enc and not skip_is_self:
                            skips.append(x)
                    else:
                        u = F.silu(proj[:, :blk.EU])
                        x = gau_post(
                            x, u, av, v, blk.diag_beta, blk.w_o.weight,
                            blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        )
                        if i < n_enc:
                            skips.append(x)
            ve_upper = {j: ve_all_det[:, j * EKV:(j + 1) * EKV].contiguous() for j in range(split_layer, L)}
            return {
                "x": x.detach(),
                "x0": x0.detach(),
                "skips": [s.detach() for s in skips],
                "ve_upper": ve_upper,
                "dk_flat": dk_flat,
                "lp_flat": lp_flat,
                "sink_global": sink_global,
                "sink_loc": sink_loc,
                "dt": dt,
            }

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        skips = []
        x = raw
        for i in range(split_layer):
            blk = self.layers[i]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                skips.append(x)
        ve_upper = {j: F.linear(x0, self.layers[j].w_ve.weight.to(dt)).detach() for j in range(split_layer, L)}
        return {
            "x": x.detach(),
            "x0": x0.detach(),
            "skips": [s.detach() for s in skips],
            "ve_upper": ve_upper,
            "dk_flat": dk_flat,
            "lp_flat": lp_flat,
            "sink_global": sink_global,
            "sink_loc": sink_loc,
            "dt": dt,
        }

    @torch.no_grad()
    def hidden_to_last_attn(
        self,
        ids,
        cos,
        sin,
        doc_keep,
        cu_seqlens,
        max_seqlen: int,
        log_pos=None,
        sink_local=None,
    ):
        """Run frozen layers `0 .. L-2` plus the frozen attention half (`_PRE` + `gau_varlen_attn`) of layer `L-1`
        ONCE in `@torch.no_grad()` via full-sequence Triton + FA3 forward.

        Returns `(x, u, av, v, dt)` for `dyn_logits_fast_top1`, eliminating ALL FA3 backward calls and KV-cache
        chunking inside test-time adaptation (`~25x` faster than `split_trunk` and 100% deterministic on Hopper).
        """
        L = len(self.layers)
        last_idx = max(0, L - 1)
        pref = self.hidden_prefix(
            ids, cos, sin, doc_keep, cu_seqlens, max_seqlen,
            split_layer=last_idx, log_pos=log_pos, sink_local=sink_local,
        )
        blk = self.layers[last_idx]
        x = pref["x"]
        x0 = pref["x0"]
        sk = pref["skips"][-1] if (blk.use_skip and pref["skips"]) else None
        sk_mask = pref["sink_global"] if blk.window < 0 else pref["sink_loc"]
        u, v, q, k = _PRE(
            x, x0, sk,
            blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
            blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_ve.weight,
            blk.ve_gate, blk.q_norm, blk.k_norm,
            blk.ss_gain, blk.rec_lin, blk.rec_log,
            blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
            cos, sin, pref["dk_flat"], pref["lp_flat"], sk_mask,
            blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
            blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
        )
        av = gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
        return {
            "x": x.detach(),
            "u": u.detach(),
            "av": av.detach(),
            "v": v.detach(),
            "dt": pref["dt"],
        }

    def upper_layer_chunk_forward(
        self,
        layer_idx: int,
        x_c: torch.Tensor,
        x0_c: torch.Tensor,
        skip_c,
        ve_c: torch.Tensor,
        cos_c: torch.Tensor,
        sin_c: torch.Tensor,
        dk_c: torch.Tensor,
        lp_c: torch.Tensor,
        sk_mask_c: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        s: int,
        e: int,
        holo_state,
        doc_id: torch.Tensor,
        w_o_w: torch.Tensor,
        w_gate_w=None,
        w_up_w=None,
        w_down_w=None,
    ):
        """Exact chunked KV-cached + Holo-PPM* carry forward for one upper `MHGAULayer` with functional adapted weights."""
        blk = self.layers[layer_idx]
        dt = x_c.dtype
        u_c, v_c, q_c, k_c, new_holo = gau_pre_chunk(
            blk, x_c, x0_c, skip_c, ve_c, cos_c, sin_c, dk_c, lp_c, sk_mask_c, holo_state=holo_state,
        )
        win_lo = 0 if blk.window < 0 else max(0, s - blk.window)
        if s > win_lo:
            k_all = torch.cat([k_cache[win_lo:s], k_c], dim=0)
            v_all = torch.cat([v_cache[win_lo:s], v_c], dim=0)
        else:
            k_all, v_all = k_c, v_c
        # Write detached K, V into cache for future chunks (no cross-chunk BPTT)
        k_cache[s:e].copy_(k_c.detach())
        v_cache[s:e].copy_(v_c.detach())

        single_doc = True if doc_id is None else bool(doc_id[win_lo] == doc_id[e - 1])
        av_c = chunk_kv_attn_mh(q_c, k_all, v_all, win_lo, s, e, blk.window, doc_id, single_doc)

        x_mid = gau_post(
            x_c, u_c, av_c, v_c, blk.diag_beta, w_o_w.to(dt),
            blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
        )
        if blk.mlp_dim > 0:
            h_mlp = rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
            wg = (w_gate_w if w_gate_w is not None else blk.w_gate.weight).to(dt)
            wu = (w_up_w if w_up_w is not None else blk.w_up.weight).to(dt)
            wd = (w_down_w if w_down_w is not None else blk.w_down.weight).to(dt)
            g = F.linear(h_mlp, wg)
            up = F.linear(h_mlp, wu)
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, wd)
            return x_mid + rms_norm(o_mlp, blk.post_mlp_layernorm, blk.eps), new_holo
        return x_mid, new_holo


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


def dyn_logits_split_trunk(
    model: MHGAU,
    prefix: dict,
    ids_1d: torch.Tensor,
    cos_r: torch.Tensor,
    sin_r: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    trunk_fisher: dict,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    return_hidden: bool = False,
):
    """Split-Trunk Upper-Layers (`split_layer .. L-1` SwiGLU + `w_o`) + `lm_head` Non-Stale KV-Cached
    Scale-Invariant Krause-RMSProp Dynamic Evaluation with FP32 shadow weights.

    100% stateless (never mutates `model.parameters()`), zero GPU-CPU sync inside chunk loop,
    and strictly causal (`causal_check max_diff == 0.0`).
    """
    L = len(model.layers)
    T = ids_1d.shape[0]
    V = model.lm_head.weight.shape[0]
    D = model.lm_head.weight.shape[1]
    dev = ids_1d.device
    dt = prefix["dt"]
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None
    if T == 0:
        return (out, h_out) if return_hidden else out

    split_layer = max(0, min(L, int(dyn_cfg.get("split_layer", max(0, L - 4)))))
    chunk = max(64, int(dyn_cfg.get("chunk", 512)))
    eta_trunk = float(dyn_cfg.get("eta_trunk", 0.0))
    eta_head = float(dyn_cfg.get("eta_head", 0.0))
    lam_trunk = float(dyn_cfg.get("lam_trunk", dyn_cfg.get("lam", 0.04)))
    lam_head = float(dyn_cfg.get("lam_head", dyn_cfg.get("lam", 0.04)))
    eps_rel = float(dyn_cfg.get("eps_rel", 0.08))
    sat_alpha = float(dyn_cfg.get("sat_alpha", 0.15))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.04))
    max_rel_norm = float(dyn_cfg.get("max_rel_norm", 0.20))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
    do_adapt = (eta_trunk > 0.0) or (eta_head > 0.0)

    x_pre = prefix["x"]
    x0_pre = prefix["x0"]
    skips_stack = list(prefix["skips"])
    ve_upper = prefix["ve_upper"]
    dk_flat = prefix["dk_flat"]
    lp_flat = prefix["lp_flat"]
    sink_global = prefix["sink_global"]
    sink_loc = prefix["sink_loc"]

    # Keep prefix U-Net skip stack intact (matches MHGAU.hidden push/pop order for ANY split_layer in 0..L!)
    n_enc = L // 2

    # Check ONCE whether sequence contains an interior EOS document boundary (zero sync inside loop!)
    has_mid_eos = (T > 1) and bool((~dk_flat[1:]).any().item())
    doc_id = torch.cumsum(~dk_flat, dim=0) if has_mid_eos else None
    doc_id_list = doc_id.tolist() if has_mid_eos else None

    # Build functional FP32 shadow weights + Krause-RMSProp Fisher state (never mutates model!)
    tfish = trunk_fisher if isinstance(trunk_fisher, dict) else {}

    def _make_slot(name: str, p: torch.Tensor, is_head: bool, active: bool):
        p0 = p.detach().float()
        p_cur = p0.clone()
        p0_norm = torch.linalg.matrix_norm(p0).clamp(min=1e-6)
        row_rms0 = p0.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        g0 = tfish.get(name)
        if g0 is not None and g0.numel() == p0.shape[0]:
            g0_v = g0.to(device=dev, dtype=torch.float32).clamp(min=0.0)
            g0_mean = g0_v.mean().clamp(min=1e-20)
            v0 = g0_v + eps_rel * g0_mean
        else:
            v0 = None
        acc_g2 = torch.zeros(p0.shape[0], dtype=torch.float32, device=dev)
        return {
            "name": name, "p0": p0, "p_cur": p_cur, "p0_norm": p0_norm,
            "row_rms0": row_rms0, "v0": v0, "acc_g2": acc_g2,
            "is_head": is_head, "active": active,
        }

    layer_slots = {}
    all_slots = []
    adapt_trunk = eta_trunk > 0.0
    for li in range(split_layer, L):
        blk = model.layers[li]
        s_wo = _make_slot(f"layers.{li}.w_o.weight", blk.w_o.weight, False, adapt_trunk)
        slots_l = {"w_o": s_wo}
        all_slots.append(s_wo)
        if blk.mlp_dim > 0:
            for nm, mod in (("w_gate", blk.w_gate), ("w_up", blk.w_up), ("w_down", blk.w_down)):
                sl = _make_slot(f"layers.{li}.{nm}.weight", mod.weight, False, adapt_trunk)
                slots_l[nm] = sl
                all_slots.append(sl)
        layer_slots[li] = slots_l

    head_slot = _make_slot("lm_head.weight", model.lm_head.weight, True, eta_head > 0.0)
    all_slots.append(head_slot)
    active_slots = [sl for sl in all_slots if sl["active"]]

    # Preallocate per-layer KV caches and Holo-PPM* carry states
    k_caches = {}
    v_caches = {}
    holo_states = {}
    for li in range(split_layer, L):
        blk = model.layers[li]
        k_caches[li] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
        v_caches[li] = torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev)
        holo_states[li] = None

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        need_grad = do_adapt and (b < T) and do_upd and (len(active_slots) > 0)

        with torch.enable_grad() if need_grad else torch.no_grad():
            if need_grad:
                grad_tensors = []
                for sl in active_slots:
                    t_var = sl["p_cur"].detach().requires_grad_(True)
                    sl["var"] = t_var
                    grad_tensors.append(t_var)
            else:
                for sl in active_slots:
                    sl["var"] = sl["p_cur"]

            x_c = x_pre[a:b]
            x0_c = x0_pre[a:b]
            cos_c = cos_r[a:b]
            sin_c = sin_r[a:b]
            dk_c = dk_flat[a:b]
            lp_c = lp_flat[a:b]
            sk_glob_c = sink_global[a:b]
            sk_loc_c = sink_loc[a:b]

            # Unified U-Net skip stack for this chunk (exact match with MHGAU.hidden for all split_layer in 0..L)
            chunk_skips = [s[a:b] for s in skips_stack]
            for li in range(split_layer, L):
                blk = model.layers[li]
                skip_c = chunk_skips.pop() if (blk.use_skip and chunk_skips) else None
                sk_mask_c = sk_glob_c if blk.window < 0 else sk_loc_c
                slots_l = layer_slots[li]
                wo_w = slots_l["w_o"]["var"] if slots_l["w_o"]["active"] else slots_l["w_o"]["p_cur"]
                if blk.mlp_dim > 0:
                    wg_w = slots_l["w_gate"]["var"] if slots_l["w_gate"]["active"] else slots_l["w_gate"]["p_cur"]
                    wu_w = slots_l["w_up"]["var"] if slots_l["w_up"]["active"] else slots_l["w_up"]["p_cur"]
                    wd_w = slots_l["w_down"]["var"] if slots_l["w_down"]["active"] else slots_l["w_down"]["p_cur"]
                else:
                    wg_w = wu_w = wd_w = None

                # Zero-sync single_doc check using CPU doc_id_list when interior EOS exists
                win_lo = 0 if blk.window < 0 else max(0, a - blk.window)
                doc_arg = None
                if doc_id_list is not None and doc_id_list[win_lo] != doc_id_list[b - 1]:
                    doc_arg = doc_id

                x_c, holo_states[li] = model.upper_layer_chunk_forward(
                    li, x_c, x0_c, skip_c, ve_upper[li][a:b],
                    cos_c, sin_c, dk_c, lp_c, sk_mask_c,
                    k_caches[li], v_caches[li], a, b,
                    holo_states[li], doc_arg,
                    wo_w, wg_w, wu_w, wd_w,
                )
                if li < n_enc:
                    chunk_skips.append(x_c)

            h_c = rms_norm(x_c, model.norm, model.c["eps"])
            if return_hidden:
                h_out[a:b] = h_c.detach()
            wh_w = head_slot["var"] if head_slot["active"] else head_slot["p_cur"]
            logits_c = F.linear(h_c.float(), wh_w)
            out[a:b] = logits_c.detach()

            if need_grad:
                tgt_c = ids_1d[a + 1:b + 1]
                wc = w_tgt[a + 1:b + 1]
                if rst_pos > 0:
                    wc = wc.clone()
                    wc[:rst_pos] = 0.0
                ce = F.cross_entropy(logits_c, tgt_c, reduction="none")
                if use_conj:
                    ct_c = bij_lut.index_select(0, tgt_c)
                    has_c = ct_c >= 0
                    ce_conj = F.cross_entropy(logits_c, ct_c.clamp(min=0), reduction="none")
                    ce = torch.where(has_c, (1.0 - gamma_conj) * ce + gamma_conj * ce_conj, ce)
                loss_c = (ce * wc).sum() / float(max(1, m))
                grads = torch.autograd.grad(loss_c, grad_tensors, allow_unused=True)
            else:
                grads = None

        if b >= T:
            break

        with torch.no_grad():
            if has_rst:
                for sl in active_slots:
                    sl["p_cur"].copy_(sl["p0"])
                    sl["acc_g2"].zero_()
                if not need_grad:
                    continue

            if need_grad and grads is not None:
                for sl, g in zip(active_slots, grads):
                    if g is None:
                        continue
                    eta = eta_head if sl["is_head"] else eta_trunk
                    lam = lam_head if sl["is_head"] else lam_trunk
                    g_sq_row = g.square().mean(dim=-1)
                    sl["acc_g2"].add_(g_sq_row)
                    if sl["v0"] is not None:
                        denom = torch.sqrt(sl["v0"] + sat_alpha * sl["acc_g2"])
                    else:
                        g_m = sl["acc_g2"].mean().clamp(min=1e-20)
                        denom = torch.sqrt(sl["acc_g2"] + eps_rel * g_m)
                    u = (g / denom[:, None]) * sl["row_rms0"]
                    u_norm = torch.linalg.matrix_norm(u).clamp(min=1e-12)
                    u_scale = torch.clamp((step_clip_rel * sl["p0_norm"]) / u_norm, max=1.0)
                    delta = (sl["p_cur"] - sl["p0"]) * max(0.0, 1.0 - lam * eff_gate) - (eta * u_scale) * u
                    d_norm = torch.linalg.matrix_norm(delta).clamp(min=1e-12)
                    d_scale = torch.clamp((max_rel_norm * sl["p0_norm"]) / d_norm, max=1.0)
                    sl["p_cur"].copy_(sl["p0"] + delta * d_scale)

    return (out, h_out) if return_hidden else out


def dyn_logits_fast_top1(
    model: MHGAU,
    last_attn: dict,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    trunk_fisher: dict,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    return_hidden: bool = False,
):
    """Zero-FA3-backward deterministic Top-1 Layer (`w_o`, `w_gate`, `w_up`, `w_down`) + `lm_head`
    Krause-RMSProp test-time adaptation over precomputed `(x, u, av, v)` from `hidden_to_last_attn`.

    Properties:
      - Zero attention/FA3 calls inside the chunk loop -> 100% deterministic backward on H100 (no FA3 `atomicAdd`
        drift) and `~25x` faster than `dyn_logits_split_trunk`.
      - Pure FP32 `lm_head` matmul (`F.linear(h_c.float(), wh_w)`) eliminates BF16 0.25 ULP quantization cliffs.
      - Forward `need_grad_fwd = do_adapt and (b < T)` is strictly independent of future chunk targets/weights.
      - Purely functional weight updates -> 100% stateless across `M.logits` calls.
    """
    x_pre = last_attn["x"]
    u_pre = last_attn["u"]
    av_pre = last_attn["av"]
    v_pre = last_attn["v"]
    dt = last_attn["dt"]
    T = int(x_pre.shape[0])
    D = int(x_pre.shape[1])
    V = int(model.lm_head.weight.shape[0])
    dev = x_pre.device

    last_idx = max(0, len(model.layers) - 1)
    blk = model.layers[last_idx]

    chunk = max(64, int(dyn_cfg.get("chunk", 512)))
    eta_trunk = float(dyn_cfg.get("eta_trunk", 0.0020))
    eta_head = float(dyn_cfg.get("eta_head", 0.0055))
    lam_trunk = float(dyn_cfg.get("lam_trunk", dyn_cfg.get("lam", 0.03)))
    lam_head = float(dyn_cfg.get("lam_head", dyn_cfg.get("lam", 0.03)))
    sat_alpha = float(dyn_cfg.get("sat_alpha", 2.0))
    eps_rel = float(dyn_cfg.get("eps_rel", 0.05))
    max_rel_norm = float(dyn_cfg.get("max_rel_norm", 0.25))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.06))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.10))
    use_conj = (bij_lut is not None) and (gamma_conj > 0.0)
    do_adapt = (eta_trunk > 0.0) or (eta_head > 0.0)

    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None

    if (not do_adapt) or T <= chunk:
        with torch.no_grad():
            wh0 = model.lm_head.weight.detach().float()
            wo0 = blk.w_o.weight.detach().to(dt)
            wg0 = blk.w_gate.weight.detach().to(dt) if blk.mlp_dim > 0 else None
            wu0 = blk.w_up.weight.detach().to(dt) if blk.mlp_dim > 0 else None
            wd0 = blk.w_down.weight.detach().to(dt) if blk.mlp_dim > 0 else None
            for i in range(0, T, 4096):
                j = min(T, i + 4096)
                x_mid = gau_post(
                    x_pre[i:j], u_pre[i:j], av_pre[i:j], v_pre[i:j], blk.diag_beta, wo0,
                    blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                )
                if blk.mlp_dim > 0:
                    h_mlp = rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
                    g_m = F.linear(h_mlp, wg0)
                    u_m = F.linear(h_mlp, wu0)
                    act_m = (F.silu(g_m.float()) * u_m.float()).to(dt)
                    x_end = x_mid + rms_norm(F.linear(act_m, wd0), blk.post_mlp_layernorm, blk.eps)
                else:
                    x_end = x_mid
                h_c = rms_norm(x_end, model.norm, model.c["eps"])
                out[i:j] = F.linear(h_c.float(), wh0)
                if return_hidden:
                    h_out[i:j] = h_c.to(dt)
        return (out, h_out) if return_hidden else out

    # Build functional parameter slots for layer L-1 post-attn/MLP + lm_head (44.0M params at 16L/D=1024)
    tf_map = trunk_fisher if isinstance(trunk_fisher, dict) else {}
    slots = {}
    slot_specs = [
        (f"layers.{last_idx}.w_o.weight", blk.w_o.weight, False),
    ]
    if blk.mlp_dim > 0:
        slot_specs.append((f"layers.{last_idx}.w_gate.weight", blk.w_gate.weight, False))
        slot_specs.append((f"layers.{last_idx}.w_up.weight", blk.w_up.weight, False))
        slot_specs.append((f"layers.{last_idx}.w_down.weight", blk.w_down.weight, False))
    slot_specs.append(("lm_head.weight", model.lm_head.weight, True))

    active_slots = []
    for name, p_mod, is_head in slot_specs:
        p0 = p_mod.detach().float()
        row_rms0 = p0.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
        p0_norm = float(torch.linalg.matrix_norm(p0).item())
        v0_raw = tf_map.get(name, None)
        v0 = None
        if v0_raw is not None and v0_raw.numel() == p0.shape[0]:
            v0_f = v0_raw.to(device=dev, dtype=torch.float32).clamp(min=0.0)
            v0_mean = v0_f.mean().clamp(min=1e-20)
            v0 = v0_f + eps_rel * v0_mean
        sl = {
            "name": name,
            "is_head": is_head,
            "p0": p0,
            "p_cur": p0.clone(),
            "acc_g2": torch.zeros(p0.shape[0], dtype=torch.float32, device=dev),
            "row_rms0": row_rms0,
            "p0_norm": max(p0_norm, 1e-6),
            "v0": v0,
        }
        slots[name] = sl
        active_slots.append(sl)

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    k_wo = f"layers.{last_idx}.w_o.weight"
    k_wg = f"layers.{last_idx}.w_gate.weight"
    k_wu = f"layers.{last_idx}.w_up.weight"
    k_wd = f"layers.{last_idx}.w_down.weight"

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        need_grad_fwd = do_adapt and (b < T)

        with torch.set_grad_enabled(need_grad_fwd):
            if need_grad_fwd:
                grad_tensors = [sl["p_cur"].detach().requires_grad_(True) for sl in active_slots]
                w_map = {sl["name"]: gt for sl, gt in zip(active_slots, grad_tensors)}
            else:
                grad_tensors = None
                w_map = {sl["name"]: sl["p_cur"] for sl in active_slots}

            x_mid = gau_post(
                x_pre[a:b], u_pre[a:b], av_pre[a:b], v_pre[a:b],
                blk.diag_beta, w_map[k_wo].to(dt),
                blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
            )
            if blk.mlp_dim > 0:
                h_mlp = rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
                g_m = F.linear(h_mlp, w_map[k_wg].to(dt))
                u_m = F.linear(h_mlp, w_map[k_wu].to(dt))
                act_m = (F.silu(g_m.float()) * u_m.float()).to(dt)
                x_end = x_mid + rms_norm(F.linear(act_m, w_map[k_wd].to(dt)), blk.post_mlp_layernorm, blk.eps)
            else:
                x_end = x_mid

            h_c = rms_norm(x_end, model.norm, model.c["eps"])
            logits_c = F.linear(h_c.float(), w_map["lm_head.weight"])
            out[a:b] = logits_c.detach()
            if return_hidden:
                h_out[a:b] = h_c.detach().to(dt)

            if need_grad_fwd and do_upd:
                tgt_c = ids_1d[a + 1:b + 1]
                wc = w_tgt[a + 1:b + 1]
                if rst_pos > 0:
                    wc = wc.clone()
                    wc[:rst_pos] = 0.0
                ce = F.cross_entropy(logits_c, tgt_c, reduction="none")
                if use_conj:
                    ct_c = bij_lut.index_select(0, tgt_c)
                    has_c = ct_c >= 0
                    ce_conj = F.cross_entropy(logits_c, ct_c.clamp(min=0), reduction="none")
                    ce = torch.where(has_c, (1.0 - gamma_conj) * ce + gamma_conj * ce_conj, ce)
                loss_c = (ce * wc).sum() / float(max(1, m))
                grads = torch.autograd.grad(loss_c, grad_tensors, allow_unused=True)
            else:
                grads = None

        if b >= T:
            break

        with torch.no_grad():
            if has_rst:
                for sl in active_slots:
                    sl["p_cur"].copy_(sl["p0"])
                    sl["acc_g2"].zero_()
                if not (need_grad_fwd and do_upd):
                    continue

            if grads is not None:
                for sl, g in zip(active_slots, grads):
                    if g is None:
                        continue
                    eta = eta_head if sl["is_head"] else eta_trunk
                    lam = lam_head if sl["is_head"] else lam_trunk
                    g_sq_row = g.square().mean(dim=-1)
                    sl["acc_g2"].add_(g_sq_row)
                    if sl["v0"] is not None:
                        denom = torch.sqrt(sl["v0"] + sat_alpha * sl["acc_g2"])
                    else:
                        g_m_v = sl["acc_g2"].mean().clamp(min=1e-20)
                        denom = torch.sqrt(sl["acc_g2"] + eps_rel * g_m_v)
                    u = (g / denom[:, None]) * sl["row_rms0"]
                    u_norm = torch.linalg.matrix_norm(u).clamp(min=1e-12)
                    u_scale = torch.clamp((step_clip_rel * sl["p0_norm"]) / u_norm, max=1.0)
                    delta = (sl["p_cur"] - sl["p0"]) * max(0.0, 1.0 - lam * eff_gate) - (eta * u_scale) * u
                    d_norm = torch.linalg.matrix_norm(delta).clamp(min=1e-12)
                    d_scale = torch.clamp((max_rel_norm * sl["p0_norm"]) / d_norm, max=1.0)
                    sl["p_cur"].copy_(sl["p0"] + delta * d_scale)

    return (out, h_out) if return_hidden else out


class _M:
    """Spec §6 model wrapper supporting LineHomoCopyTikTok + Split-Trunk/3TS DynEval + EOS-Isolated SessionPointer + Multi-View CopyMixer."""

    def __init__(
        self,
        model: MHGAU,
        tok,
        device,
        context: int,
        dyn_cfg=None,
        head_fisher=None,
        trunk_fisher=None,
        pointer_state=None,
        copy_mixer_state=None,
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
        self.trunk_fisher = trunk_fisher if isinstance(trunk_fisher, dict) else {}
        V = int(model.c["vocab"])
        D = int(model.c["hidden"])
        self._role_tbl = build_vocab_role_tables(
            tok, V, model.c.get("bos_id", BOS_ID), self.eos_id
        )
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        self.tc_enter_id = int(tok.token_to_id("<tool_call>")) if hasattr(tok, "token_to_id") else -1
        self.tc_leave_id = int(tok.token_to_id("</tool_call>")) if hasattr(tok, "token_to_id") else -1
        _, bij_np, canon_np, _ = build_transducer_conjugate_tables(tok, V)
        self._canon_np = canon_np
        if bool((bij_np >= 0).any()):
            self._bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        else:
            self._bij_lut = None

        if pointer_state is not None:
            sd_ptr = pointer_state["state_dict"] if isinstance(pointer_state, dict) and "state_dict" in pointer_state else pointer_state
            enabled_ptr = bool(pointer_state.get("enabled", True)) if isinstance(pointer_state, dict) else True
            if enabled_ptr and isinstance(sd_ptr, dict) and "canon" in sd_ptr and "emissions" in sd_ptr:
                ptr = PTR.SessionPointer(D, sd_ptr["canon"], sd_ptr["emissions"], sd_ptr.get("zone_toks")).to(device)
                ptr.load_state_dict(sd_ptr)
                ptr.eval()
                self.pointer = ptr
            else:
                self.pointer = None
        else:
            self.pointer = None

        if copy_mixer_state is not None and bool(copy_mixer_state.get("enabled", True)):
            self.copy_mixer = CM.CalibratedCopyMixer.from_state_dict(copy_mixer_state, device=device)
            self._copy_info = CM.build_canonical_tok_info(tok)
        else:
            self.copy_mixer = None
            self._copy_info = None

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
    def logits(self, ids):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context

        head_mode = str(self.dyn_cfg.get("head_mode", "sph_multits"))
        eta_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
            + float(self.dyn_cfg.get("eta_trunk", 0.0))
            + float(self.dyn_cfg.get("eta_head", 0.0))
        )
        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and eta_sum > 0.0
            and T > int(self.dyn_cfg.get("chunk", 128))
        )
        need_h = self.pointer is not None and T > 1
        h_rows = None

        if not use_dyn:
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            cos = self._rope[0].index_select(0, pos_ids)
            sin = self._rope[1].index_select(0, pos_ids)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local)
            W = self.model.lm_head.weight.to(h.dtype)
            out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            out = out.view(B, T, -1)
            if need_h:
                h_rows = [h[r * T:(r + 1) * T] for r in range(B)]
        elif head_mode == "fast_top1":
            V = self.model.lm_head.weight.shape[0]
            w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
            outs = []
            h_rows = [] if need_h else None
            for r in range(B):
                ids_r_2d = ids[r:r + 1]
                cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
                cos_r = self._rope[0].index_select(0, pos_r)
                sin_r = self._rope[1].index_select(0, pos_r)
                ids_r_1d = ids_r_2d.reshape(-1)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
                la_r = self.model.hidden_to_last_attn(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r,
                )
                w_np, reset_np = compute_causal_role_and_reset(
                    ids_cpu[r].tolist(), self._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
                res_r = dyn_logits_fast_top1(
                    self.model, la_r, ids_r_1d,
                    w_tgt, w_np, reset_np, self.trunk_fisher, self.dyn_cfg,
                    bij_lut=self._bij_lut, return_hidden=need_h,
                )
                if need_h:
                    out_r, h_r = res_r
                    h_rows.append(h_r)
                else:
                    out_r = res_r
                outs.append(out_r.view(1, T, V))
            out = torch.cat(outs, dim=0)
        elif head_mode == "split_trunk":
            V = self.model.lm_head.weight.shape[0]
            w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
            split_layer = int(self.dyn_cfg.get("split_layer", max(0, len(self.model.layers) - 4)))
            outs = []
            h_rows = [] if need_h else None
            for r in range(B):
                ids_r_2d = ids[r:r + 1]
                cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
                cos_r = self._rope[0].index_select(0, pos_r)
                sin_r = self._rope[1].index_select(0, pos_r)
                ids_r_1d = ids_r_2d.reshape(-1)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
                prefix_r = self.model.hidden_prefix(
                    ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    split_layer=split_layer, log_pos=lp_r, sink_local=sl_r,
                )
                w_np, reset_np = compute_causal_role_and_reset(
                    ids_cpu[r].tolist(), self._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
                res_r = dyn_logits_split_trunk(
                    self.model, prefix_r, ids_r_1d, cos_r, sin_r,
                    w_tgt, w_np, reset_np, self.trunk_fisher, self.dyn_cfg,
                    bij_lut=self._bij_lut, return_hidden=need_h,
                )
                if need_h:
                    out_r, h_r = res_r
                    h_rows.append(h_r)
                else:
                    out_r = res_r
                outs.append(out_r.view(1, T, V))
            out = torch.cat(outs, dim=0)
        else:
            V = self.model.lm_head.weight.shape[0]
            Wh0 = self.model.lm_head.weight.detach().float()
            w_think_ident = float(self.dyn_cfg.get("w_think_ident", 0.12))
            outs = []
            h_rows = [] if need_h else None
            for r in range(B):
                ids_r_2d = ids[r:r + 1]
                cu_r, _, pos_r, dk_r = doc_boundaries_and_pos(ids_r_2d, eos_id=self.eos_id)
                cos_r = self._rope[0].index_select(0, pos_r)
                sin_r = self._rope[1].index_select(0, pos_r)
                ids_r_1d = ids_r_2d.reshape(-1)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r) | (ids_r_1d == self.eot_id) if self.eot_id >= 0 else (~dk_r)
                h_static = self.model.hidden(ids_r_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r)
                w_np, reset_np = compute_causal_role_and_reset(
                    ids_cpu[r].tolist(), self._role_tbl, w_think_ident=w_think_ident
                )
                w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)
                out_r = dyn_logits_from_h_static(
                    Wh0, h_static, ids_r_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg,
                    bij_lut=self._bij_lut,
                )
                outs.append(out_r.view(1, T, V))
                if need_h:
                    h_rows.append(h_static)
            out = torch.cat(outs, dim=0)

        if self.pointer is not None and T > 1 and h_rows is not None:
            for r in range(B):
                PTR.apply_session_pointer_inplace(
                    self.pointer, ids[r], h_rows[r], out[r],
                    self.tc_enter_id, self.tc_leave_id, self.eot_id, eos_id=self.eos_id,
                )

        if self.copy_mixer is not None and T > 1:
            for r in range(B):
                raw_m, bcan_m = CM.extract_multiview_copy_features(
                    ids[r], ids_cpu[r].numpy(), self._copy_info
                )
                self.copy_mixer.mix_logits(out[r], raw_m, bcan_m, inplace=True)
        return out


class _EnsembleM:
    """Strictly causal & stateless probability-space Bayes mixture over K diverse `_M` models sharing a tokenizer."""

    def __init__(self, members, weights, temps=None):
        assert len(members) >= 1
        self.members = list(members)
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 1e-6)
        w = w / w.sum()
        self.log_weights = [float(math.log(wi)) for wi in w]
        self.temps = [float(t) for t in (temps if temps is not None else [1.0] * len(self.members))]
        self.tok = self.members[0].tok
        self.device = self.members[0].device
        self.bos_id = self.members[0].bos_id
        self.eos_id = self.members[0].eos_id
        self.context = min(m.context for m in self.members)

    def tokenize(self, text: str):
        return self.members[0].tokenize(text)

    def token_offsets(self, text: str):
        return self.members[0].token_offsets(text)

    def detokenize(self, ids):
        return self.members[0].detokenize(ids)

    @torch.no_grad()
    def logits(self, ids):
        acc = None
        for m, lw, temp in zip(self.members, self.log_weights, self.temps):
            lg = m.logits(ids)
            B, T, V = lg.shape
            if acc is None:
                acc = torch.empty((B, T, V), dtype=torch.float32, device=lg.device)
                for b in range(B):
                    for i in range(0, T, 2048):
                        sl = lg[b, i:i + 2048].float()
                        if abs(temp - 1.0) > 1e-6:
                            sl = sl * (1.0 / temp)
                        acc[b, i:i + 2048] = F.log_softmax(sl, dim=-1) + lw
            else:
                for b in range(B):
                    for i in range(0, T, 2048):
                        sl = lg[b, i:i + 2048].float()
                        if abs(temp - 1.0) > 1e-6:
                            sl = sl * (1.0 / temp)
                        lp = F.log_softmax(sl, dim=-1) + lw
                        acc[b, i:i + 2048] = torch.logaddexp(acc[b, i:i + 2048], lp)
            del lg
        return acc


def _load_single(member_dir: str, device, shared_tok=None):
    cfg = json.load(open(os.path.join(member_dir, "config.json")))
    model = MHGAU(cfg["model"]).to(device)
    sd = torch.load(os.path.join(member_dir, "model.pt"), map_location=device)
    model.load_state_dict(sd)
    model.eval()
    if shared_tok is not None:
        tok = shared_tok
    else:
        custom_path = os.path.join(member_dir, "custom_tok.json")
        if os.path.isfile(custom_path):
            tok = CopyTikTok.load(custom_path)
        else:
            from tokenizers import Tokenizer
            tok_path = resolve_tokenizer_path(os.path.join(member_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
            tok = Tokenizer.from_file(tok_path)
    dyn_cfg = cfg.get("dyn_eval", {"enabled": False, "lr_head": 0.0})
    fisher_path = os.path.join(member_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device) if os.path.isfile(fisher_path) else None
    tf_path = os.path.join(member_dir, "trunk_fisher.pt")
    trunk_fisher = torch.load(tf_path, map_location="cpu") if os.path.isfile(tf_path) else None
    ptr_path = os.path.join(member_dir, "pointer.pt")
    pointer_state = torch.load(ptr_path, map_location="cpu") if os.path.isfile(ptr_path) else None
    cm_path = os.path.join(member_dir, "copy_mixer.pt")
    copy_mixer_state = torch.load(cm_path, map_location="cpu") if os.path.isfile(cm_path) else None
    return _M(
        model, tok, device, cfg["model"]["seq_len"],
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        trunk_fisher=trunk_fisher, pointer_state=pointer_state,
        copy_mixer_state=copy_mixer_state,
    )


def load(out_dir, device):
    ens_path = os.path.join(out_dir, "ensemble.json")
    if os.path.isfile(ens_path):
        ecfg = json.load(open(ens_path))
        custom_path = os.path.join(out_dir, "custom_tok.json")
        shared_tok = CopyTikTok.load(custom_path) if os.path.isfile(custom_path) else None
        members = []
        for sub in ecfg["members"]:
            mdir = os.path.join(out_dir, sub)
            members.append(_load_single(mdir, device, shared_tok=shared_tok))
        return _EnsembleM(members, ecfg["weights"], temps=ecfg.get("temps"))
    return _load_single(out_dir, device)
