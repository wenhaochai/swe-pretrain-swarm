"""Speedrun Group B Pure-Static Hopper SM90 Multi-Scale MHGAU + SwiGLU + Compile-Away SurfaceEmbedding.

Implements Group B (`sr-18`) MHGAU anti-memorization regularizers (`0.000s` eval overhead, pure-static trunk):
  - `B18-1` (`v_diag_mode` in `{0/"coupled", 1/"raw", 2/"g_vr_raw"}`): Attention-Only Value Embeddings (`AttnOnlyVE`),
    routing `x_0 @ W_ve^T` exclusively through causal Q-K attention `A V_attn` while keeping the zero-attention
    GAU self-diagonal `diag_beta * V_diag` purely contextual (`V_raw` or `g_vr * V_raw`).
  - `B18-2` (`UNetSkipDrop`): Pre-cooldown inverted Bernoulli dropout on decoder `skip_scale` (`l >= L // 2`),
    annealed linearly to `0.0` before Cooldown SWA.
  - `B18-3` (`HoloX0Drop`): Pre-cooldown per-head inverted Bernoulli dropout on `holo_scale_q[H//4:]` and deep
    `x0_scale` (`l >= 2`), annealed linearly to `0.0` before Cooldown SWA.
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
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    mlp_dim=3072,
    layers=16,
    heads=16,
    kv_heads=16,
    gate_groups=2,
    head_dim=64,
    rope_dim=32,
    ve_gate_dim=32,
    unet_skips=True,
    use_block_attn_res=False,
    attn_res_block_size=4,
    global_shift_nope=True,
    diag_beta_low=0.05,
    diag_beta_high=0.80,
    use_ctw_isocopy=True,
    use_holo=True,
    holo_mode=1,
    use_k_ro_bias=True,
    use_lexmix_v=True,
    use_ssmax=False,
    use_attn_sink=False,
    use_recency=True,
    use_lexsym_init=True,
    v_diag_mode=0,
    s_iso_init=0.25,
    ctw0_diag_init=0.5,
    ctw0_bias_init=-2.0,
    holo_gammas=(0.35, 0.65, 0.82),
    atom_init=0.25,
    window_schedule=(1024, 2048, 8192, -1) * 4,
    window_pattern="SSSL",
    short_window=2048,
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_CAPS = {}


def parse_v_diag_mode(val) -> int:
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("0", "coupled", "default"):
            return 0
        if v in ("1", "raw", "v_raw"):
            return 1
        if v in ("2", "g_vr_raw", "gvr_raw", "lexmix_raw"):
            return 2
        raise ValueError(f"Unknown v_diag_mode={val!r}")
    iv = int(val)
    if iv not in (0, 1, 2):
        raise ValueError(f"v_diag_mode must be 0, 1, or 2 (got {val!r})")
    return iv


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
                ps[idx] = s
                char_len[idx] = len(s)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps

    def _split_system(self, text: str):
        if self.system_bodies:
            bos = "<|begin_of_text|>"
            start = len(bos) if text.startswith(bos) else 0
            if text.startswith(SYSTEM_HEADER, start):
                start_body = start + len(SYSTEM_HEADER)
                end = text.find("<|eot_id|>", start_body, start_body + 32780)
                if end >= 0:
                    idx = self.system_bodies.get(text[start_body:end])
                    if idx is not None:
                        prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                        return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        if not self.system_bodies:
            return self._enc.encode(text, allowed_special="all")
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
        if type(ids) is list or type(ids) is tuple:
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                i0 = int(ids[0])
                if 0 <= i0 < self.vocab_size:
                    s0 = self.ps[i0]
                    if s0 is not None:
                        return s0
                return self.pb[i0].decode("utf-8", errors="replace")
            if n == 2:
                i0 = int(ids[0])
                i1 = int(ids[1])
                if 0 <= i0 < self.vocab_size and 0 <= i1 < self.vocab_size:
                    s0 = self.ps[i0]
                    if s0 is not None:
                        s1 = self.ps[i1]
                        if s1 is not None:
                            return s0 + s1
                return (self.pb[i0] + self.pb[i1]).decode("utf-8", errors="replace")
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
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies=d.get("system_bodies"),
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
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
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

    yq = torch.stack(yq_list, dim=0)
    yk = torch.stack(yk_list, dim=0)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    v1 = dk.clone()
    v1[0] = False
    yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1)


def _gau_pre_from_h(
    h, x0,
    wu, wv, wq, wk, wve, veg, qn, kn, k_ro_bias,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
    v_diag_mode: int = 0,
):
    """Exact eager/CPU fallback pre-attention GAU projection from pre-normalized `h`."""
    N = h.shape[0]
    dt = h.dtype
    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt)).view(N, KV, hd)
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)

    sig = torch.sigmoid(F.linear(h[:, :veg_dim].float(), veg.view(KV, veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        vr_scaled = (g_vr * v_raw).to(dt)
        v = (vr_scaled.float() + (g_ve * ve).to(dt).float()).to(dt).contiguous()
    else:
        vr_scaled = v_raw.to(dt)
        v = (v_raw.float() + (g_ve * ve).to(dt).float()).to(dt).contiguous()

    vd_mode = int(v_diag_mode)
    if vd_mode == 0:
        v_diag = v
    elif vd_mode == 1:
        v_diag = v_raw.to(dt).contiguous()
    else:
        v_diag = vr_scaled.contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * qn.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * kn.view(1, KV, hd)
    if k_ro_bias is not None and r_dim == 32:
        kf = torch.cat([kf[:, :, :32] + k_ro_bias.view(1, KV, 32).float(), kf[:, :, 32:]], dim=-1)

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
            qf, kf, ve.float(), doc_keep.reshape(-1),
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
        if vd_mode != 0:
            v_diag = torch.where(sm, torch.zeros_like(v_diag), v_diag).contiguous()
        else:
            v_diag = v
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, v_diag, q_out, k_out


def gau_pre(
    x, x0, skip, r_scale, x0_scale, skip_scale, ln,
    wu, wv, wq, wk, wve, veg, qn, kn, k_ro_bias,
    ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
    cos, sin, doc_keep, log_pos, sink_mask,
    H: int, KV: int, hd: int, r_dim: int, veg_dim: int,
    do_shift: bool, use_holo: bool, use_lexmix_v: bool, eps: float,
    v_diag_mode: int = 0,
):
    """Exact eager/CPU fallback pre-attention GAU projection supporting `v_diag_mode` in `{0, 1, 2}`."""
    dt = x.dtype
    x_in = x * r_scale.to(dt) + x0 * x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=ln, eps=eps).to(dt)
    return _gau_pre_from_h(
        h, x0,
        wu, wv, wq, wk, wve, veg, qn, kn, k_ro_bias,
        ss_gain, rec_lin, rec_log, holo_logit, holo_scale_q, holo_scale_k, atom_q, atom_k, k_sink,
        cos, sin, doc_keep, log_pos, sink_mask,
        H, KV, hd, r_dim, veg_dim,
        do_shift, use_holo, use_lexmix_v, eps,
        v_diag_mode,
    )


def _gau_post_normed_o(
    u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU fallback post-attention GAU readout returning post-normed update `a_out`."""
    N = u.shape[0]
    dt = u.dtype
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
        g0 = ((u_f[:, :, 0, :] + c0).to(dt).float() * (av_f + db[:, :, 0:1] * v_f).to(dt).float()).to(dt)
        g1 = (u_f[:, :, 1, :] * (av_f + (c1 * db[:, :, 1:2]) * v_f).to(dt).float()).to(dt)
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


def gau_post(
    x, u, av, v, diag_beta, wo, ln_post,
    KV: int, G_q: int, g_u: int, hd: int, eps: float,
    w_ctw0=None, b_ctw0=None, w_ctw1=None, b_ctw1=None, s_iso=None,
):
    """Exact eager/CPU fallback post-attention GAU readout with Additive Isotropic CTW Bypass (`IsoCTW`)."""
    return x + _gau_post_normed_o(
        u, av, v, diag_beta, wo, ln_post,
        KV, G_q, g_u, hd, eps,
        w_ctw0, b_ctw0, w_ctw1, b_ctw1, s_iso,
    )


_PRE, _POST = gau_pre, gau_post


def compile_blocks(**kw):
    global _PRE, _POST
    if TK.USE_TRITON_KERNELS:
        return
    _PRE = torch.compile(gau_pre, **kw)
    _POST = torch.compile(gau_post, **kw)


class MHGAULayer(nn.Module):
    """Single GAU-class block jointly performing attention, copy/induction, and 4x gated FFN + optional SwiGLU."""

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
        self.v_diag_mode = parse_v_diag_mode(c.get("v_diag_mode", 0))

        sched = c.get("window_schedule")
        if sched:
            w_raw = int(sched[layer_idx % len(sched)])
            self.window = -1 if (w_raw < 0 or layer_idx == c["layers"] - 1) else w_raw
        else:
            pat = c.get("window_pattern", "SSSL").upper()
            is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == c["layers"] - 1)
            self.window = -1 if is_long else int(c.get("short_window", -1))

        self.do_shift = bool(c.get("global_shift_nope", True)) and (self.window < 0)
        self.use_block_attn_res = bool(c.get("use_block_attn_res", False))
        self.attn_res_block_size = max(1, int(c.get("attn_res_block_size", 4)))
        self.is_block_boundary = self.use_block_attn_res and (layer_idx % self.attn_res_block_size == 0)
        self.use_skip = (not self.use_block_attn_res) and bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)
        holo_mode = int(c.get("holo_mode", 0))
        holo_layer_ok = True if holo_mode >= 1 else ((layer_idx % 6) >= 2 or self.window < 0 or self.window >= 4096)
        self.use_holo = (
            bool(c.get("use_holo", False))
            and holo_layer_ok
            and (r_dim == 32)
            and (H == KV)
            and (H >= 4)
        )
        self.use_k_ro_bias = bool(c.get("use_k_ro_bias", False)) and (r_dim == 32)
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
        if self.use_k_ro_bias:
            self.k_ro_bias = nn.Parameter(torch.zeros(KV * 32))
        else:
            self.register_parameter("k_ro_bias", None)
        if self.use_block_attn_res:
            self.register_parameter("resid_scale", None)
            self.register_parameter("x0_scale", None)
            self.register_parameter("skip_scale", None)
            if layer_idx > 0:
                self.gau_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("gau_res_query", None)
        else:
            self.resid_scale = nn.Parameter(torch.full((1,), 1.1))
            self.x0_scale = nn.Parameter(torch.full((1,), 0.1))
            if self.use_skip:
                self.skip_scale = nn.Parameter(torch.full((1,), 1.0))
            else:
                self.register_parameter("skip_scale", None)
            self.register_parameter("gau_res_query", None)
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
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_gau_layernorm = nn.Parameter(torch.ones(D))
        self.mlp_dim = int(c.get("mlp_dim", 0))
        if self.mlp_dim > 0:
            self.w_gate = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_up = nn.Linear(D, self.mlp_dim, bias=False)
            self.w_down = nn.Linear(self.mlp_dim, D, bias=False)
            self.mlp_layernorm = nn.Parameter(torch.ones(D))
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
            if self.use_block_attn_res:
                self.mlp_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("mlp_res_query", None)
        else:
            self.w_gate = None
            self.w_up = None
            self.w_down = None
            self.register_parameter("mlp_layernorm", None)
            self.register_parameter("post_mlp_layernorm", None)
            self.register_parameter("mlp_res_query", None)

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
        x0_scale_eff=None, skip_scale_eff=None, holo_scale_q_eff=None,
    ):
        xs_p = self.x0_scale if x0_scale_eff is None else x0_scale_eff
        ss_p = self.skip_scale if skip_scale_eff is None else skip_scale_eff
        hsq_p = self.holo_scale_q if holo_scale_q_eff is None else holo_scale_q_eff
        u, v_attn, v_diag, q, k = _PRE(
            x, x0, skip,
            self.resid_scale, xs_p, ss_p, self.input_layernorm,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm, self.k_ro_bias,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, hsq_p, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
            self.v_diag_mode,
        )
        av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, self.window)
        x_mid = _POST(
            x, u, av, v_diag, self.diag_beta, self.w_o.weight,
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

    def forward_block_attn_res(
        self, block_residual, normed_blocks, x0,
        cos, sin, doc_keep, log_pos, sink_mask, cu_seqlens, max_seqlen: int,
        holo_scale_q_eff=None,
    ):
        hsq_p = self.holo_scale_q if holo_scale_q_eff is None else holo_scale_q_eff
        if self.gau_res_query is None:
            h = rms_norm(block_residual, self.input_layernorm, self.eps)
        else:
            h = TK.fused_block_attn_res_norm(
                block_residual, self.gau_res_query, self.input_layernorm, self.eps, normed_blocks
            )
        u, v_attn, v_diag, q, k = _gau_pre_from_h(
            h, x0,
            self.w_u.weight, self.w_v.weight, self.w_q.weight, self.w_k.weight, self.w_ve.weight,
            self.ve_gate, self.q_norm, self.k_norm, self.k_ro_bias,
            self.ss_gain, self.rec_lin, self.rec_log,
            self.holo_logit, hsq_p, self.holo_scale_k, self.atom_q, self.atom_k, self.k_sink,
            cos, sin, doc_keep, log_pos, sink_mask,
            self.H, self.KV, self.hd, self.r_dim, self.veg_dim,
            self.do_shift, self.use_holo, self.use_lexmix_v, self.eps,
            self.v_diag_mode,
        )
        av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, self.window)
        a_out = _gau_post_normed_o(
            u, av, v_diag, self.diag_beta, self.w_o.weight,
            self.post_gau_layernorm, self.KV, self.G_q, self.g_u, self.hd, self.eps,
            self.w_ctw0, self.b_ctw0, self.w_ctw1, self.b_ctw1, self.s_iso,
        )
        if self.is_block_boundary:
            nbr = F.rms_norm(block_residual.float(), (block_residual.shape[-1],), eps=self.eps).to(block_residual.dtype)
            normed_blocks = [*normed_blocks, nbr]
            residual = a_out
        else:
            residual = block_residual + a_out
        if self.mlp_dim > 0:
            h_mlp = TK.fused_block_attn_res_norm(
                residual, self.mlp_res_query, self.mlp_layernorm, self.eps, normed_blocks
            )
            dt = h_mlp.dtype
            g = F.linear(h_mlp, self.w_gate.weight.to(dt))
            up = F.linear(h_mlp, self.w_up.weight.to(dt))
            act = (F.silu(g.float()) * up.float()).to(dt)
            o_mlp = F.linear(act, self.w_down.weight.to(dt))
            block_residual = residual + rms_norm(o_mlp, self.post_mlp_layernorm, self.eps)
            return block_residual, normed_blocks
        return residual, normed_blocks


class MHGAU(nn.Module):
    """Gen-10 Hopper SM90 Inter-Layer Fused Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW Hybrid MHGAU+SwiGLU."""

    def __init__(self, c: dict, init_weights: bool = True):
        super().__init__()
        self.c = dict(c)
        self.c["v_diag_mode"] = parse_v_diag_mode(self.c.get("v_diag_mode", 0))
        V, D = c["vocab"], c["hidden"]
        self.use_block_attn_res = bool(self.c.get("use_block_attn_res", False))
        self.attn_res_block_size = max(1, int(self.c.get("attn_res_block_size", 4)))
        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([MHGAULayer(self.c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        if self.use_block_attn_res:
            self.final_input_query = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("final_input_query", None)
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self._b18_drop_masks = None
        if init_weights:
            self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def clear_b18_drop(self):
        self._b18_drop_masks = None

    @torch.no_grad()
    def set_b18_drop(self, p_skip: float = 0.0, p_holo: float = 0.0, p_x0: float = 0.0, step_seed: int = 0):
        p_skip = float(p_skip)
        p_holo = float(p_holo)
        p_x0 = float(p_x0)
        if p_skip <= 0.0 and p_holo <= 0.0 and p_x0 <= 0.0:
            self._b18_drop_masks = None
            return
        L = len(self.layers)
        if L == 0:
            self._b18_drop_masks = None
            return
        H = self.layers[0].H
        q_sz = H // 4
        gen = torch.Generator(device="cpu").manual_seed(int(step_seed) & 0x7FFFFFFFFFFFFFFF)
        u_skip = torch.rand(L, generator=gen)
        u_x0 = torch.rand(L, generator=gen)
        u_holo = torch.rand((L, H), generator=gen)

        g_skip = []
        g_x0 = []
        g_holo_cpu = torch.ones((L, H), dtype=torch.float32)
        keep_skip = 1.0 - p_skip
        keep_x0 = 1.0 - p_x0
        keep_holo = 1.0 - p_holo

        for i, blk in enumerate(self.layers):
            if p_skip > 0.0 and blk.use_skip:
                g_skip.append((1.0 / keep_skip) if float(u_skip[i].item()) < keep_skip else 0.0)
            else:
                g_skip.append(1.0)
            if p_x0 > 0.0 and i >= 2:
                g_x0.append((1.0 / keep_x0) if float(u_x0[i].item()) < keep_x0 else 0.0)
            else:
                g_x0.append(1.0)
            if p_holo > 0.0 and blk.use_holo and H > q_sz:
                m = (u_holo[i, q_sz:] < keep_holo).to(torch.float32) * (1.0 / keep_holo)
                g_holo_cpu[i, q_sz:] = m

        dev = self.embed.weight.device
        g_holo_dev = g_holo_cpu.to(device=dev, non_blocking=True) if p_holo > 0.0 else None
        self._b18_drop_masks = (g_skip, g_x0, g_holo_dev)

    def _eff_layer_scales(self, i: int):
        blk = self.layers[i]
        if (not self.training) or (self._b18_drop_masks is None):
            return blk.x0_scale, blk.skip_scale, blk.holo_scale_q
        g_skip, g_x0, g_holo_dev = self._b18_drop_masks
        xs = blk.x0_scale if (blk.x0_scale is None or g_x0[i] == 1.0) else (blk.x0_scale * g_x0[i])
        ss = blk.skip_scale if (blk.skip_scale is None or g_skip[i] == 1.0) else (blk.skip_scale * g_skip[i])
        hsq = (
            blk.holo_scale_q
            if (blk.holo_scale_q is None or g_holo_dev is None)
            else (blk.holo_scale_q * g_holo_dev[i])
        )
        return xs, ss, hsq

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
        if self.final_input_query is not None:
            self.final_input_query.zero_()

        for blk in self.layers:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            blk.ve_gate.zero_()
            blk.diag_beta.copy_(blk._make_beta_init().to(blk.diag_beta.device))
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.k_ro_bias is not None:
                blk.k_ro_bias.zero_()
            if blk.resid_scale is not None:
                blk.resid_scale.fill_(1.1)
            if blk.x0_scale is not None:
                blk.x0_scale.fill_(0.1)
            if blk.skip_scale is not None:
                blk.skip_scale.fill_(1.0)
            if blk.gau_res_query is not None:
                blk.gau_res_query.zero_()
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
                if blk.mlp_res_query is not None:
                    blk.mlp_res_query.zero_()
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

    def embed_tokens(self, ids_flat: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids_flat)
        import lexical
        return lexical.embed(ids_flat, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return
        ids = torch.arange(self.embed.weight.shape[0], device=self.embed.weight.device)
        self.embed.weight.copy_(self.embed_tokens(ids))
        self.surface_rows = None
        self._ws_dirty = True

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
        raw = self.embed_tokens(ids_flat).to(dt)
        drop_p = float(getattr(self, "train_drop_p", 0.0))
        if self.training and drop_p > 0.0:
            raw = F.dropout(raw, p=drop_p, training=True)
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
            if self.use_block_attn_res:
                block_residual = raw
                normed_blocks = []
                for i, blk in enumerate(self.layers):
                    sk_mask = sink_global if blk.window < 0 else sink_loc
                    if direct_leaf:
                        lv = bf16_layer_views[i]
                        W_uvqk_l, W_o_l = lv[0], lv[1]
                        W_gu_l, W_down_l = (lv[2], lv[3]) if len(lv) >= 4 else (None, None)
                    else:
                        W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
                        W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

                    if blk.gau_res_query is None:
                        h = TK.fused_rms_norm(block_residual, blk.input_layernorm, blk.eps)
                    else:
                        h = TK.fused_block_attn_res_norm(
                            block_residual, blk.gau_res_query, blk.input_layernorm, blk.eps, normed_blocks
                        )

                    _, _, hsq_i = self._eff_layer_scales(i)
                    vd_mode = blk.v_diag_mode
                    proj, q, k, v_attn, v_diag_sep = TK._GGPreFn.apply(
                        h,
                        ve_all if i == 0 else None,
                        ve_all_det, dve_box,
                        W_uvqk_l,
                        None if direct_leaf else blk.w_u.weight,
                        None if direct_leaf else blk.w_v.weight,
                        None if direct_leaf else blk.w_q.weight,
                        None if direct_leaf else blk.w_k.weight,
                        blk.ve_gate, blk.q_norm, blk.k_norm, blk.k_ro_bias,
                        blk.ss_gain, blk.rec_lin, blk.rec_log,
                        blk.holo_logit, hsq_i, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                        holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                        blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                        blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                        vd_mode,
                    )
                    av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, blk.window)
                    v_post = v_attn if vd_mode == 0 else v_diag_sep
                    nbr, residual = TK._GGPostOnlyFn.apply(
                        block_residual, proj, av, v_post, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, blk.is_block_boundary, direct_leaf, blk.eps,
                    )
                    if blk.is_block_boundary:
                        normed_blocks = [*normed_blocks, nbr]

                    if blk.mlp_dim > 0:
                        h_mlp = TK.fused_block_attn_res_norm(
                            residual, blk.mlp_res_query, blk.mlp_layernorm, blk.eps, normed_blocks
                        )
                        block_residual = TK._SwiGLUPostOnlyFn.apply(
                            residual, h_mlp,
                            W_gu_l,
                            None if direct_leaf else blk.w_gate.weight,
                            None if direct_leaf else blk.w_up.weight,
                            W_down_l,
                            None if direct_leaf else blk.w_down.weight,
                            blk.post_mlp_layernorm,
                            direct_leaf, blk.eps,
                        )
                    else:
                        block_residual = residual

                if normed_blocks:
                    return TK.fused_block_attn_res_norm(
                        block_residual, self.final_input_query, self.norm, self.c["eps"], normed_blocks
                    )
                return TK.fused_rms_norm(block_residual, self.norm, self.c["eps"])

            n_enc = L // 2
            skips = []
            x = raw

            b0 = self.layers[0]
            xs0, _, _ = self._eff_layer_scales(0)
            h = TK.fused_gg_res_mix_norm(
                x, x0, None,
                b0.resid_scale, xs0, None,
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

                _, _, hsq_i = self._eff_layer_scales(i)
                vd_mode = blk.v_diag_mode
                proj, q, k, v_attn, v_diag_sep = TK._GGPreFn.apply(
                    h,
                    ve_all if i == 0 else None,
                    ve_all_det, dve_box,
                    W_uvqk_l,
                    None if direct_leaf else blk.w_u.weight,
                    None if direct_leaf else blk.w_v.weight,
                    None if direct_leaf else blk.w_q.weight,
                    None if direct_leaf else blk.w_k.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm, blk.k_ro_bias,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, hsq_i, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                    blk.use_holo, blk.use_lexmix_v, direct_leaf, blk.eps,
                    vd_mode,
                )
                av = gau_varlen_attn(q, k, v_attn, cu_seqlens, max_seqlen, blk.window)
                v_post = v_attn if vd_mode == 0 else v_diag_sep

                if blk.mlp_dim > 0:
                    x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v_post, blk.diag_beta,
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
                        xs_nxt, ss_nxt, _ = self._eff_layer_scales(i + 1)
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
                            nxt.resid_scale, xs_nxt, ss_nxt if (skip_is_self or skip_next is not None) else None,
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
                    xs_nxt, ss_nxt, _ = self._eff_layer_scales(i + 1)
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
                        x, proj, av, v_post, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, xs_nxt, ss_nxt if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, direct_leaf, blk.eps,
                    )
                    if i < n_enc and not skip_is_self:
                        skips.append(x)
                else:
                    return TK._GGPostFinalNormFn.apply(
                        x, proj, av, v_post, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, None if direct_leaf else blk.w_o.weight,
                        blk.post_gau_layernorm, self.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, direct_leaf, blk.eps,
                    )

        x0 = rms_norm(raw, self.emb_norm, self.c["eps"])
        if self.use_block_attn_res:
            block_residual = raw
            normed_blocks = []
            for i, blk in enumerate(self.layers):
                sk_mask = sink_global if blk.window < 0 else sink_loc
                _, _, hsq_i = self._eff_layer_scales(i)
                block_residual, normed_blocks = blk.forward_block_attn_res(
                    block_residual, normed_blocks, x0,
                    cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                    holo_scale_q_eff=hsq_i,
                )
            if normed_blocks:
                return TK.fused_block_attn_res_norm(
                    block_residual, self.final_input_query, self.norm, self.c["eps"], normed_blocks
                )
            return rms_norm(block_residual, self.norm, self.c["eps"])
        n_enc = L // 2
        skips = []
        x = raw
        for i, blk in enumerate(self.layers):
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            xs_i, ss_i, hsq_i = self._eff_layer_scales(i)
            x = blk(
                x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen,
                x0_scale_eff=xs_i, skip_scale_eff=ss_i, holo_scale_q_eff=hsq_i,
            )
            if i < n_enc:
                skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])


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


class _M:
    """Stateless pure-static Spec §6 model wrapper (zero cross-call state)."""

    def __init__(self, model: MHGAU, tok, device, context: int, logit_temp: float = 1.0):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.logit_temp = float(logit_temp)
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
        self._rope = rope_tables(self.context, r_dim, model.c["rope_theta"], device)
        V = int(model.c["vocab"])
        role_tbl = build_vocab_role_tables(tok, V, model.c.get("bos_id", BOS_ID), self.eos_id)
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(role_tbl.get("eot_id", -1))
        self._head_cast = None
        self._head_cast_key = None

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

    def _get_head_fp32(self, extra_inv_temp: float = 1.0):
        w_src = self.model.lm_head.weight
        eff_inv_t = float(extra_inv_temp) / float(self.logit_temp)
        w_key = (w_src._version, w_src.data_ptr(), w_src.device, round(eff_inv_t, 8))
        if self._head_cast is None or self._head_cast_key != w_key:
            W_tmp = w_src.detach().float()
            if abs(eff_inv_t - 1.0) > 1e-6:
                W_tmp = W_tmp * eff_inv_t
            self._head_cast = W_tmp
            self._head_cast_key = w_key
        return self._head_cast

    def _hidden_from_pos(self, ids_flat, pos_ids, doc_keep, cu, max_seqlen: int, log_pos, sink_local):
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        return self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max_seqlen, log_pos=log_pos, sink_local=sink_local)

    @torch.no_grad()
    def logits(self, ids):
        is_cuda = (torch.device(self.device).type == "cuda")
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
        if is_cuda and prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            ids = ids.to(self.device)
            B, T = ids.shape
            assert T <= self.context
            if B * T == 0:
                return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)
            h = self._hidden_from_pos(ids_flat, pos_ids, doc_keep, cu, max(1, T), log_pos, sink_local)
            W_f = self._get_head_fp32(1.0)
            out = torch.empty(B * T, W_f.shape[0], dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i:i + 4096] = F.linear(h[i:i + 4096].float(), W_f)
            return out.view(B, T, -1)
        finally:
            if is_cuda and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True


class _EnsembleM:
    """Stateless pure-static probability-space linear / PoE hybrid ensemble of `_M` members."""

    def __init__(self, members, weights, tok, device, context: int, inv_temps=None, beta_geo: float = 0.0):
        assert len(members) >= 1 and len(members) == len(weights)
        w = np.asarray(weights, dtype=np.float64)
        w = np.maximum(w, 1e-8)
        w = w / w.sum()
        self.members = members
        self.weights = [float(x) for x in w]
        self.log_weights = [float(math.log(x)) for x in w]
        if inv_temps is not None and len(inv_temps) == len(members):
            self.inv_temps = [float(x) for x in inv_temps]
        else:
            self.inv_temps = [1.0] * len(members)
        self.beta_geo = float(min(1.0, max(0.0, float(beta_geo))))
        self.tok = tok
        self.device = torch.device(device)
        self.context = int(context)
        self.bos_id = None
        self.eos_id = members[0].eos_id
        self.eot_id = members[0].eot_id
        self._is_custom = isinstance(tok, CopyTikTok)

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
        is_cuda = (torch.device(self.device).type == "cuda")
        prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if is_cuda else False
        if is_cuda and prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            ids = ids.to(self.device)
            B, T = ids.shape
            assert T <= self.context
            V = int(self.members[0].model.c["vocab"])
            BT = B * T
            if BT == 0:
                return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
            cu, _, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
            ids_flat = ids.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == self.eot_id) if self.eot_id >= 0 else (~doc_keep)

            h_list = [
                m._hidden_from_pos(ids_flat, pos_ids, doc_keep, cu, max(1, T), log_pos, sink_local)
                for m in self.members
            ]
            W_list = [m._get_head_fp32(tau) for m, tau in zip(self.members, self.inv_temps)]

            bg = self.beta_geo
            use_lin = bg < (1.0 - 1e-7)
            use_geo = bg > 1e-7
            log_1m_b = math.log(max(1e-12, 1.0 - bg)) if (use_lin and use_geo) else 0.0
            log_b = math.log(max(1e-12, bg)) if (use_lin and use_geo) else 0.0

            out = torch.empty((BT, V), dtype=torch.float32, device=self.device)
            chunk = 4096
            acc_lin = None
            acc_geo = None
            for i in range(0, BT, chunk):
                j = min(BT, i + chunk)
                m_rows = j - i
                if use_lin:
                    if acc_lin is None or acc_lin.shape[0] != m_rows:
                        acc_lin = torch.empty((m_rows, V), dtype=torch.float32, device=self.device)
                if use_geo:
                    if acc_geo is None or acc_geo.shape[0] != m_rows:
                        acc_geo = torch.empty((m_rows, V), dtype=torch.float32, device=self.device)
                for k_idx, (h_k, W_k, w_k, lw_k) in enumerate(zip(h_list, W_list, self.weights, self.log_weights)):
                    lg_k = F.linear(h_k[i:j].float(), W_k)
                    lp_k = F.log_softmax(lg_k, dim=-1)
                    del lg_k
                    if use_geo:
                        if k_idx == 0:
                            torch.mul(lp_k, w_k, out=acc_geo)
                        else:
                            acc_geo.add_(lp_k, alpha=w_k)
                    if use_lin:
                        lp_k.add_(lw_k)
                        if k_idx == 0:
                            acc_lin.copy_(lp_k)
                        else:
                            torch.logaddexp(acc_lin, lp_k, out=acc_lin)
                    del lp_k
                if use_lin and not use_geo:
                    out[i:j].copy_(acc_lin)
                elif use_geo and not use_lin:
                    out[i:j] = F.log_softmax(acc_geo, dim=-1)
                else:
                    lp_geo = F.log_softmax(acc_geo, dim=-1)
                    lp_geo.add_(log_b)
                    acc_lin.add_(log_1m_b)
                    torch.logaddexp(acc_lin, lp_geo, out=out[i:j])
                    del lp_geo
            del h_list, acc_lin, acc_geo
            return out.view(B, T, V)
        finally:
            if is_cuda and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True


def _load_single(member_dir: str, device, shared_tok=None):
    dev = torch.device(device)
    with open(os.path.join(member_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with torch.device("meta"):
        model = MHGAU(cfg["model"], init_weights=False)
    sd = torch.load(os.path.join(member_dir, "model.pt"), map_location=dev, weights_only=True)
    sd = {
        k: (
            v
            if (v.device == dev and v.dtype == torch.float32 and v.is_contiguous())
            else v.to(device=dev, dtype=torch.float32).contiguous()
        )
        for k, v in sd.items()
    }
    model.load_state_dict(sd, assign=True)
    model._const_one = torch.ones(1, dtype=torch.float32, device=dev)
    model._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
    model._packed_ws = None
    model._ws_dirty = True
    model.clear_b18_drop()
    model.eval()
    if shared_tok is not None:
        tok = shared_tok
    else:
        custom_path = os.path.join(member_dir, "custom_tok.json")
        if os.path.isfile(custom_path):
            tok = CopyTikTok.load(custom_path)
        else:
            from tokenizers import Tokenizer
            tok_path = resolve_tokenizer_path(
                os.path.join(member_dir, "tokenizer.json"), cfg.get("tokenizer_path", "")
            )
            tok = Tokenizer.from_file(tok_path)
    logit_temp = float(cfg.get("logit_temp", 1.0))
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), logit_temp=logit_temp)


def load(out_dir, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ens_path = os.path.join(out_dir, "ensemble_cfg.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            ecfg = json.load(f)
        custom_path = os.path.join(out_dir, "custom_tok.json")
        tok = CopyTikTok.load(custom_path)
        members = [
            _load_single(os.path.join(out_dir, m_sub), device, shared_tok=tok)
            for m_sub in ecfg["members"]
        ]
        ctx = min(m.context for m in members)
        return _EnsembleM(
            members,
            ecfg["weights"],
            tok,
            device,
            ctx,
            inv_temps=ecfg.get("inv_temps"),
            beta_geo=float(ecfg.get("beta_geo", 0.0)),
        )
    return _load_single(out_dir, device)
