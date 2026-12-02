"""Pure-Static Hopper SM90 Serial `Qwen3 + K/V ShortConv + Untied VE + Bigram Smear + BlockAttnRes + Asymmetric Softcap`.

Group A (`[A][15m]`, `sr-04/exp05-a-qwen3-vesmear-attnres-15m`):
  - Pure-static `16L x 1024D` (`I = 2560`, `H = 16, KV = 4, hd = 64`, full-64D RoPE `theta = 500,000`, `3:1` `SWA-2048 : Full-32K`
    at layers `3, 7, 11, 15`) non-GAU causal Transformer trunk.
  - `<eos>`-isolated 4-tap identity-residual causal depthwise `K/V ShortConv` before per-head QK-RMSNorm & RoPE.
  - 4-block untied gated token Value Embeddings (`num_ve_tables = 4`, `4 x [32768, 256]`, zero matmul FLOPs) on layers `1..15`
    + `<eos>`-isolated Bigram `SmearGate` at token entry.
  - 4-block fused SM90 Triton `BlockAttnRes` (`n_layers_per_attn_res_block = 4`) aligned 1-to-1 with `Full-32K` global layers.
  - Asymmetric Sigmoid Logit Softcap (`23 * sigmoid((z + 5.0) / 7.5)`) fused into SM90 396-CTA `FusedDenseBF16CE` and `_M.logits`.
  - Compile-away `DualSurface` (`InSurface` + `SurfHead`) folding bit-exactly (`diff = 0.0`) before checkpoint save (`0.000 s` score cost).
"""
import base64
import inspect
import json
import math
import os
import re
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cuda_kernels import apply_logit_softcap
import inkling_attnres as AR
import lexical as LEX
from short_decode import decode as _short_decode

BOS_ID, EOS_ID = 128000, 128001

TK = types.SimpleNamespace(_HAS_TRITON=bool(AR.HAS_TRITON), _TRITON_CPU=False)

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
    mlp_dim=2560,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    rope_dim=64,
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
    window_pattern="SSSL",
    short_window=2048,
    window_schedule=(),
    use_kv_sconv=True,
    logit_softcap=False,
    num_ve_tables=4,
    ve_gate_dim=32,
    use_smear=True,
    smear_gate_dim=24,
    use_attn_res=True,
    n_layers_per_attn_res_block=4,
)

_FA3_CAPS = {}


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by `tiktoken` with O(N) bit-exact contiguous UTF-8 character offsets."""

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

    def encode_array(self, text: str) -> np.ndarray:
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return np.asarray(self._enc.encode(text, allowed_special="all"), dtype=np.uint32)

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    decode = _short_decode

    def token_bytes(self, tid: int) -> bytes:
        return self.pb[int(tid)]

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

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
            s_tail = buf.decode("utf-8", errors="replace")
            end = pos + len(s_tail)
            for j in range(read, n - 1):
                out[j] = (pos, pos)
            out[n - 1] = (pos, end)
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
    """Constructs RFC-8259 escape conjugate & canonicalization tables over `CopyTikTok`."""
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
    """Zero-overhead guard ensuring dout reaching FlashAttention-3 C++ backward always has stride(-1) == 1."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int = 16, KV: int = 4, hd: int = 64):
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
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(31, 0))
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
        wl = int(window - 1) if window > 0 else None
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


def _cpu_varlen_causal_attn(q, k, v, cu_seqlens, window: int):
    """Low-memory tiled CPU varlen GQA fallback matching `window_size=(window - 1, 0)`."""
    outs = []
    enable_gqa = q.shape[1] != k.shape[1]
    cu = cu_seqlens.tolist()
    wl = int(window - 1) if window > 0 else -1
    tile_q = 256
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if wl < 0 or wl >= L - 1:
            yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        else:
            tiles = []
            for q0 in range(0, L, tile_q):
                q1 = min(L, q0 + tile_q)
                k0 = max(0, q0 - wl)
                qt = qi[:, :, q0:q1, :]
                kt = ki[:, :, k0:q1, :]
                vt = vi[:, :, k0:q1, :]
                q_idx = torch.arange(q0, q1, device=q.device)[:, None]
                k_idx = torch.arange(k0, q1, device=q.device)[None, :]
                mask = (k_idx <= q_idx) & ((q_idx - k_idx) <= wl)
                yt = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, enable_gqa=enable_gqa)
                tiles.append(yt)
            yi = torch.cat(tiles, dim=2)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], q.shape[2]))


@torch._dynamo.disable
def qwen_varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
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
                    causal=True, window_size=(int(window - 1), 0),
                )
                return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen, window)
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, window)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (w.shape[0],), w.float(), eps)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_f32(x, w, eps).to(x.dtype)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos().contiguous(), emb.sin().contiguous()


def apply_rotary_f32(xf: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, r_dim: int) -> torch.Tensor:
    if r_dim <= 0:
        return xf
    if r_dim == xf.shape[-1]:
        d = r_dim // 2
        rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
        return xf * cos[:, None, :] + rot * sin[:, None, :]
    xr, xs = xf[..., :r_dim], xf[..., r_dim:]
    d = r_dim // 2
    rot = torch.cat([-xr[..., d:], xr[..., :d]], dim=-1)
    xr_out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr_out, xs], dim=-1)


def causal_sconv4_f32(
    u: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """`<eos>`-isolated 4-tap identity-residual causal depthwise conv (`u*(1+w[3]) + u1*w[2] + u2*w[1] + u3*w[0]`)."""
    N, C = u.shape
    uf = u.float()
    wf = w.float().squeeze(1)
    out = uf * (1.0 + wf[3])
    if N > 1:
        u1 = torch.cat([uf.new_zeros((1, C)), uf[:-1]], dim=0) * same1
        out = out + u1 * wf[2]
    if N > 2:
        u2 = torch.cat([uf.new_zeros((2, C)), uf[:-2]], dim=0) * same2
        out = out + u2 * wf[1]
    if N > 3:
        u3 = torch.cat([uf.new_zeros((3, C)), uf[:-3]], dim=0) * same3
        out = out + u3 * wf[0]
    return out


def apply_smear_gate(
    x: torch.Tensor,
    same1: torch.Tensor,
    smear_gw: torch.Tensor,
    smear_gb: torch.Tensor,
    smear_scale: torch.Tensor,
    gate_dim: int,
) -> torch.Tensor:
    """`<eos>`-isolated causal token-entry Bigram SmearGate."""
    N, D = x.shape
    if N <= 1:
        return x
    xf = x.float()
    prev = torch.cat([xf.new_zeros((1, D)), xf[:-1]], dim=0) * same1
    g = torch.sigmoid(
        F.linear(xf[:, :gate_dim], smear_gw.squeeze(0).float(), smear_gb.float())
    )
    out = xf + (smear_scale.float() * g) * prev
    return out.to(x.dtype)


def _qwen_pre_eager(
    h_in: torch.Tensor,
    input_layernorm: torch.Tensor,
    w_qkv: torch.Tensor,
    k_sconv,
    v_sconv,
    ve,
    ve_gate,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    r_dim: int,
    ve_gate_dim: int,
    eps: float,
    act_dtype: torch.dtype,
):
    N = h_in.shape[0]
    d_q = H * hd
    d_kv = KV * hd
    x_norm = rms_norm_f32(h_in, input_layernorm, eps).to(act_dtype)
    qkv = F.linear(x_norm, w_qkv)
    q_raw = qkv[:, :d_q]
    k_raw = qkv[:, d_q:d_q + d_kv]
    v_raw = qkv[:, d_q + d_kv:]
    if k_sconv is not None:
        k_f = causal_sconv4_f32(k_raw, k_sconv, same1, same2, same3)
        v_f = causal_sconv4_f32(v_raw, v_sconv, same1, same2, same3)
    else:
        k_f = k_raw.float()
        v_f = v_raw.float()
    qf = rms_norm_f32(q_raw.view(N, H, hd), q_norm, eps)
    kf = rms_norm_f32(k_f.view(N, KV, hd), k_norm, eps)
    q = apply_rotary_f32(qf, cos, sin, r_dim).to(act_dtype)
    k = apply_rotary_f32(kf, cos, sin, r_dim).to(act_dtype)
    vf = v_f.view(N, KV, hd)
    if ve is not None and ve_gate is not None:
        gate = 2.0 * torch.sigmoid(
            F.linear(x_norm[:, :ve_gate_dim].float(), ve_gate.squeeze(0).float())
        )
        vf = vf + gate.unsqueeze(-1) * ve.float()
    v = vf.to(act_dtype)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _qwen_mlp_eager(
    m_in: torch.Tensor,
    residual_f32: torch.Tensor,
    post_attention_layernorm: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    eps: float,
    act_dtype: torch.dtype,
) -> torch.Tensor:
    m_norm = rms_norm_f32(m_in, post_attention_layernorm, eps).to(act_dtype)
    gu = F.linear(m_norm, w_gu)
    gate, up = gu.chunk(2, dim=-1)
    act = (F.silu(gate.float()) * up.float()).to(act_dtype)
    m_out = F.linear(act, w_down)
    return (residual_f32 + m_out.float()).to(act_dtype)


_QWEN_PRE_COMPILED = None
_QWEN_MLP_COMPILED = None


class Qwen3Block(nn.Module):
    """Serial `Qwen3` block with `<eos>`-isolated 4-tap K/V ShortConv, Untied Gated VE, and BlockAttnRes."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        D = int(c["hidden"])
        I = int(c["mlp_dim"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        self.D = D
        self.mlp_dim = I
        self.H = H
        self.KV = KV
        self.hd = hd
        self.r_dim = int(c.get("rope_dim", hd))
        self.eps = float(c.get("eps", 1e-5))
        self.ve_gate_dim = int(c.get("ve_gate_dim", 32))

        w_sched = c.get("window_schedule")
        if w_sched and len(w_sched) > 0:
            self.window = int(w_sched[layer_idx]) if layer_idx < len(w_sched) else -1
        else:
            pat = str(c.get("window_pattern", "SSSL")).upper() or "L"
            ch = pat[layer_idx % len(pat)]
            self.window = -1 if ch == "L" else int(c.get("short_window", 2048))

        self.use_kv_sconv = bool(c.get("use_kv_sconv", True))
        self.num_ve_tables = int(c.get("num_ve_tables", 0))
        self.has_ve = (self.num_ve_tables > 0) and (layer_idx >= 1)
        self.ve_table_idx = ((layer_idx - 1) % self.num_ve_tables) if self.has_ve else -1

        self.use_attn_res = bool(c.get("use_attn_res", True))
        ar_blk = max(1, int(c.get("n_layers_per_attn_res_block", 4)))
        self.is_block_boundary = self.use_attn_res and (layer_idx % ar_blk == 0)

        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.use_kv_sconv:
            self.k_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
        else:
            self.register_parameter("k_sconv", None)
            self.register_parameter("v_sconv", None)

        if self.has_ve:
            self.ve_gate = nn.Parameter(torch.zeros(1, KV, self.ve_gate_dim))
        else:
            self.register_parameter("ve_gate", None)

        if self.use_attn_res:
            if layer_idx > 0:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("attn_res_query", None)
            self.mlp_res_query = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("attn_res_query", None)
            self.register_parameter("mlp_res_query", None)

    def forward(
        self,
        block_residual: torch.Tensor,
        normed_blocks: list,
        ve_tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        w_qkv: torch.Tensor,
        wo: torch.Tensor,
        w_gu: torch.Tensor,
        w_down: torch.Tensor,
        act_dtype: torch.dtype,
        pre_fn,
        mlp_fn,
    ):
        N = block_residual.shape[0]
        if self.use_attn_res and self.attn_res_query is not None:
            h_in = AR.block_attn_res(normed_blocks, block_residual, self.attn_res_query, self.eps)
        else:
            h_in = block_residual

        q, k, v = pre_fn(
            h_in,
            self.input_layernorm,
            w_qkv,
            self.k_sconv,
            self.v_sconv,
            ve_tensor,
            self.ve_gate,
            self.q_norm,
            self.k_norm,
            cos,
            sin,
            same1,
            same2,
            same3,
            self.H,
            self.KV,
            self.hd,
            self.r_dim,
            self.ve_gate_dim,
            self.eps,
            act_dtype,
        )

        eff_win = self.window if (self.window > 0 and self.window < max_seqlen) else -1
        attn_out = qwen_varlen_attn(q, k, v, cu_seqlens, max_seqlen, eff_win).reshape(N, self.H * self.hd)
        a_out = F.linear(attn_out, wo)

        if self.use_attn_res:
            if self.is_block_boundary:
                normed_br = F.rms_norm(block_residual.float(), (self.D,), eps=self.eps).to(act_dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual_f32 = a_out.float()
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual_f32 = block_residual.float() + a_out.float()
            m_in = AR.block_attn_res(mlp_blocks, residual_f32, self.mlp_res_query, self.eps)
        else:
            normed_br = None
            residual_f32 = block_residual.float() + a_out.float()
            m_in = residual_f32

        out = mlp_fn(
            m_in,
            residual_f32,
            self.post_attention_layernorm,
            w_gu,
            w_down,
            self.eps,
            act_dtype,
        )
        return out, normed_br


class Qwen3VESmearAttnRes(nn.Module):
    """Pure-Static Hopper SM90 Serial `Qwen3` + `K/V ShortConv` + `Untied VE` + `Bigram Smear` + `BlockAttnRes`."""

    def __init__(self, c: dict):
        super().__init__()
        merged = dict(CONFIG)
        merged.update(c)
        self.c = merged
        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        self.eps = float(self.c.get("eps", 1e-5))

        self.embed = nn.Embedding(V, D)
        self.emb_norm = nn.Parameter(torch.ones(D))

        self.use_smear = bool(self.c.get("use_smear", True))
        self.smear_gate_dim = int(self.c.get("smear_gate_dim", 24))
        if self.use_smear:
            self.smear_gw = nn.Parameter(torch.zeros(1, 1, self.smear_gate_dim))
            self.smear_gb = nn.Parameter(torch.full((1,), -2.0))
            self.smear_scale = nn.Parameter(torch.full((1,), 0.05))
        else:
            self.register_parameter("smear_gw", None)
            self.register_parameter("smear_gb", None)
            self.register_parameter("smear_scale", None)

        self.num_ve_tables = int(self.c.get("num_ve_tables", 0))
        if self.num_ve_tables > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(self.num_ve_tables)])
        else:
            self.ve_embeds = nn.ModuleList()

        self.layers = nn.ModuleList([Qwen3Block(self.c, i) for i in range(int(self.c["layers"]))])

        self.use_attn_res = bool(self.c.get("use_attn_res", True))
        if self.use_attn_res:
            self.final_input_query = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("final_input_query", None)

        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self._packed_ws = None
        self._ws_dirty = True
        self._compile_disabled = False
        self._compiled_ready = False
        self.reset_parameters()

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def disable_compile(self):
        self._compile_disabled = True

    def compile_blocks(self, dynamic: bool = False):
        global _QWEN_PRE_COMPILED, _QWEN_MLP_COMPILED
        if _QWEN_PRE_COMPILED is None:
            _QWEN_PRE_COMPILED = torch.compile(_qwen_pre_eager, dynamic=dynamic)
        if _QWEN_MLP_COMPILED is None:
            _QWEN_MLP_COMPILED = torch.compile(_qwen_mlp_eager, dynamic=dynamic)
        self._compiled_ready = True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._ws_dirty = True
        return res

    @torch.no_grad()
    def _refresh_packed_ws(self, dt: torch.dtype):
        L = len(self.layers)
        if L == 0:
            return []
        dev = self.embed.weight.device
        need_alloc = (
            self._packed_ws is None
            or len(self._packed_ws) != L
            or self._packed_ws[0][0].dtype != dt
            or self._packed_ws[0][0].device != dev
        )
        if need_alloc:
            views = []
            for blk in self.layers:
                d_q = blk.H * blk.hd
                d_kv = blk.KV * blk.hd
                views.append((
                    torch.empty((d_q + 2 * d_kv, blk.D), dtype=dt, device=dev),
                    torch.empty((blk.D, d_q), dtype=dt, device=dev),
                    torch.empty((2 * blk.mlp_dim, blk.D), dtype=dt, device=dev),
                    torch.empty((blk.D, blk.mlp_dim), dtype=dt, device=dev),
                ))
            self._packed_ws = views
        for i, blk in enumerate(self.layers):
            w_qkv, wo, w_gu, w_down = self._packed_ws[i]
            d_q = blk.H * blk.hd
            d_kv = blk.KV * blk.hd
            w_qkv[:d_q].copy_(blk.q_proj.weight)
            w_qkv[d_q:d_q + d_kv].copy_(blk.k_proj.weight)
            w_qkv[d_q + d_kv:].copy_(blk.v_proj.weight)
            wo.copy_(blk.o_proj.weight)
            w_gu[:blk.mlp_dim].copy_(blk.gate_proj.weight)
            w_gu[blk.mlp_dim:].copy_(blk.up_proj.weight)
            w_down.copy_(blk.down_proj.weight)
        self._ws_dirty = False
        return self._packed_ws

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(seed)
        D = int(self.c["hidden"])

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, std=1.0, a=-2.0, b=2.0, generator=g)
            return t.to(self.embed.weight.device)

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.emb_norm.fill_(1.0)
        self.norm.fill_(1.0)

        if self.use_smear:
            self.smear_gw.copy_(tn(self.smear_gw.shape) / math.sqrt(self.smear_gate_dim))
            self.smear_gb.fill_(-2.0)
            self.smear_scale.fill_(0.05)

        for ve_emb in self.ve_embeds:
            ve_emb.weight.copy_(0.25 * tn(ve_emb.weight.shape) / math.sqrt(D))

        if self.final_input_query is not None:
            self.final_input_query.zero_()

        for blk in self.layers:
            blk.input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            for lin in (blk.o_proj, blk.down_proj):
                lin.weight.copy_(0.5 * tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            if blk.k_sconv is not None:
                blk.k_sconv.zero_()
                blk.v_sconv.zero_()
            if blk.ve_gate is not None:
                blk.ve_gate.zero_()
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            if blk.mlp_res_query is not None:
                blk.mlp_res_query.zero_()

        self._ws_dirty = True

    @staticmethod
    def _build_same_doc_masks(doc_keep: torch.Tensor):
        s1_b = doc_keep.reshape(-1).bool()
        N = s1_b.shape[0]
        if N <= 1:
            z = s1_b.to(torch.float32).unsqueeze(-1)
            return z, z, z
        s2_b = torch.zeros_like(s1_b)
        s2_b[1:] = s1_b[1:] & s1_b[:-1]
        s3_b = torch.zeros_like(s1_b)
        if N > 2:
            s3_b[2:] = s2_b[2:] & s1_b[:-2]
        return (
            s1_b.to(torch.float32).unsqueeze(-1),
            s2_b.to(torch.float32).unsqueeze(-1),
            s3_b.to(torch.float32).unsqueeze(-1),
        )

    def hidden(
        self,
        ids_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_keep: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        log_pos=None,
        sink_local=None,
        bf16_layer_views=None,
        w_ve_all_leaf=None,
        return_mid: bool = False,
    ):
        use_bf16 = ids_flat.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            raw = LEX.embed(ids_flat, self.embed.weight, self.surface_rows).to(dt)
        else:
            raw = self.embed(ids_flat).to(dt)

        x = rms_norm(raw, self.emb_norm, self.eps)
        same1, same2, same3 = self._build_same_doc_masks(doc_keep)
        if self.use_smear:
            x = apply_smear_gate(x, same1, self.smear_gw, self.smear_gb, self.smear_scale, self.smear_gate_dim)

        N = ids_flat.shape[0]
        ve_Lookup = []
        if self.num_ve_tables > 0:
            KV = int(self.c["kv_heads"])
            hd = int(self.c["head_dim"])
            for ve_emb in self.ve_embeds:
                ve_Lookup.append(ve_emb(ids_flat).to(dt).view(N, KV, hd))

        use_compiled = (
            self._compiled_ready
            and not self._compile_disabled
            and torch.is_grad_enabled()
            and x.is_cuda
            and _QWEN_PRE_COMPILED is not None
        )
        pre_fn = _QWEN_PRE_COMPILED if use_compiled else _qwen_pre_eager
        mlp_fn = _QWEN_MLP_COMPILED if use_compiled else _qwen_mlp_eager

        if bf16_layer_views is not None:
            layer_ws = bf16_layer_views
        elif not torch.is_grad_enabled():
            if self._ws_dirty or self._packed_ws is None or self._packed_ws[0][0].dtype != dt:
                layer_ws = self._refresh_packed_ws(dt)
            else:
                layer_ws = self._packed_ws
        else:
            layer_ws = None

        L = len(self.layers)
        mid_idx = max(0, L // 2 - 1)
        h_mid = None
        normed_blocks = []
        block_residual = x

        for i, blk in enumerate(self.layers):
            if layer_ws is not None:
                w_qkv, wo, w_gu, w_down = layer_ws[i]
            else:
                w_qkv = torch.cat([blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight], dim=0).to(dt)
                wo = blk.o_proj.weight.to(dt)
                w_gu = torch.cat([blk.gate_proj.weight, blk.up_proj.weight], dim=0).to(dt)
                w_down = blk.down_proj.weight.to(dt)
            ve_t = ve_Lookup[blk.ve_table_idx] if blk.has_ve else None
            block_residual, normed_br = blk(
                block_residual,
                normed_blocks,
                ve_t,
                cos,
                sin,
                same1,
                same2,
                same3,
                cu_seqlens,
                max_seqlen,
                w_qkv,
                wo,
                w_gu,
                w_down,
                dt,
                pre_fn,
                mlp_fn,
            )
            if normed_br is not None:
                normed_blocks.append(normed_br)
            if return_mid and i == mid_idx:
                h_mid = block_residual

        if self.use_attn_res and self.final_input_query is not None:
            h_pre = AR.block_attn_res(normed_blocks, block_residual, self.final_input_query, self.eps)
            h_final = rms_norm_f32(h_pre, self.norm, self.eps).to(dt)
        else:
            h_final = rms_norm(block_residual, self.norm, self.eps)

        if return_mid:
            return h_final, (h_mid if h_mid is not None else h_final)
        return h_final


MHGAU = Qwen3VESmearAttnRes


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """`ids [B, T]` -> `(cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])`."""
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

    def __init__(self, model: Qwen3VESmearAttnRes, tok, device, context: int):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        r_dim = int(model.c.get("rope_dim", model.c["head_dim"]))
        self._rope = rope_tables(self.context, r_dim, model.c["rope_theta"], device)
        self._use_softcap = bool(model.c.get("logit_softcap", False))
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
        cu, max_len, pos_ids, doc_keep = doc_boundaries_and_pos(ids, eos_id=self.eos_id)
        cos = self._rope[0].index_select(0, pos_ids)
        sin = self._rope[1].index_select(0, pos_ids)
        ids_flat = ids.reshape(-1)
        h = self.model.hidden(ids_flat, cos, sin, doc_keep, cu, max(1, max_len))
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
            if self._use_softcap:
                out[i:j] = apply_logit_softcap(out[i:j])
        return out.view(B, T, -1)


def load(out_dir, device):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = Qwen3VESmearAttnRes(cfg["model"]).to(device)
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
