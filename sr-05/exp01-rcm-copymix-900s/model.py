"""Recurrent U-Net Copy-SwiGLU Hybrid (`RCMHybrid`) + 6-Slot Canonical Transducer PPM*/Corpus-NGram Mixture
+ Fast Top-Decoder Nonlinear Causal Dynamic Evaluation (`Spec §6` interface).

Architecture (`sr-05/exp01`):
  - Tokenizer: `CopyTikTok` (`V = 32,768`) with 4-way isomorphic newline/gutter & separate indentation regex (`PAT_TRUE_ISO`).
  - Layer-0 Causal Copy Injection: embeds top-2 canonicalized in-window PPM*/skip candidates + 16 match/cursor/corpus features.
  - 3-Stage Recurrent U-Net SwiGLU + GQA-FA3 Trunk (`D = 1024`, `H = 16`, `KV = 8`, `hd = 64`, `inter = 2816`):
      * `enc_layers = 4` (`windows = [1024, 2048, 4096, -1]`), producing 4 U-Net skip connections.
      * `core_layers = 6` (`windows = [2048, 4096, -1, 2048, 4096, -1]`), supporting smooth `late-transition`
        1x -> 2x depth recurrence (`12 -> 18` effective layers via `rec_alpha in [0, 1]`).
      * `dec_layers = 2` (`windows = [4096, -1]`), receiving U-Net skips; `dec[1]`'s SwiGLU MLP + `CopyMixHead` + `lm_head`
        form the token-wise top plastic decoder for ultra-fast, zero-KV-staleness causal test-time adaptation.
  - Inside each block: GQA FlashAttention-3 varlen, half-RoPE (`32`) + document-safe 1-hop NoPE key-shift (`32`),
    gated `x0` value embeddings, Exclusive Self-Attention (`XSA`), per-head sigmoid output gate, and SwiGLU MLP.
  - Output `CopyMixHead`: mixes `P_neural` (with pre-softmax candidate logit boosts) and 6 distinct copy/corpus-ngram
    candidates in exact normalized log-probability space (`sum_v P_total(v) == 1.0`).
"""

import base64
import inspect
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from copy_engine import CausalCopyEngine, build_empty_corpus_table

BOS_ID, EOS_ID = 128000, 128001

# 4-way isomorphic newline/gutter + decoupled indentation regex:
# Raw `\n`, `cat -n` `\n   42\t`, single-escaped `\\n`, and double-escaped `\\\\n` each emit 1 newline token
# followed by an identical separate indentation token ` +` / `\t+`.
PAT_TRUE_ISO = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|\t+| +|\s+'
)

SPECIAL_TOKENS_LIST = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

CONFIG = dict(
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    eot_id=32760,
    hidden=1024,
    inter=2816,
    heads=16,
    kv_heads=8,
    head_dim=64,
    rope_dim=32,
    enc_layers=4,
    core_layers=6,
    dec_layers=2,
    enc_windows=(1024, 2048, 4096, -1),
    core_windows=(2048, 4096, -1, 2048, 4096, -1),
    dec_windows=(4096, -1),
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
    rec_alpha_eval=1.0,
)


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
            name="rcm_copy_tiktok",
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


# =============================================================================
# FlashAttention-3 Varlen + Fallbacks
# =============================================================================

_FA3_CAPS = {}


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.contiguous()


def get_fa3_caps(H: int, KV: int, hd: int):
    if not torch.cuda.is_available():
        return None, False, False
    key = (torch.cuda.current_device(), int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        if "HF_HOME" not in os.environ:
            for cand in (
                "<root>/cache/huggingface",
                "/root/.cache/huggingface",
                "/tmp/huggingface",
            ):
                if os.path.isdir(cand):
                    os.environ["HF_HOME"] = cand
                    break
        from kernels import get_kernel
        mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win = "window_size" in sig.parameters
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
            if glob_ok and has_win:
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


def varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True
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


# =============================================================================
# Norms, RoPE, and Compiled Block Subgraphs
# =============================================================================

def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope_part(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)


def _block_pre_eager(
    x: torch.Tensor,
    x0: torch.Tensor,
    ln_in: torch.Tensor,
    w_qkv: torch.Tensor,
    w_ve: torch.Tensor,
    w_ve_gate: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    r_dim: int,
    use_key_shift: bool,
    eps: float,
):
    N = x.shape[0]
    h = rms_norm(x, ln_in, eps).to(torch.bfloat16)
    qkv = F.linear(h, w_qkv.to(torch.bfloat16))
    q_dim = H * hd
    kv_dim = KV * hd
    q = qkv[:, :q_dim].view(N, H, hd)
    k = qkv[:, q_dim:q_dim + kv_dim].view(N, KV, hd)
    v = qkv[:, q_dim + kv_dim:].view(N, KV, hd)

    ve = F.linear(x0, w_ve.to(torch.bfloat16)).view(N, KV, hd)
    vg = 2.0 * torch.sigmoid(F.linear(h[:, :32], w_ve_gate.to(torch.bfloat16)).float()).to(torch.bfloat16)
    v = v + vg.unsqueeze(-1) * ve

    q = rms_norm(q, q_norm, eps)
    k = rms_norm(k, k_norm, eps)

    q_r = apply_rope_part(q[..., :r_dim], cos, sin)
    k_r = apply_rope_part(k[..., :r_dim], cos, sin)
    k_n = k[..., r_dim:]
    if use_key_shift and N > 1:
        k_n_prev = torch.roll(k_n, shifts=1, dims=0)
        k_n = torch.where(doc_keep[:, None, None], k_n_prev, k_n)

    q_out = torch.cat([q_r, q[..., r_dim:]], dim=-1)
    k_out = torch.cat([k_r, k_n], dim=-1)
    return q_out, k_out, v


def _block_attn_proj_eager(
    x: torch.Tensor,
    attn_o: torch.Tensor,
    v: torch.Tensor,
    w_o: torch.Tensor,
    w_attn_gate: torch.Tensor,
    xsa_alpha: torch.Tensor,
    ln_post_attn: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    eps: float,
):
    N = x.shape[0]
    v_rep = v.repeat_interleave(H // KV, dim=1) if H != KV else v
    vf = v_rep.float()
    v_hat = (vf * torch.rsqrt(vf.square().sum(dim=-1, keepdim=True).clamp_min(1e-8))).to(attn_o.dtype)
    alpha = torch.tanh(xsa_alpha.float()).to(attn_o.dtype).view(1, H, 1)
    coeff = (attn_o * v_hat).sum(dim=-1, keepdim=True) * alpha
    y = attn_o - coeff * v_hat

    ag = 2.0 * torch.sigmoid(F.linear(x[:, :32].to(torch.bfloat16), w_attn_gate.to(torch.bfloat16)).float()).to(attn_o.dtype)
    y = (y * ag.unsqueeze(-1)).reshape(N, H * hd)
    a = F.linear(y, w_o.to(torch.bfloat16))
    return x + rms_norm(a, ln_post_attn, eps)


def _block_mlp_eager(
    x: torch.Tensor,
    ln_pre_mlp: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    ln_post_mlp: torch.Tensor,
    eps: float,
):
    hm = rms_norm(x, ln_pre_mlp, eps).to(torch.bfloat16)
    gu = F.linear(hm, w_gate_up.to(torch.bfloat16))
    g, u = gu.chunk(2, dim=-1)
    m = F.linear(F.silu(g) * u, w_down.to(torch.bfloat16))
    return x + rms_norm(m, ln_post_mlp, eps)


_PRE_FN = _block_pre_eager
_ATTN_PROJ_FN = _block_attn_proj_eager
_MLP_FN = _block_mlp_eager


def compile_blocks(**kw):
    global _PRE_FN, _ATTN_PROJ_FN, _MLP_FN
    _PRE_FN = torch.compile(_block_pre_eager, **kw)
    _ATTN_PROJ_FN = torch.compile(_block_attn_proj_eager, **kw)
    _MLP_FN = torch.compile(_block_mlp_eager, **kw)


class CopySwiGLUBlock(nn.Module):
    def __init__(self, c: dict, window: int):
        super().__init__()
        D = int(c["hidden"])
        I = int(c["inter"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        r_dim = int(c["rope_dim"])
        self.H, self.KV, self.hd, self.r_dim = H, KV, hd, r_dim
        self.window = int(window)
        self.use_key_shift = (self.window < 0) or (self.window >= 2048)
        self.eps = float(c["eps"])

        self.qkv_proj = nn.Linear(D, (H + 2 * KV) * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.ve_proj = nn.Linear(D, KV * hd, bias=False)
        self.gate_up_proj = nn.Linear(D, 2 * I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        # Small gate matrices & 1D norms/alphas (handled by AdamW group)
        self.ve_gate = nn.Linear(32, KV, bias=False)
        self.attn_gate = nn.Linear(32, H, bias=False)
        self.xsa_alpha = nn.Parameter(torch.zeros(H))

        self.input_ln = nn.Parameter(torch.ones(D))
        self.post_attn_ln = nn.Parameter(torch.ones(D))
        self.pre_mlp_ln = nn.Parameter(torch.ones(D))
        self.post_mlp_ln = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

    def forward_attn_only(self, x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen):
        q, k, v = _PRE_FN(
            x, x0, self.input_ln, self.qkv_proj.weight, self.ve_proj.weight, self.ve_gate.weight,
            self.q_norm, self.k_norm, cos, sin, doc_keep,
            self.H, self.KV, self.hd, self.r_dim, self.use_key_shift, self.eps,
        )
        o = varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        return _ATTN_PROJ_FN(
            x, o, v, self.o_proj.weight, self.attn_gate.weight, self.xsa_alpha,
            self.post_attn_ln, self.H, self.KV, self.hd, self.eps,
        )

    def forward_mlp_only(self, x):
        return _MLP_FN(
            x, self.pre_mlp_ln, self.gate_up_proj.weight, self.down_proj.weight,
            self.post_mlp_ln, self.eps,
        )

    def forward(self, x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen):
        x = self.forward_attn_only(x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)
        return self.forward_mlp_only(x)


class CopyMixHead(nn.Module):
    """Differentiable 6-slot Pointer-PPM + Corpus-NGram + Neural Mixture Gate."""

    def __init__(self, hidden: int, feat_dim: int = 16, mid_dim: int = 192):
        super().__init__()
        self.fc1 = nn.Linear(hidden + feat_dim, mid_dim, bias=True)
        self.fc2 = nn.Linear(mid_dim, 13, bias=True)

    def reset_parameters(self, gen):
        nn.init.trunc_normal_(self.fc1.weight, 0.0, 0.02, -0.06, 0.06, generator=gen)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        # Initial mixture logits: ~75% neural + ~25% distributed across valid copy/corpus candidates
        with torch.no_grad():
            self.fc2.bias.copy_(torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,   # 6 pre-softmax logit boosts
                 1.6, -0.3, -1.3, -1.8, -2.2, -1.8, -2.3],  # neural + 4 window + 2 corpus
                dtype=self.fc2.bias.dtype, device=self.fc2.bias.device,
            ))

    def forward(self, h: torch.Tensor, copy_feats: torch.Tensor, cand_valid: torch.Tensor):
        inp = torch.cat([h.float(), copy_feats.float()], dim=-1)
        raw = self.fc2(F.silu(self.fc1(inp.to(self.fc1.weight.dtype)))).float()
        logit_boost = 8.0 * torch.tanh(raw[:, :6] * 0.125) * cand_valid

        cf = copy_feats.float()
        prior_win = 0.55 * torch.log(cf[:, 2:6].clamp_min(1e-4)) + 0.45 * cf[:, 0:1]
        prior_corp = 0.45 * torch.log(cf[:, 10:12].clamp_min(1e-4)) + 0.20 * cf[:, 12:13]

        neg_inf = -1.0e9
        mix_scores = torch.empty((h.shape[0], 7), dtype=torch.float32, device=h.device)
        mix_scores[:, 0] = raw[:, 6]
        mix_scores[:, 1:5] = raw[:, 7:11] + prior_win + torch.where(cand_valid[:, 0:4] > 0.5, 0.0, neg_inf)
        mix_scores[:, 5:7] = raw[:, 11:13] + prior_corp + torch.where(cand_valid[:, 4:6] > 0.5, 0.0, neg_inf)
        log_mix = F.log_softmax(mix_scores, dim=-1)
        return logit_boost, log_mix


class RCMHybrid(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(c)
        D = int(c["hidden"])
        V = int(c["vocab"])

        self.embed = nn.Embedding(V, D)
        self.copy_in_proj = nn.Linear(2 * D, D, bias=False)
        self.copy_feat_fc1 = nn.Linear(16, 128, bias=True)
        self.copy_feat_fc2 = nn.Linear(128, D, bias=False)
        self.copy_in_ln = nn.Parameter(torch.ones(D))
        self.copy_in_scale = nn.Parameter(torch.tensor(0.15))

        enc_w = list(c["enc_windows"])
        core_w = list(c["core_windows"])
        dec_w = list(c["dec_windows"])
        assert len(enc_w) == int(c["enc_layers"])
        assert len(core_w) == int(c["core_layers"])
        assert len(dec_w) == int(c["dec_layers"])

        self.enc = nn.ModuleList([CopySwiGLUBlock(c, w) for w in enc_w])
        self.core = nn.ModuleList([CopySwiGLUBlock(c, w) for w in core_w])
        self.dec = nn.ModuleList([CopySwiGLUBlock(c, w) for w in dec_w])

        self.rec_ln = nn.Parameter(torch.ones(D))
        self.rec_gate = nn.Parameter(torch.tensor(0.25))
        self.skip_weights = nn.Parameter(torch.full((4,), 0.25))

        self.final_norm = nn.Parameter(torch.ones(D))
        self.copy_head = CopyMixHead(D, feat_dim=16, mid_dim=192)
        self.lm_head = nn.Linear(D, V, bias=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))

        def tn(shape, scale=1.0):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t * scale

        D = int(self.c["hidden"])
        z = tn(self.embed.weight.shape, 1.0)
        self.embed.weight.copy_((z / math.sqrt(D)).to(self.embed.weight.dtype))
        self.lm_head.weight.copy_((z / math.sqrt(D)).to(self.lm_head.weight.dtype))

        self.copy_in_proj.weight.copy_(tn(self.copy_in_proj.weight.shape, 1.0 / math.sqrt(2 * D)))
        self.copy_feat_fc1.weight.copy_(tn(self.copy_feat_fc1.weight.shape, 1.0 / 4.0))
        self.copy_feat_fc1.bias.zero_()
        self.copy_feat_fc2.weight.zero_()

        all_blocks = list(self.enc) + list(self.core) + list(self.dec)
        n_tot = len(all_blocks)
        res_scale = 1.0 / math.sqrt(2.0 * n_tot)
        for blk in all_blocks:
            blk.qkv_proj.weight.copy_(tn(blk.qkv_proj.weight.shape, 1.0 / math.sqrt(D)))
            blk.ve_proj.weight.copy_(tn(blk.ve_proj.weight.shape, 1.0 / math.sqrt(D)))
            blk.gate_up_proj.weight.copy_(tn(blk.gate_up_proj.weight.shape, 1.0 / math.sqrt(D)))
            blk.o_proj.weight.copy_(tn(blk.o_proj.weight.shape, res_scale / math.sqrt(blk.o_proj.weight.shape[1])))
            blk.down_proj.weight.copy_(tn(blk.down_proj.weight.shape, res_scale / math.sqrt(blk.down_proj.weight.shape[1])))
            blk.ve_gate.weight.zero_()
            blk.attn_gate.weight.zero_()
            blk.xsa_alpha.zero_()
            blk.input_ln.fill_(1.0)
            blk.post_attn_ln.fill_(1.0)
            blk.pre_mlp_ln.fill_(1.0)
            blk.post_mlp_ln.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)

        self.copy_in_ln.fill_(1.0)
        self.copy_in_scale.fill_(0.15)
        self.rec_ln.fill_(1.0)
        self.rec_gate.fill_(0.25)
        self.skip_weights.fill_(0.25)
        self.final_norm.fill_(1.0)
        self.copy_head.reset_parameters(g)

    def forward_pre_top_mlp(
        self,
        ids_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_keep: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cand_ids: torch.Tensor,
        cand_valid: torch.Tensor,
        copy_feats: torch.Tensor,
        rec_alpha: float = 1.0,
    ):
        """Runs Layer-0 copy injection + 4L Encoder + (1x or 2x) 6L Core + Dec[0] + Dec[1]_Attn + U-Net skips.
        Returns `x_mid[N, D]` right before the token-wise `Dec[1]` SwiGLU MLP + `final_norm`."""
        eps = float(self.c["eps"])
        x0 = self.embed(ids_flat).to(torch.bfloat16)

        v0 = cand_valid[:, 0:1].to(torch.bfloat16)
        v1 = cand_valid[:, 1:2].to(torch.bfloat16)
        ec = torch.cat([
            self.embed(cand_ids[:, 0]).to(torch.bfloat16) * v0,
            self.embed(cand_ids[:, 1]).to(torch.bfloat16) * v1,
        ], dim=-1)
        c_inj = F.linear(ec, self.copy_in_proj.weight.to(torch.bfloat16))
        f_inj = F.linear(
            F.silu(F.linear(copy_feats.to(torch.bfloat16), self.copy_feat_fc1.weight.to(torch.bfloat16),
                            self.copy_feat_fc1.bias.to(torch.bfloat16))),
            self.copy_feat_fc2.weight.to(torch.bfloat16),
        )
        x = x0 + self.copy_in_scale.to(torch.bfloat16) * rms_norm(c_inj + f_inj, self.copy_in_ln, eps)

        skips = []
        for blk in self.enc:
            x = blk(x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)
            skips.append(x)

        h_enc = x
        h1 = h_enc
        for blk in self.core:
            h1 = blk(h1, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)

        if rec_alpha > 1e-5:
            h2_in = h_enc + self.rec_gate.to(torch.bfloat16) * rms_norm(h1, self.rec_ln, eps)
            h2 = h2_in
            for blk in self.core:
                h2 = blk(h2, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)
            if rec_alpha >= 0.9999:
                x = h2
            else:
                ra = float(rec_alpha)
                x = ((1.0 - ra) * h1.float() + ra * h2.float()).to(torch.bfloat16)
        else:
            x = h1

        sw = self.skip_weights.to(torch.bfloat16)
        # Decoder block 0 + encoder skips [3, 2]
        x = x + sw[0] * skips[3] + sw[1] * skips[2]
        x = self.dec[0](x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)

        # Decoder block 1 attention + encoder skips [1, 0]
        x = x + sw[2] * skips[1] + sw[3] * skips[0]
        x_mid = self.dec[1].forward_attn_only(x, x0, cos, sin, doc_keep, cu_seqlens, max_seqlen)
        return x_mid

    def finish_top_hidden(self, x_mid: torch.Tensor) -> torch.Tensor:
        x_top = self.dec[1].forward_mlp_only(x_mid)
        return rms_norm(x_top, self.final_norm, float(self.c["eps"]))

    def hidden(
        self,
        ids_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_keep: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cand_ids: torch.Tensor,
        cand_valid: torch.Tensor,
        copy_feats: torch.Tensor,
        rec_alpha: float = 1.0,
    ):
        x_mid = self.forward_pre_top_mlp(
            ids_flat, cos, sin, doc_keep, cu_seqlens, max_seqlen,
            cand_ids, cand_valid, copy_feats, rec_alpha=rec_alpha,
        )
        return self.finish_top_hidden(x_mid)


# =============================================================================
# Exact Normalized Log-Prob Mixture Evaluation & Training Chunked CE
# =============================================================================

def eval_copymix_logprobs_chunked(
    h: torch.Tensor,
    w_head: torch.Tensor,
    copy_head: CopyMixHead,
    cand_ids: torch.Tensor,
    cand_valid: torch.Tensor,
    copy_feats: torch.Tensor,
    chunk: int = 4096,
) -> torch.Tensor:
    """Computes exact normalized `log P_total(v | x_{<=t})` (`[N, V]` float32) in memory-safe chunks."""
    N = h.shape[0]
    V = w_head.shape[0]
    w_bf16 = w_head.to(torch.bfloat16)
    out = torch.empty((N, V), dtype=torch.float32, device=h.device)
    logit_boost, log_mix = copy_head(h, copy_feats, cand_valid)

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        z = (h[s:e].to(torch.bfloat16) @ w_bf16.t()).float()
        z.scatter_add_(1, cand_ids[s:e], logit_boost[s:e])
        lp = F.log_softmax(z, dim=-1) + log_mix[s:e, 0:1]
        cv_s = cand_valid[s:e]
        ci_s = cand_ids[s:e]
        lm_s = log_mix[s:e]
        for c_i in range(6):
            cid = ci_s[:, c_i:c_i + 1]
            cur_v = lp.gather(1, cid)
            add_v = torch.where(cv_s[:, c_i:c_i + 1] > 0.5, lm_s[:, 1 + c_i:2 + c_i], torch.full_like(cur_v, -1.0e9))
            lp.scatter_(1, cid, torch.logaddexp(cur_v, add_v))
        out[s:e] = lp
    return out


def copymix_weighted_ce_loss(
    h: torch.Tensor,
    w_head: torch.Tensor,
    copy_head: CopyMixHead,
    targets: torch.Tensor,
    weights: torch.Tensor,
    args_mask: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_valid: torch.Tensor,
    copy_feats: torch.Tensor,
    phi_conj: torch.Tensor | None = None,
    conj_weight: float = 0.03,
    chunk: int = 4096,
):
    """Exact log-space Pointer-PPM + Neural cross-entropy loss without materializing `[N, V]` at once."""
    N = h.shape[0]
    logit_boost, log_mix = copy_head(h, copy_feats, cand_valid)
    w_bf16 = w_head.to(torch.bfloat16)

    total_w_nll = torch.zeros((), dtype=torch.float32, device=h.device)
    args_nll_sum = torch.zeros((), dtype=torch.float32, device=h.device)

    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        tgt = targets[s:e]
        wt = weights[s:e]
        z = (h[s:e].to(torch.bfloat16) @ w_bf16.t()).float()
        z = z.scatter_add(1, cand_ids[s:e], logit_boost[s:e])
        log_p_neural = F.log_softmax(z, dim=-1)

        safe_tgt = tgt.clamp_min(0)
        lp_y = log_p_neural.gather(1, safe_tgt.unsqueeze(1)).squeeze(1) + log_mix[s:e, 0]

        hit_c = (cand_ids[s:e] == safe_tgt.unsqueeze(1)) & (cand_valid[s:e] > 0.5)
        hit_any = hit_c.any(dim=-1)
        log_p_copy = log_mix[s:e, 1:7].masked_fill(~hit_c, -1.0e9).logsumexp(dim=-1)
        nll = -torch.where(hit_any, torch.logaddexp(lp_y, log_p_copy), lp_y)

        if phi_conj is not None and conj_weight > 0.0:
            ct = phi_conj.index_select(0, safe_tgt)
            has_c = (ct >= 0) & (tgt >= 0)
            lp_conj = log_p_neural.gather(1, ct.clamp_min(0).unsqueeze(1)).squeeze(1)
            nll = nll + torch.where(has_c, -float(conj_weight) * lp_conj, torch.zeros_like(nll))

        valid_w = torch.where(tgt >= 0, wt, torch.zeros_like(wt))
        total_w_nll = total_w_nll + (nll * valid_w).sum()

        with torch.no_grad():
            am = args_mask[s:e] & (tgt >= 0)
            args_nll_sum = args_nll_sum + torch.where(am, nll.detach(), torch.zeros_like(nll)).sum()

    denom = weights.clamp_min(0.0).sum().clamp_min(1.0)
    return total_w_nll / denom, args_nll_sum


# =============================================================================
# Causal Top-Decoder Nonlinear Dynamic Evaluation (`M.logits` TTA)
# =============================================================================

def _causal_top_decoder_dyn_eval_1d(
    x_mid_1d: torch.Tensor,       # [T, D] bfloat16 (strictly causal static backbone state)
    ids_1d: torch.Tensor,         # [T] int64
    cand_ids_1d: torch.Tensor,    # [T, 6] int64
    cand_val_1d: torch.Tensor,    # [T, 6] float32
    copy_feats_1d: torch.Tensor,  # [T, 16] bfloat16
    model: RCMHybrid,
    eos_id: int,
    dyn_cfg: dict,
) -> torch.Tensor:
    """Adapts a token-wise plastic copy of `(dec[1].down_proj, copy_head, low-rank/head delta)` in causal chunks `C`.

    Strict causality (`causal_max_diff == 0.0`):
      - Chunk `[s, e)` is scored under `no_grad` BEFORE taking any gradient step on `ids[s+1 : e]`.
      - Targets used to update plastic parameters after chunk `[s, e)` are `ids[s+1 : e]` (indices `<= e - 1`),
        so token `ids[p]` NEVER influences any weight used at positions `<= p`.
      - If `eos_id` occurs inside `[s, e)`, the sequence is split at `eos_id + 1` and plastic parameters reset
        to exact checkpoint values at every document boundary.
    """
    T, D = x_mid_1d.shape
    V = model.lm_head.weight.shape[0]
    dev = x_mid_1d.device
    eps = float(model.c["eps"])

    chunk_sz = max(64, int(dyn_cfg.get("chunk", 256)))
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.015))
    lr_gate = float(dyn_cfg.get("lr_gate", 0.020))
    lr_lora = float(dyn_cfg.get("lr_lora", 0.040))
    rank_lora = int(dyn_cfg.get("rank_lora", 64))

    dec1 = model.dec[1]
    w_gu_fixed = dec1.gate_up_proj.weight.detach().to(torch.bfloat16)
    ln_pre_fixed = dec1.pre_mlp_ln.detach()
    ln_post_fixed = dec1.post_mlp_ln.detach()
    fn_fixed = model.final_norm.detach()
    w_head_fixed = model.lm_head.weight.detach().to(torch.bfloat16)

    w_down_0 = dec1.down_proj.weight.detach().to(torch.bfloat16)
    fc1_w0 = model.copy_head.fc1.weight.detach().float()
    fc1_b0 = model.copy_head.fc1.bias.detach().float()
    fc2_w0 = model.copy_head.fc2.weight.detach().float()
    fc2_b0 = model.copy_head.fc2.bias.detach().float()

    # Deterministic orthogonal-like projection A_lora [D, R] from checkpoint final_norm/down_proj (zero state leak!)
    gen = torch.Generator(device=dev).manual_seed(20261130)
    lora_A = torch.randn((D, rank_lora), dtype=torch.float32, device=dev, generator=gen) / math.sqrt(D)

    def make_plastic():
        wd = nn.Parameter(w_down_0.clone())
        c_fc1_w = nn.Parameter(fc1_w0.clone())
        c_fc1_b = nn.Parameter(fc1_b0.clone())
        c_fc2_w = nn.Parameter(fc2_w0.clone())
        c_fc2_b = nn.Parameter(fc2_b0.clone())
        lora_B = nn.Parameter(torch.zeros((rank_lora, V), dtype=torch.float32, device=dev))
        return wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B

    def forward_plastic(xm, cf, cv, wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B):
        hm = rms_norm(xm, ln_pre_fixed, eps).to(torch.bfloat16)
        gu = F.linear(hm, w_gu_fixed)
        g, u = gu.chunk(2, dim=-1)
        m = F.linear(F.silu(g) * u, wd)
        h = rms_norm(xm + rms_norm(m, ln_post_fixed, eps), fn_fixed, eps)

        inp = torch.cat([h.float(), cf.float()], dim=-1)
        raw = F.linear(F.silu(F.linear(inp, c_fc1_w, c_fc1_b)), c_fc2_w, c_fc2_b)
        l_boost = 8.0 * torch.tanh(raw[:, :6] * 0.125) * cv

        cff = cf.float()
        p_win = 0.55 * torch.log(cff[:, 2:6].clamp_min(1e-4)) + 0.45 * cff[:, 0:1]
        p_corp = 0.45 * torch.log(cff[:, 10:12].clamp_min(1e-4)) + 0.20 * cff[:, 12:13]
        neg_inf = -1.0e9
        ms = torch.empty((h.shape[0], 7), dtype=torch.float32, device=dev)
        ms[:, 0] = raw[:, 6]
        ms[:, 1:5] = raw[:, 7:11] + p_win + torch.where(cv[:, 0:4] > 0.5, 0.0, neg_inf)
        ms[:, 5:7] = raw[:, 11:13] + p_corp + torch.where(cv[:, 4:6] > 0.5, 0.0, neg_inf)
        lmix = F.log_softmax(ms, dim=-1)

        z = (h.to(torch.bfloat16) @ w_head_fixed.t()).float() + (h.float() @ lora_A) @ lora_B
        return z, l_boost, lmix

    # Step in fixed-size causal chunks [s, e) so GEMM batch shapes depend only on T (never on future tokens).
    wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B = make_plastic()
    out = torch.empty((T, V), dtype=torch.float32, device=dev)

    for s in range(0, T, chunk_sz):
        e = min(T, s + chunk_sz)
        # 1. Causally score [s : e] BEFORE updating on [s : e]!
        with torch.no_grad():
            z_eval, lb_eval, lmix_eval = forward_plastic(
                x_mid_1d[s:e], copy_feats_1d[s:e], cand_val_1d[s:e],
                wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B,
            )
            z_eval.scatter_add_(1, cand_ids_1d[s:e], lb_eval)
            lp = F.log_softmax(z_eval, dim=-1) + lmix_eval[:, 0:1]
            cv_s = cand_val_1d[s:e]
            ci_s = cand_ids_1d[s:e]
            for c_i in range(6):
                cid = ci_s[:, c_i:c_i + 1]
                cur_v = lp.gather(1, cid)
                add_v = torch.where(
                    cv_s[:, c_i:c_i + 1] > 0.5,
                    lmix_eval[:, 1 + c_i:2 + c_i],
                    torch.full_like(cur_v, -1.0e9),
                )
                lp.scatter_(1, cid, torch.logaddexp(cur_v, add_v))
            out[s:e] = lp

        # 2. Adapt on [a_lo : e - 1] -> targets ids[a_lo + 1 : e] (strictly <= e - 1; resets if eos_id seen).
        if e < T and (e - s) >= 2:
            a_lo = s
            if eos_id >= 0:
                eos_in_chunk = (ids_1d[s:e - 1] == eos_id).nonzero(as_tuple=False)
                if eos_in_chunk.numel() > 0:
                    wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B = make_plastic()
                    a_lo = s + int(eos_in_chunk[-1].item()) + 1
            if (e - a_lo) >= 2:
                with torch.enable_grad():
                    z_tr, lb_tr, lmix_tr = forward_plastic(
                        x_mid_1d[a_lo:e - 1].detach(),
                        copy_feats_1d[a_lo:e - 1].detach(),
                        cand_val_1d[a_lo:e - 1].detach(),
                        wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B,
                    )
                    z_tr = z_tr.scatter_add(1, cand_ids_1d[a_lo:e - 1], lb_tr)
                    lp_n = F.log_softmax(z_tr, dim=-1)
                    tgt_c = ids_1d[a_lo + 1:e]
                    lp_y = lp_n.gather(1, tgt_c.unsqueeze(1)).squeeze(1) + lmix_tr[:, 0]
                    hit_c = (cand_ids_1d[a_lo:e - 1] == tgt_c.unsqueeze(1)) & (cand_val_1d[a_lo:e - 1] > 0.5)
                    hit_any = hit_c.any(dim=-1)
                    lp_copy = lmix_tr[:, 1:7].masked_fill(~hit_c, -1.0e9).logsumexp(dim=-1)
                    loss_c = -torch.where(hit_any, torch.logaddexp(lp_y, lp_copy), lp_y).mean()

                    grads = torch.autograd.grad(
                        loss_c, (wd, c_fc1_w, c_fc1_b, c_fc2_w, c_fc2_b, lora_B), allow_unused=True
                    )

                with torch.no_grad():
                    if grads[0] is not None and lr_mlp > 0.0:
                        g0 = grads[0].float()
                        gn0 = g0.norm().clamp_min(1e-6)
                        wd_new = wd.float() - (lr_mlp * math.sqrt(wd.numel()) * 0.02) * (g0 / gn0)
                        wd_new = 0.98 * wd_new + 0.02 * w_down_0.float()
                        wd.copy_(wd_new.to(wd.dtype))

                    if lr_gate > 0.0:
                        for p_g, p_0, gr in (
                            (c_fc1_w, fc1_w0, grads[1]),
                            (c_fc1_b, fc1_b0, grads[2]),
                            (c_fc2_w, fc2_w0, grads[3]),
                            (c_fc2_b, fc2_b0, grads[4]),
                        ):
                            if gr is not None:
                                gn = gr.norm().clamp_min(1e-6)
                                p_g.sub_(lr_gate * (gr / gn))
                                p_g.lerp_(p_0, 0.03)

                    if grads[5] is not None and lr_lora > 0.0:
                        gb = grads[5]
                        gnb = gb.norm().clamp_min(1e-6)
                        lora_B.mul_(0.97).sub_((lr_lora / gnb) * gb)

    return out


# =============================================================================
# Spec §6 Submission Wrapper (`load(out_dir, device) -> M`)
# =============================================================================

class _M:
    def __init__(
        self,
        model: RCMHybrid,
        tok: CopyTikTok,
        device: torch.device,
        context: int,
        corp_tbl: dict | None = None,
        dyn_cfg: dict | None = None,
    ):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = int(model.c.get("bos_id", tok.bos_id))
        self.eos_id = int(model.c.get("eos_id", tok.eos_id))
        self.context = int(context)
        self.rec_alpha = float(model.c.get("rec_alpha_eval", 1.0))
        self._rope = rope_tables(self.context, int(model.c["rope_dim"]), float(model.c["rope_theta"]), device)
        self.copy_engine = CausalCopyEngine(tok, int(model.c["vocab"]), device, corp_tbl=corp_tbl)
        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False}

    def tokenize(self, text: str):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)

    def token_offsets(self, text: str):
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(device=self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context

        cu, max_len, doc_pos, doc_keep, cand_ids, cand_val, copy_feats = self.copy_engine.compute(ids, self.eos_id)
        cos = self._rope[0].index_select(0, doc_pos)
        sin = self._rope[1].index_select(0, doc_pos)
        ids_flat = ids.reshape(-1)

        use_dyn = (
            bool(self.dyn_cfg.get("enabled", False))
            and T > int(self.dyn_cfg.get("chunk", 256))
        )
        if not use_dyn:
            h = self.model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max_len,
                cand_ids, cand_val, copy_feats, rec_alpha=self.rec_alpha,
            )
            lp = eval_copymix_logprobs_chunked(
                h, self.model.lm_head.weight, self.model.copy_head,
                cand_ids, cand_val, copy_feats, chunk=4096,
            )
            return lp.view(B, T, -1)

        x_mid = self.model.forward_pre_top_mlp(
            ids_flat, cos, sin, doc_keep, cu, max_len,
            cand_ids, cand_val, copy_feats, rec_alpha=self.rec_alpha,
        )
        D = x_mid.shape[-1]
        x_mid_bt = x_mid.view(B, T, D)
        cids_bt = cand_ids.view(B, T, 6)
        cval_bt = cand_val.view(B, T, 6)
        cfeat_bt = copy_feats.view(B, T, 16)

        outs = []
        for b in range(B):
            outs.append(_causal_top_decoder_dyn_eval_1d(
                x_mid_bt[b], ids[b], cids_bt[b], cval_bt[b], cfeat_bt[b],
                self.model, self.eos_id, self.dyn_cfg,
            ))
        return torch.stack(outs, dim=0)


def load(out_dir: str, device):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = cfg["model"]
    tok = CopyTikTok.load(os.path.join(out_dir, "custom_tok.json"))
    model = RCMHybrid(mcfg).to(device=dev, dtype=torch.bfloat16)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    corp_path = os.path.join(out_dir, "corpus_ngram.pt")
    if os.path.isfile(corp_path):
        corp_tbl = torch.load(corp_path, map_location="cpu", weights_only=True)
    else:
        corp_tbl = build_empty_corpus_table(1024)

    dyn_cfg = cfg.get("dyn_eval", {"enabled": False})
    return _M(model, tok, dev, int(mcfg["seq_len"]), corp_tbl=corp_tbl, dyn_cfg=dyn_cfg)
