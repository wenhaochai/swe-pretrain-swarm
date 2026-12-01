"""CopyFormer: 32K-Native Copy-Augmented Modern Transformer for nanotb speedrun.

Architecture:
  - Standard SwiGLU Transformer backbone (d=1024, L=16, H=16, KV=8 GQA, hd=64, I=2816; ~205M trunk / ~291M total)
  - Hybrid 32K-native sliding-window + global attention: (1024, 2048, 4096, -1) x 4 via FA3 varlen
  - Partial RoPE (32 dims) + NoPE (32 dims) with per-head QK-Norm
  - Explicit Ordered 4-Gram Lexical Induction Anchor + Causal 1-Lag Semantic Key-Shift in NoPE dims
    (zero-cost 1-layer exact n-gram & semantic induction heads respecting document boundaries)
  - Shared Value Embeddings (VE) injected into V via per-layer token gates
  - Qwen3-Next G1 Gated Attention Output: O = W_o(sigmoid(W_g h) * AV)
  - U-Net Encoder-Decoder Skip Connections (L//2) + x0 Residual Mixing + Hybrid Pre/Post RMSNorm
  - Lossless IsoHomoCopyTikTok V=32,768 tokenizer with exact O(N) token_offsets, M.context=32768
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

BOS_ID_DEFAULT, EOS_ID_DEFAULT = 32757, 32758

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    hidden=1024,
    layers=16,
    heads=16,
    kv_heads=8,
    head_dim=64,
    rope_dim=32,
    inter=2816,
    atom_dim=8,
    ve_gate_dim=32,
    unet_skips=True,
    window_schedule=(1024, 2048, 4096, -1),
    rope_theta=1000000.0,
    eps=1e-5,
    seq_len=32768,
)

_FA3_MOD = None
_FA3_HAS_WINDOW = None


def _get_fa3():
    global _FA3_MOD, _FA3_HAS_WINDOW
    if _FA3_MOD is None:
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from kernels import get_kernel
            mod = get_kernel("kernels-community/flash-attn3", version=1)
            sig = inspect.signature(mod.flash_attn_varlen_func)
            _FA3_HAS_WINDOW = "window_size" in sig.parameters
            _FA3_MOD = mod
        except Exception:
            _FA3_MOD = False
            _FA3_HAS_WINDOW = False
    return _FA3_MOD, _FA3_HAS_WINDOW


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
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        ranks_b64 = [[base64.b64encode(b).decode("ascii"), int(i)] for b, i in self.mergeable_ranks.items()]
        obj = {
            "type": "copy_tiktok_v1",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "mergeable_ranks": ranks_b64,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path: str) -> "CopyTikTok":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        ranks = {base64.b64decode(b64): int(i) for b64, i in obj["mergeable_ranks"]}
        return cls(
            pat_str=obj["pat_str"],
            mergeable_ranks=ranks,
            special_tokens=obj["special_tokens"],
            vocab_size=int(obj["vocab_size"]),
            bos_id=int(obj["bos_id"]),
            eos_id=int(obj["eos_id"]),
        )


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_noweight(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def rope_tables(T: int, rope_dim: int, theta: float, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()  # [T, rope_dim] fp32


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    # x: [N, H, hd], cos/sin: [N, rope_dim] fp32
    xr = x[..., :rope_dim].float()
    xn = x[..., rope_dim:]
    half = rope_dim // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    xr_out = (xr * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    return torch.cat([xr_out, xn], dim=-1)


def _sdpa_varlen_fallback(q, k, v, cu_seqlens, window: int):
    # q: [N, H, hd], k/v: [N, KV, hd]
    N, H, hd = q.shape
    KV = k.shape[1]
    out = torch.empty_like(q)
    rep = H // KV
    cu = cu_seqlens.tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        L = b - a
        if L <= 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0)  # [1, H, L, hd]
        ki = k[a:b].transpose(0, 1).unsqueeze(0)  # [1, KV, L, hd]
        vi = v[a:b].transpose(0, 1).unsqueeze(0)
        if rep > 1:
            ki = ki.repeat_interleave(rep, dim=1)
            vi = vi.repeat_interleave(rep, dim=1)
        if window > 0 and window < L:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < window)
            oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask)
        else:
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True)
        out[a:b] = oi[0].transpose(0, 1)
    return out


def varlen_attn(q, k, v, cu_seqlens, max_seqlen: int, window: int):
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        mod, has_win = _get_fa3()
        if mod:
            if window > 0 and has_win:
                o = mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(window - 1, 0),
                )
            else:
                o = mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
            return o[0] if isinstance(o, tuple) else o
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens, window)


def build_causal_atom_lags(atom: torch.Tensor, pos: torch.Tensor):
    """Build strictly document-bounded causal lags 0..4 of lexical atom [N, KV, ad].

    Returns:
      q_lags: [N, KV, 4 * ad] = [a_t, a_{t-1}, a_{t-2}, a_{t-3}]
      k_lags: [N, KV, 4 * ad] = [a_{t-1}, a_{t-2}, a_{t-3}, a_{t-4}]
      m1:     [N, 1, 1] float/bf16 mask (pos >= 1) for 1-lag semantic key shift
    """
    N = atom.shape[0]
    z = torch.zeros_like(atom[:1])
    # Shift right by 1, 2, 3, 4 and zero out whenever pos < lag
    m1 = (pos >= 1).to(atom.dtype)[:, None, None]
    m2 = (pos >= 2).to(atom.dtype)[:, None, None]
    m3 = (pos >= 3).to(atom.dtype)[:, None, None]
    m4 = (pos >= 4).to(atom.dtype)[:, None, None]

    a0 = atom
    a1 = torch.cat([z, atom[:-1]], dim=0) * m1 if N > 1 else torch.zeros_like(atom)
    a2 = torch.cat([z.expand(min(2, N), -1, -1), atom[:-2]], dim=0) * m2 if N > 2 else torch.zeros_like(atom)
    a3 = torch.cat([z.expand(min(3, N), -1, -1), atom[:-3]], dim=0) * m3 if N > 3 else torch.zeros_like(atom)
    a4 = torch.cat([z.expand(min(4, N), -1, -1), atom[:-4]], dim=0) * m4 if N > 4 else torch.zeros_like(atom)

    q_lags = torch.cat([a0, a1, a2, a3], dim=-1)  # [N, KV, 4*ad]
    k_lags = torch.cat([a1, a2, a3, a4], dim=-1)  # [N, KV, 4*ad]
    return q_lags, k_lags, m1


def _block_pre(
    x, x0, skip_x, x_lam, x0_lam, skip_w,
    ln_in, wq, wk, wv, wg, w_veg,
    qn, kn, q_atom_s, k_atom_s, k_shift_logit,
    ve_all, q_lags, k_lags, m1,
    cos, sin,
    H: int, KV: int, hd: int, rope_dim: int, eps: float, use_induction: bool,
):
    N = x.shape[0]
    x_mix = x_lam.to(x.dtype) * x + x0_lam.to(x.dtype) * x0
    if skip_x is not None:
        x_mix = x_mix + skip_w.to(x.dtype) * skip_x

    h = rms_norm(x_mix, ln_in, eps)
    q = F.linear(h, wq).view(N, H, hd)
    k = F.linear(h, wk).view(N, KV, hd)
    v = F.linear(h, wv).view(N, KV, hd)
    g = torch.sigmoid(F.linear(h, wg))  # [N, H*hd]

    # Per-layer token-gated Value Embedding residual
    vg = torch.sigmoid(F.linear(h[:, :w_veg.shape[1]], w_veg.to(h.dtype))).unsqueeze(-1)  # [N, KV, 1]
    v = v + (2.0 * vg) * ve_all

    # Per-head QK-Norm
    q = rms_norm(q, qn, eps)
    k = rms_norm(k, kn, eps)

    # Partial RoPE on [:rope_dim], keep [rope_dim:] as NoPE
    q = apply_partial_rope(q, cos, sin, rope_dim)
    k = apply_partial_rope(k, cos, sin, rope_dim)

    if use_induction:
        # 1-lag semantic key shift on NoPE dims of K (respecting doc boundaries via m1)
        kn_part = k[..., rope_dim:]
        s = torch.sigmoid(k_shift_logit).to(k.dtype)[None, :, None]  # [1, KV, 1]
        if N > 1:
            kn_prev = torch.cat([torch.zeros_like(kn_part[:1]), kn_part[:-1]], dim=0) * m1
        else:
            kn_prev = torch.zeros_like(kn_part)
        kn_shifted = (1.0 - s) * kn_part + s * kn_prev

        # Ordered 4-gram lexical induction anchor into NoPE dims
        # q_lags: [N, KV, 32] -> broadcast to [N, H, 32] (GQA rep = H // KV)
        rep = H // KV
        ad = (hd - rope_dim) // 4
        # Scale per lag slot [H, 4] -> [1, H, 32], [KV, 4] -> [1, KV, 32]
        qs = q_atom_s.to(q.dtype).repeat_interleave(ad, dim=-1).unsqueeze(0)
        ks = k_atom_s.to(k.dtype).repeat_interleave(ad, dim=-1).unsqueeze(0)
        q_lags_h = q_lags.repeat_interleave(rep, dim=1) if rep > 1 else q_lags

        q_nope = q[..., rope_dim:] + qs * q_lags_h
        k_nope = kn_shifted + ks * k_lags

        q = torch.cat([q[..., :rope_dim], q_nope], dim=-1)
        k = torch.cat([k[..., :rope_dim], k_nope], dim=-1)

    return x_mix, q, k, v, g


def _block_post(x, o, g, wo, ln_pa, ln_pm_in, w_gate, w_up, w_down, ln_pm, eps: float):
    N = x.shape[0]
    a = F.linear(o.reshape(N, -1) * g, wo)
    x = x + rms_norm(a, ln_pa, eps)
    h2 = rms_norm(x, ln_pm_in, eps)
    m = F.linear(F.silu(F.linear(h2, w_gate)) * F.linear(h2, w_up), w_down)
    return x + rms_norm(m, ln_pm, eps)


_PRE_FN = _block_pre
_POST_FN = _block_post


def compile_blocks(**kw):
    global _PRE_FN, _POST_FN
    _PRE_FN = torch.compile(_block_pre, **kw)
    _POST_FN = torch.compile(_block_post, **kw)


class CopyFormerBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        self.layer_idx = layer_idx
        self.H, self.KV, self.hd = H, KV, hd
        self.rope_dim = c["rope_dim"]
        self.eps = c["eps"]
        win_sched = c["window_schedule"]
        self.window = int(win_sched[layer_idx % len(win_sched)])
        self.use_induction = layer_idx >= 1
        self.has_skip = bool(c.get("unet_skips", True)) and (layer_idx >= c["layers"] // 2)

        # 2D projections (all shapes aligned for 0-padding ZeRO-1 NorMuonH)
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.g_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        # Norms (1D)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

        # Lightweight scalars / gates (Adam)
        self.ve_gate = nn.Linear(c.get("ve_gate_dim", 32), KV, bias=False)
        self.x_lam = nn.Parameter(torch.tensor(1.0))
        self.x0_lam = nn.Parameter(torch.tensor(0.05))
        self.skip_w = nn.Parameter(torch.tensor(0.05))
        self.q_atom_s = nn.Parameter(torch.full((H, 4), 0.55))
        self.k_atom_s = nn.Parameter(torch.full((KV, 4), 0.55))
        self.k_shift_logit = nn.Parameter(torch.full((KV,), -1.4))  # sigmoid(-1.4) ~= 0.20

    def forward(self, x, x0, skip_x, ve_all, q_lags, k_lags, m1, cos, sin, cu_seqlens, max_seqlen):
        x_mix, q, k, v, g = _PRE_FN(
            x, x0, skip_x if self.has_skip else None,
            self.x_lam, self.x0_lam, self.skip_w,
            self.input_layernorm,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.g_proj.weight,
            self.ve_gate.weight,
            self.q_norm, self.k_norm, self.q_atom_s, self.k_atom_s, self.k_shift_logit,
            ve_all, q_lags, k_lags, m1,
            cos, sin,
            self.H, self.KV, self.hd, self.rope_dim, self.eps, self.use_induction,
        )
        o = varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        return _POST_FN(
            x_mix, o, g,
            self.o_proj.weight, self.post_attn_layernorm, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, self.post_mlp_layernorm,
            self.eps,
        )


class CopyFormer(nn.Module):
    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(c)
        V, D = self.c["vocab"], self.c["hidden"]
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        ad = self.c.get("atom_dim", 8)
        assert (hd - self.c["rope_dim"]) == 4 * ad, "NoPE dim must equal 4 * atom_dim"

        self.embed = nn.Embedding(V, D)
        self.ve = nn.Embedding(V, KV * hd)
        self.atom_emb = nn.Embedding(V, KV * ad)
        self.layers = nn.ModuleList([CopyFormerBlock(self.c, i) for i in range(self.c["layers"])])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape, std=1.0):
            t = torch.empty(shape, device=self.embed.weight.device, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, std, -3.0 * std, 3.0 * std, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / math.sqrt(D) * 0.5)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        # Shared Value Embedding & Lexical Atom Embedding
        self.ve.weight.copy_(tn(self.ve.weight.shape) / math.sqrt(self.c["head_dim"]) * 0.25)
        atom_w = tn((self.c["vocab"], self.c["kv_heads"], self.c.get("atom_dim", 8)))
        atom_w = atom_w / atom_w.square().mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
        self.atom_emb.weight.copy_(atom_w.reshape(self.c["vocab"], -1))

        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.g_proj, blk.o_proj,
                        blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            # Zero-init ve_gate so VE starts gentle (sigmoid(0) = 0.5 -> scaled by 0.25 init)
            blk.ve_gate.weight.zero_()
            # Slight residual down-scale on output projections for deep stability
            blk.o_proj.weight.mul_(0.7)
            blk.down_proj.weight.mul_(0.7)
            for p in (blk.input_layernorm, blk.post_attn_layernorm,
                      blk.post_attention_layernorm, blk.post_mlp_layernorm,
                      blk.q_norm, blk.k_norm):
                p.fill_(1.0)
            blk.x_lam.fill_(1.0)
            blk.x0_lam.fill_(0.05)
            blk.skip_w.fill_(0.05)
            blk.q_atom_s.fill_(0.55)
            blk.k_atom_s.fill_(0.55)
            blk.k_shift_logit.fill_(-1.4)
        self.norm.fill_(1.0)

    def hidden(self, ids, pos, cos, sin, cu_seqlens, max_seqlen):
        """ids [N], pos [N] (per-document positions), cos/sin [N, rope_dim] -> [N, D] act_dtype."""
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        KV, hd = self.c["kv_heads"], self.c["head_dim"]
        ad = self.c.get("atom_dim", 8)

        x = self.embed(ids).to(act_dt)
        x0 = x
        ve_all = self.ve(ids).to(act_dt).view(-1, KV, hd)
        atom_raw = self.atom_emb(ids).to(act_dt).view(-1, KV, ad)
        atom = rms_norm_noweight(atom_raw, self.c["eps"])
        q_lags, k_lags, m1 = build_causal_atom_lags(atom, pos)

        n_enc = len(self.layers) // 2
        enc_skips = []
        for i, blk in enumerate(self.layers):
            skip_x = enc_skips[len(self.layers) - 1 - i] if (blk.has_skip and i >= n_enc) else None
            x = blk(x, x0, skip_x, ve_all, q_lags, k_lags, m1, cos, sin, cu_seqlens, max_seqlen)
            if i < n_enc:
                enc_skips.append(x)
        return rms_norm(x, self.norm, self.c["eps"])


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int):
    """ids_2d [B, T] -> (cu_seqlens int32, max_seqlen int, pos int64 [B*T])."""
    B, T = ids_2d.shape
    device = ids_2d.device
    starts = torch.zeros(B, T, dtype=torch.bool, device=device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == eos_id
    flat_starts = starts.flatten()
    start_pos = torch.nonzero(flat_starts, as_tuple=False).flatten().to(torch.int32)
    cu = torch.cat([start_pos, torch.tensor([B * T], dtype=torch.int32, device=device)])
    lens = cu[1:] - cu[:-1]
    max_len = int(lens.max().item()) if lens.numel() > 0 else T

    # Per-document positions [0..L_d-1] for each segment
    seg_id = torch.cumsum(flat_starts.to(torch.int64), dim=0) - 1
    seg_starts = start_pos.to(torch.int64)[seg_id]
    pos = torch.arange(B * T, device=device, dtype=torch.int64) - seg_starts
    return cu, max_len, pos


class _M:
    """Spec 8.2 model interface."""

    def __init__(self, model: CopyFormer, tok: CopyTikTok, device: torch.device, context: int):
        self.model = model
        self.tok = tok
        self.device = device
        self.bos_id = None  # Windows start anywhere in a session without prepended BOS
        self.context = int(context)
        self.eos_id = int(model.c["eos_id"])
        self._rope = rope_tables(self.context, model.c["rope_dim"], model.c["rope_theta"], device)

    def tokenize(self, text: str):
        return self.tok.encode(text)

    def detokenize(self, ids):
        return self.tok.decode(ids)

    def token_offsets(self, text: str):
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context, f"T={T} > context={self.context}"
        cu, mx, pos = doc_boundaries_and_pos(ids, self.eos_id)
        cos = self._rope[0].index_select(0, pos)
        sin = self._rope[1].index_select(0, pos)
        h = self.model.hidden(ids.flatten(), pos, cos, sin, cu, mx)
        W = self.model.lm_head.weight.to(h.dtype)
        V = W.shape[0]
        out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = F.linear(h[i:i + 4096], W).float()
        return out.view(B, T, V)


def load(out_dir: str, device) -> _M:
    device = torch.device(device)
    cfg = json.load(open(os.path.join(out_dir, "config.json"), encoding="utf-8"))
    model = CopyFormer(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    if device.type == "cuda":
        # Cast trunk weights to bf16 for fast scoring
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                p.data = p.data.to(torch.bfloat16)
    model.eval()
    tok = CopyTikTok.load(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, device, int(cfg["model"]["seq_len"]))
