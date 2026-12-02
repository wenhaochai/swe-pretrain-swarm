"""Qwen3 + K/V 4-tap Causal ShortConv + Untied Token Value Embeddings + Asymmetric Sigmoid Logit Softcap.

Group A (`sr-15/exp06-a15m-qwen3-kvconv-ve-softcap`, `#21c6ac0`): controlled pure-static trunk swap on
`nanotb/153` (`sr-30/exp01-abl-noptr-900s@e5315ca0`, `0.15297` in `857.5 s`) combining the four full-step
controlled 32K Dev AgenticBPB wins from `/opt/start/ASSIGNMENTS.md` & `/opt/start/digests/GROUP_A.md`:
  1. Qwen3 backbone (`/opt/start/arch/qwen3`: GQA + QK-RMSNorm + hybrid pre/post RMSNorm + SwiGLU + RoPE-500K)
     with 3:1 SWA-2048 : Full-32K Hopper SM90 FA3 (`M.gau_varlen_attn`, exact causal CPU fallback).
  2. `<eos>`-isolated 4-tap causal depthwise short conv on K and V (`(conv(x) + x) / sqrt(5)`, `-0.0100` Dev BPB
     controlled knockout, `-4.8 SE` at both equal steps and equal time), using strictly-causal `doc_keep` masks.
  3. Untied Token Value Embeddings (`num_ve_tables=5` shared across layers `1..L-1`, gated
     `2 * sigmoid(ve_gate(h[:, :32]))`, `0` extra matmul FLOPs, `-0.0080` Dev BPB controlled win, `-3.8 SE`).
  4. Asymmetric Sigmoid Logit Softcap (`23.0 * sigmoid((logits + 5.0) / 7.5)`, `0` extra params, `-0.0061` Dev BPB
     controlled win, `-2.9 SE`), fused directly into 396-CTA SM90 SMEM `FusedDenseBF16CE`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

import model as M


SOFTCAP_SCALE = 23.0
SOFTCAP_SHIFT = 5.0
SOFTCAP_TEMP = 7.5
SOFTCAP_INV_TEMP = 1.0 / 7.5
SOFTCAP_DERIV_SCALE = SOFTCAP_SCALE / SOFTCAP_TEMP


def apply_logit_softcap(logits: torch.Tensor) -> torch.Tensor:
    """Asymmetric sigmoid logit softcap: `23 * sigmoid((logits + 5) / 7.5)` in FP32."""
    return SOFTCAP_SCALE * torch.sigmoid((logits.float() + SOFTCAP_SHIFT) * SOFTCAP_INV_TEMP)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def doc_same_masks_from_keep(doc_keep: torch.Tensor):
    """Strictly-causal O(N) 3-lag same-document masks from `doc_keep` (`True` iff same doc as `t - 1`)."""
    n = doc_keep.shape[0]
    if n <= 1:
        z = doc_keep.new_zeros((0, 1), dtype=torch.float32)
        return z, z, z
    d1 = doc_keep[1:].bool()
    same1 = d1.float().unsqueeze(-1)
    if n <= 2:
        z = doc_keep.new_zeros((0, 1), dtype=torch.float32)
        return same1, z, z
    d2 = d1[:-1] & d1[1:]
    same2 = d2.float().unsqueeze(-1)
    if n <= 3:
        z = doc_keep.new_zeros((0, 1), dtype=torch.float32)
        return same1, same2, z
    d3 = d2[:-1] & d1[2:]
    same3 = d3.float().unsqueeze(-1)
    return same1, same2, same3


def doc_same_masks(n_tokens: int, cu_seqlens: torch.Tensor):
    """Fallback 3-lag same-document masks `(same1, same2, same3)` from `cu_seqlens` when `doc_keep` is omitted."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return same1, same2, same3


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, strictly isolated across `<eos>`."""
    xf = x.float()
    wf = w3.squeeze(1).float()  # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def _qwen3_pre(
    x, ln, wq, wk, wv, qn, kn, k_sc, v_sc,
    ve, ve_gw, ve_gb,
    cos, sin, same1, same2, same3,
    H: int, KV: int, hd: int, eps: float,
):
    N = x.shape[0]
    h = rms_norm(x, ln, eps).to(torch.bfloat16) if x.is_cuda else rms_norm(x, ln, eps)
    dt = h.dtype
    q = F.linear(h, wq.to(dt)).view(N, H, hd)
    k = F.linear(h, wk.to(dt))
    v = F.linear(h, wv.to(dt))
    if ve is not None:
        g = 2.0 * torch.sigmoid(F.linear(h[:, :32], ve_gw.to(dt), ve_gb.to(dt)))  # [N, KV]
        v = (v.view(N, KV, hd) + g.unsqueeze(-1) * ve.view(N, KV, hd)).view(N, KV * hd)
    if k_sc is not None:
        k = static_sconv(k, k_sc, same1, same2, same3)
    if v_sc is not None:
        v = static_sconv(v, v_sc, same1, same2, same3)
    k = k.view(N, KV, hd)
    v = v.view(N, KV, hd)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return q, k, v


def _qwen3_post(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float, drop_p: float, training: bool):
    N = x.shape[0]
    dt = x.dtype
    a = F.linear(o.reshape(N, -1), wo.to(dt))
    a = rms_norm(a, ln_pa, eps)
    if training and drop_p > 0.0:
        a = F.dropout(a, p=drop_p, training=True)
    x = x + a
    h = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))
    m = rms_norm(m, ln_pm, eps)
    if training and drop_p > 0.0:
        m = F.dropout(m, p=drop_p, training=True)
    return x + m


_QWEN3_PRE = _qwen3_pre
_QWEN3_POST = _qwen3_post


def compile_qwen3_blocks(**kw):
    global _QWEN3_PRE, _QWEN3_POST
    _QWEN3_PRE = torch.compile(_qwen3_pre, **kw)
    _QWEN3_POST = torch.compile(_qwen3_post, **kw)


def uncompile_qwen3_blocks():
    global _QWEN3_PRE, _QWEN3_POST
    _QWEN3_PRE = _qwen3_pre
    _QWEN3_POST = _qwen3_post


class Qwen3KVsconvBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        self.layer_idx = int(layer_idx)
        self.H, self.KV, self.hd, self.eps = H, KV, hd, float(c.get("eps", 1e-5))
        self.use_sconv = bool(c.get("use_sconv", True))
        self.ve_table_idx = int(c["ve_layer_map"][layer_idx]) if (layer_idx < len(c.get("ve_layer_map", []))) else -1
        swa_every = int(c.get("full_attn_every", 4))
        swa_win = int(c.get("swa_window", 2048))
        n_layers = int(c["layers"])
        # 3:1 SWA-2048 : Full-32K (layers 3, 7, 11, ... and always the final layer are full 32K global)
        is_full = (swa_win <= 0) or ((layer_idx + 1) % swa_every == 0) or (layer_idx == n_layers - 1)
        self.window = -1 if is_full else swa_win

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

        if self.use_sconv:
            # Shape [4, 1, KV*hd] -> ndim==3 -> routed to AdamW nodecay_params
            self.k_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
        else:
            self.k_sconv = None
            self.v_sconv = None

        if self.ve_table_idx >= 0:
            # Named `ve_gate` -> excluded from MuonH in optim_zero1.py so it lives cleanly in AdamW nodecay_params
            self.ve_gate = nn.Linear(32, KV, bias=True)
        else:
            self.ve_gate = None

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen: int, same1, same2, same3, ve, drop_p: float):
        ve_gw = self.ve_gate.weight if (ve is not None and self.ve_gate is not None) else None
        ve_gb = self.ve_gate.bias if (ve is not None and self.ve_gate is not None) else None
        q, k, v = _QWEN3_PRE(
            x, self.input_layernorm,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, self.k_sconv, self.v_sconv,
            ve, ve_gw, ve_gb,
            cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, self.eps,
        )
        o = M.gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)
        return _QWEN3_POST(
            x, o, self.o_proj.weight,
            self.post_attn_layernorm, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.eps, drop_p, self.training,
        )


class Qwen3KVsconvVESoftcap(nn.Module):
    """Pure-static Qwen3 + K/V 4-tap ShortConv + Untied Token Value Embeddings + Asymmetric Sigmoid Logit Softcap."""

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(c)
        self.c["arch"] = "qwen3_kvsconv_ve_softcap"
        V = int(c["vocab"])
        D = int(c["hidden"])
        L = int(c["layers"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        self.c["inter"] = int(c.get("inter", c.get("mlp_dim", 3072)))
        self.c["rope_dim"] = int(c.get("rope_dim", hd))
        self.c["rope_theta"] = float(c.get("rope_theta", 500000.0))
        self.c["eps"] = float(c.get("eps", 1e-5))

        num_ve_tables = int(c.get("num_ve_tables", 5))
        if "ve_layer_map" not in self.c:
            if num_ve_tables > 0:
                self.c["ve_layer_map"] = [-1] + [(l - 1) % num_ve_tables for l in range(1, L)]
            else:
                self.c["ve_layer_map"] = [-1] * L

        self.logit_softcap = bool(c.get("logit_softcap", True))
        self.checkpoint_layers = bool(c.get("checkpoint_layers", False))
        self.emb_dropout = float(c.get("emb_dropout", 0.0))
        self.neftune_eta = float(c.get("neftune_eta", 0.0))
        self.head_drop = float(c.get("head_drop", 0.0))
        self.resid_drop = float(c.get("resid_drop", 0.0))

        self.embed = nn.Embedding(V, D)
        if num_ve_tables > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(num_ve_tables)])
        else:
            self.ve_embeds = None

        self.layers = nn.ModuleList([Qwen3KVsconvBlock(self.c, l) for l in range(L)])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

    def compile_blocks(self, **kw):
        compile_qwen3_blocks(**kw)

    def uncompile_blocks(self):
        uncompile_qwen3_blocks()

    @torch.no_grad()
    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        if self.ve_embeds is not None:
            ve_std = 0.25 / math.sqrt(D)
            for ve_tab in self.ve_embeds:
                ve_tab.weight.copy_(tn(ve_tab.weight.shape) * ve_std)

        o_scale = float(self.c.get("o_init_scale", 0.5))
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            for lin in (blk.o_proj, blk.down_proj):
                lin.weight.copy_((tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1])) * o_scale)
            if blk.k_sconv is not None:
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            if blk.ve_gate is not None:
                blk.ve_gate.weight.zero_()
                blk.ve_gate.bias.fill_(-2.2)

        for n, p in self.named_parameters():
            if p.ndim == 1 and not n.endswith("ve_gate.bias"):
                p.fill_(1.0)

    def _embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        x = x.to(torch.bfloat16) if x.is_cuda else x.float()
        if self.training and self.neftune_eta > 0.0:
            rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            noise = torch.empty(x.shape, dtype=torch.float32, device=x.device).uniform_(-1.0, 1.0)
            x = (x.float() + noise * (self.neftune_eta * rms)).to(x.dtype)
        if self.training and self.emb_dropout > 0.0:
            x = F.dropout(x, p=self.emb_dropout, training=True)
        return x

    def hidden(
        self,
        ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        doc_keep: torch.Tensor | None = None,
        return_mid: bool = False,
        return_aux: bool = False,
        **kwargs,
    ):
        N = ids.shape[0]
        x = self._embed_tokens(ids)
        if doc_keep is not None:
            same1, same2, same3 = doc_same_masks_from_keep(doc_keep)
        else:
            same1, same2, same3 = doc_same_masks(N, cu_seqlens)

        ve_cache = None
        if self.ve_embeds is not None:
            dt = x.dtype
            ve_cache = []
            for ve_tab in self.ve_embeds:
                v_e = ve_tab(ids).to(dt)
                if self.training and self.emb_dropout > 0.0:
                    v_e = F.dropout(v_e, p=self.emb_dropout, training=True)
                ve_cache.append(v_e)

        drop_p = self.resid_drop if self.training else 0.0
        use_ckpt = self.checkpoint_layers and self.training and torch.is_grad_enabled()
        mid_idx = max(0, len(self.layers) // 2 - 1)
        h_mid = None

        for l_idx, blk in enumerate(self.layers):
            ve = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
            if use_ckpt:
                if ve is not None:
                    x = _ckpt(
                        lambda _x, _ve, _blk=blk: _blk(_x, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, _ve, drop_p),
                        x, ve, use_reentrant=False,
                    )
                else:
                    x = _ckpt(
                        lambda _x, _blk=blk: _blk(_x, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, None, drop_p),
                        x, use_reentrant=False,
                    )
            else:
                x = blk(x, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, ve, drop_p)
            if return_mid and l_idx == mid_idx:
                h_mid = rms_norm(x, self.norm, float(self.c.get("eps", 1e-5)))

        h = rms_norm(x, self.norm, float(self.c.get("eps", 1e-5)))
        if self.training and self.head_drop > 0.0:
            h = F.dropout(h, p=self.head_drop, training=True)
        if return_mid:
            return h, (h if h_mid is None else h_mid)
        if return_aux:
            return h, {}
        return h

    def forward_logits(self, h: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        W = self.lm_head.weight.to(h.dtype)
        N = h.shape[0]
        out = torch.empty((N, W.shape[0]), dtype=torch.float32, device=h.device)
        for i in range(0, N, chunk):
            raw = (h[i:i + chunk] @ W.t()).float()
            out[i:i + chunk] = apply_logit_softcap(raw) if self.logit_softcap else raw
        return out


def param_counts(model: Qwen3KVsconvVESoftcap) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    ve = sum(e.weight.numel() for e in model.ve_embeds) if model.ve_embeds is not None else 0
    head = model.lm_head.weight.numel()
    non_emb = total - emb - ve - head
    return {
        "total_params": total,
        "embed_params": emb,
        "ve_params": ve,
        "lm_head_params": head,
        "non_embedding_params": non_emb,
    }
