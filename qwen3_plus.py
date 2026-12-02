"""Qwen3-Plus (`Qwen3 + 4-tap <eos>-isolated K/V ShortConv + Untied Token VE + Asymmetric Sigmoid Softcap + SurfaceEmb`).

Pure-static native Hopper FA3 trunk (`~1.5M tok/s`) combining four independently controlled 32K Dev BPB wins:
  1. Qwen3 backbone (GQA + QK-RMSNorm + hybrid pre/post RMSNorm + SwiGLU + RoPE-500K, 3:1 SWA-2048 : Full-32K).
  2. `<eos>`-isolated 4-tap causal depthwise short conv on K and V (`(conv(x) + x) / sqrt(5)`).
  3. Untied Token Value Embeddings (`num_ve_tables` shared across layers `1..L-1`, gated `2 * sigmoid(ve_gate(h[:, :32]))`).
  4. Asymmetric Sigmoid Logit Softcap (`23 * sigmoid((z + 5) / 7.5)`), fused into `FusedDenseBF16CE` and `model.py`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

import model as M


QWEN3_PLUS_CONFIG = {
    "arch": "qwen3_plus",
    "vocab": 32768,
    "bos_id": 1,
    "eos_id": 2,
    "eot_id": -1,
    "hidden": 1024,
    "inter": 3072,
    "layers": 24,
    "heads": 16,
    "kv_heads": 4,
    "head_dim": 64,
    "rope_dim": 64,
    "rope_theta": 500000.0,
    "eps": 1e-5,
    "swa_window": 2048,
    "full_attn_every": 4,
    "use_sconv": True,
    "num_ve_tables": 5,
    "o_init_scale": 0.5,
    "logit_softcap": True,
    "checkpoint_layers": False,
    "emb_drop": 0.04,
    "mlp_drop": 0.04,
    "neftune_eta": 0.08,
    "seq_len": 32768,
}


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def doc_same_masks_from_keep(doc_keep: torch.Tensor):
    """Strictly causal 3-lag same-document masks `(same1, same2, same3)` derived directly from `doc_keep`."""
    n = int(doc_keep.shape[0])
    dev = doc_keep.device
    if n <= 1:
        z = torch.zeros((0, 1), dtype=torch.float32, device=dev)
        return z, z, z
    k1 = doc_keep[1:]
    same1 = k1.float().unsqueeze(-1)
    if n <= 2:
        z = torch.zeros((0, 1), dtype=torch.float32, device=dev)
        return same1, z, z
    k2 = k1[:-1] & k1[1:]
    same2 = k2.float().unsqueeze(-1)
    if n <= 3:
        z = torch.zeros((0, 1), dtype=torch.float32, device=dev)
        return same1, same2, z
    k3 = k2[:-1] & k1[2:]
    same3 = k3.float().unsqueeze(-1)
    return same1, same2, same3


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated across `<eos>`."""
    xf = x.float()
    wf = w3.squeeze(1).float()  # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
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
        g = 2.0 * torch.sigmoid(F.linear(h[:, :32], ve_gw.to(dt), ve_gb.to(dt)))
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


def _qwen3_attn_post(o, wo, ln_pa, eps: float, out_dtype: torch.dtype):
    N = o.shape[0]
    a = F.linear(o.reshape(N, -1).to(out_dtype), wo.to(out_dtype))
    return rms_norm(a, ln_pa, eps)


def _qwen3_mlp_post(x, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float):
    dt = x.dtype
    h = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))
    return rms_norm(m, ln_pm, eps)


_QWEN3_PRE = _qwen3_pre
_QWEN3_ATTN_POST = _qwen3_attn_post
_QWEN3_MLP_POST = _qwen3_mlp_post


def compile_blocks(**kw):
    global _QWEN3_PRE, _QWEN3_ATTN_POST, _QWEN3_MLP_POST
    _QWEN3_PRE = torch.compile(_qwen3_pre, **kw)
    _QWEN3_ATTN_POST = torch.compile(_qwen3_attn_post, **kw)
    _QWEN3_MLP_POST = torch.compile(_qwen3_mlp_post, **kw)


def uncompile_blocks():
    global _QWEN3_PRE, _QWEN3_ATTN_POST, _QWEN3_MLP_POST
    _QWEN3_PRE = _qwen3_pre
    _QWEN3_ATTN_POST = _qwen3_attn_post
    _QWEN3_MLP_POST = _qwen3_mlp_post


class Qwen3PlusBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D = int(c["hidden"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        I = int(c["inter"])
        self.layer_idx = int(layer_idx)
        self.H, self.KV, self.hd = H, KV, hd
        self.eps = float(c.get("eps", 1e-5))
        self.mlp_dim = I
        self.use_sconv = bool(c.get("use_sconv", True))
        ve_map = c.get("ve_layer_map", [])
        self.ve_table_idx = int(ve_map[layer_idx]) if layer_idx < len(ve_map) else -1
        swa_every = int(c.get("full_attn_every", 4))
        swa_win = int(c.get("swa_window", 2048))
        n_layers = int(c["layers"])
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
            self.k_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(4, 1, KV * hd))
        else:
            self.k_sconv = None
            self.v_sconv = None

        if self.ve_table_idx >= 0:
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
        a = _QWEN3_ATTN_POST(o, self.o_proj.weight, self.post_attn_layernorm, self.eps, x.dtype)
        if self.training and drop_p > 0.0:
            a = F.dropout(a, p=drop_p, training=True)
        x = x + a
        m = _QWEN3_MLP_POST(
            x, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.eps,
        )
        if self.training and drop_p > 0.0:
            m = F.dropout(m, p=drop_p, training=True)
        return x + m


class Qwen3PlusModel(nn.Module):
    """Pure-static Qwen3-Plus trunk implementing the exact `MHGAU` / `Inkling2Model` interface."""

    supports_pre_mlp_ttt = False

    def __init__(self, c: dict):
        super().__init__()
        self.c = dict(QWEN3_PLUS_CONFIG)
        self.c.update(c)
        self.c["arch"] = "qwen3_plus"
        V = int(self.c["vocab"])
        D = int(self.c["hidden"])
        L = int(self.c["layers"])
        KV = int(self.c["kv_heads"])
        hd = int(self.c["head_dim"])
        self.c["rope_dim"] = int(self.c.get("rope_dim", hd))
        self.c["rope_theta"] = float(self.c.get("rope_theta", 500000.0))

        num_ve_tables = int(self.c.get("num_ve_tables", 5))
        if "ve_layer_map" not in self.c:
            if num_ve_tables > 0:
                self.c["ve_layer_map"] = [-1] + [(l - 1) % num_ve_tables for l in range(1, L)]
            else:
                self.c["ve_layer_map"] = [-1] * L

        self.emb_drop = float(self.c.get("emb_drop", 0.0))
        self.mlp_drop = float(self.c.get("mlp_drop", 0.0))
        self.neftune_eta = float(self.c.get("neftune_eta", 0.0))
        self.checkpoint_layers = bool(self.c.get("checkpoint_layers", False))

        self.embed = nn.Embedding(V, D)
        self.surface_rows = None
        self.head_surface_rows = None
        if num_ve_tables > 0:
            self.ve_embeds = nn.ModuleList([nn.Embedding(V, KV * hd) for _ in range(num_ve_tables)])
        else:
            self.ve_embeds = None

        self.layers = nn.ModuleList([Qwen3PlusBlock(self.c, l) for l in range(L)])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        import lexical as LX
        return LX.embed(ids, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        import lexical as LX
        if getattr(self, "surface_rows", None) is not None:
            LX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            self.surface_rows = None
        if getattr(self, "head_surface_rows", None) is not None:
            LX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None

    @torch.no_grad()
    def reset_parameters(self, seed: int):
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
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            for lin in (blk.o_proj, blk.down_proj):
                lin.weight.copy_((tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1])) * o_scale)
            if blk.k_sconv is not None:
                sc_std = float(self.c.get("sconv_init_std", 0.02))
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sc_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sc_std)
            if blk.ve_gate is not None:
                blk.ve_gate.weight.zero_()
                blk.ve_gate.bias.fill_(-2.2)

        for n, p in self.named_parameters():
            if p.ndim == 1 and not n.endswith("ve_gate.bias"):
                p.fill_(1.0)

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
        **kwargs,
    ) -> torch.Tensor:
        act_dtype = torch.bfloat16 if ids_flat.is_cuda else torch.float32
        x = self.embed_tokens(ids_flat).to(act_dtype)
        if self.training and self.neftune_eta > 0.0:
            rms = x.detach().float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            noise = torch.empty(x.shape, dtype=torch.float32, device=x.device).uniform_(-1.0, 1.0)
            x = (x.float() + noise * (self.neftune_eta * rms)).to(act_dtype)
        if self.training and self.emb_drop > 0.0:
            x = F.dropout(x, p=self.emb_drop, training=True)

        same1, same2, same3 = doc_same_masks_from_keep(doc_keep)

        ve_cache = None
        if self.ve_embeds is not None:
            ve_cache = []
            for ve_tab in self.ve_embeds:
                v_e = ve_tab(ids_flat).to(act_dtype)
                if self.training and self.emb_drop > 0.0:
                    v_e = F.dropout(v_e, p=self.emb_drop, training=True)
                ve_cache.append(v_e)

        drop_p = self.mlp_drop if self.training else 0.0
        use_ckpt = self.checkpoint_layers and self.training and torch.is_grad_enabled()

        for blk in self.layers:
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

        return rms_norm(x, self.norm, float(self.c.get("eps", 1e-5))).to(act_dtype)
