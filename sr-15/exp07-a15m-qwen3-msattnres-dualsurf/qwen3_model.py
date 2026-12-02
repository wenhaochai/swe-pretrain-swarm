"""Qwen3+ Multi-Scale Block-AttnRes + AttnGate + 4-Tap K/V ShortConv + Untied VE + Compile-Away DualSurface + Softcap.

Group A (`sr-15/exp07`, `#21c6ac0`): scaled 60m pure-static trunk (`16L x 1024D`) combining:
  1. Qwen3 GQA + QK-RMSNorm + hybrid pre/post RMSNorm + SwiGLU + RoPE-500K (`M.gau_varlen_attn` Hopper SM90 FA3).
  2. Multi-scale descending local SWA + global 32K cycle `(2048, 1024, 512, -1)` aligned with each 4-layer block
     (`-41.7%` local FA3 KV tiles and `-0.0123` unseen-repo BPB vs uniform SWA when paired with `Block AttnRes`).
  3. `<eos>`-isolated 4-tap causal depthwise short conv on K and V (`(conv(x) + x) / sqrt(5)`).
  4. Untied Token Value Embeddings (`num_ve_tables=5` across layers `1..L-1`, `2 * sigmoid(ve_gate(h[:, :32]))`).
  5. Per-head identity-init sigmoid attention output gate (`2 * sigmoid(attn_gate(h[:, :32]))`).
  6. Token-adaptive `Block AttnRes` (`block_size=4`, Hopper SM90 zero-spill `TK.fused_block_attn_res_norm`).
  7. Compile-away 4-channel subword `DualSurface` (`InSurface` + `SurfHead`, folds in-place with `max_diff = 0.0`).
  8. Asymmetric Sigmoid Logit Softcap (`23.0 * sigmoid((logits + 5.0) / 7.5)`), fused into 396-CTA SM90 `FusedDenseBF16CE`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

import lexical as LEX
import model as M
import triton_kernels as TK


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


def _qwen3_pre_from_h(
    h, wq, wk, wv, qn, kn, k_sc, v_sc,
    ve, ve_gw, ve_gb,
    cos, sin, same1, same2, same3,
    H: int, KV: int, hd: int, gate_in_dim: int, eps: float,
):
    N = h.shape[0]
    dt = h.dtype
    q = F.linear(h, wq.to(dt)).view(N, H, hd)
    k = F.linear(h, wk.to(dt))
    v = F.linear(h, wv.to(dt))
    if ve is not None:
        g = 2.0 * torch.sigmoid(F.linear(h[:, :gate_in_dim], ve_gw.to(dt), ve_gb.to(dt)))  # [N, KV]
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


def _qwen3_attn_out_boundary(x, h, o, attn_gw, attn_gb, wo, ln_pa, gate_in_dim: int, eps: float, drop_p: float, training: bool):
    N, D = x.shape
    dt = x.dtype
    if attn_gw is not None:
        ag = 2.0 * torch.sigmoid(F.linear(h[:, :gate_in_dim], attn_gw.to(dt), attn_gb.to(dt)))
        o = o * ag.unsqueeze(-1)
    a = rms_norm(F.linear(o.reshape(N, -1), wo.to(dt)), ln_pa, eps)
    if training and drop_p > 0.0:
        a = F.dropout(a, p=drop_p, training=True)
    nbr = F.rms_norm(x.float(), (D,), eps=eps).to(dt)
    return nbr, a


def _qwen3_attn_out_inner(x, h, o, attn_gw, attn_gb, wo, ln_pa, gate_in_dim: int, eps: float, drop_p: float, training: bool):
    N = x.shape[0]
    dt = x.dtype
    if attn_gw is not None:
        ag = 2.0 * torch.sigmoid(F.linear(h[:, :gate_in_dim], attn_gw.to(dt), attn_gb.to(dt)))
        o = o * ag.unsqueeze(-1)
    a = rms_norm(F.linear(o.reshape(N, -1), wo.to(dt)), ln_pa, eps)
    if training and drop_p > 0.0:
        a = F.dropout(a, p=drop_p, training=True)
    return x + a


def _qwen3_mlp_out(residual, hm, wg, wu, wd, ln_pm, eps: float, drop_p: float, training: bool):
    dt = residual.dtype
    m = F.linear(F.silu(F.linear(hm, wg.to(dt))) * F.linear(hm, wu.to(dt)), wd.to(dt))
    m = rms_norm(m, ln_pm, eps)
    if training and drop_p > 0.0:
        m = F.dropout(m, p=drop_p, training=True)
    return residual + m


def _qwen3_post_std(
    x, h, o, attn_gw, attn_gb, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm,
    gate_in_dim: int, eps: float, drop_p: float, training: bool,
):
    N = x.shape[0]
    dt = x.dtype
    if attn_gw is not None:
        ag = 2.0 * torch.sigmoid(F.linear(h[:, :gate_in_dim], attn_gw.to(dt), attn_gb.to(dt)))
        o = o * ag.unsqueeze(-1)
    a = rms_norm(F.linear(o.reshape(N, -1), wo.to(dt)), ln_pa, eps)
    if training and drop_p > 0.0:
        a = F.dropout(a, p=drop_p, training=True)
    x = x + a
    hm = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(hm, wg.to(dt))) * F.linear(hm, wu.to(dt)), wd.to(dt))
    m = rms_norm(m, ln_pm, eps)
    if training and drop_p > 0.0:
        m = F.dropout(m, p=drop_p, training=True)
    return x + m


_QWEN3_PRE_FROM_H = _qwen3_pre_from_h
_QWEN3_ATTN_OUT_BOUNDARY = _qwen3_attn_out_boundary
_QWEN3_ATTN_OUT_INNER = _qwen3_attn_out_inner
_QWEN3_MLP_OUT = _qwen3_mlp_out
_QWEN3_POST_STD = _qwen3_post_std


def compile_qwen3_blocks(**kw):
    global _QWEN3_PRE_FROM_H, _QWEN3_ATTN_OUT_BOUNDARY, _QWEN3_ATTN_OUT_INNER, _QWEN3_MLP_OUT, _QWEN3_POST_STD
    _QWEN3_PRE_FROM_H = torch.compile(_qwen3_pre_from_h, **kw)
    _QWEN3_ATTN_OUT_BOUNDARY = torch.compile(_qwen3_attn_out_boundary, **kw)
    _QWEN3_ATTN_OUT_INNER = torch.compile(_qwen3_attn_out_inner, **kw)
    _QWEN3_MLP_OUT = torch.compile(_qwen3_mlp_out, **kw)
    _QWEN3_POST_STD = torch.compile(_qwen3_post_std, **kw)


def uncompile_qwen3_blocks():
    global _QWEN3_PRE_FROM_H, _QWEN3_ATTN_OUT_BOUNDARY, _QWEN3_ATTN_OUT_INNER, _QWEN3_MLP_OUT, _QWEN3_POST_STD
    _QWEN3_PRE_FROM_H = _qwen3_pre_from_h
    _QWEN3_ATTN_OUT_BOUNDARY = _qwen3_attn_out_boundary
    _QWEN3_ATTN_OUT_INNER = _qwen3_attn_out_inner
    _QWEN3_MLP_OUT = _qwen3_mlp_out
    _QWEN3_POST_STD = _qwen3_post_std


def resolve_layer_windows(c: dict) -> list[int]:
    n_layers = int(c["layers"])
    explicit = c.get("layer_windows")
    if explicit and len(explicit) == n_layers:
        out = [int(w) for w in explicit]
        if out:
            out[-1] = -1
        return out
    cycle = c.get("window_cycle")
    if isinstance(cycle, str):
        cycle = [int(x.strip()) for x in cycle.split(",") if x.strip()]
    if cycle:
        out = []
        for l_i in range(n_layers):
            w_raw = int(cycle[l_i % len(cycle)])
            out.append(-1 if (w_raw <= 0 or l_i == n_layers - 1) else w_raw)
        return out
    swa_every = max(1, int(c.get("full_attn_every", 4)))
    swa_win = int(c.get("swa_window", 2048))
    out = []
    for l_i in range(n_layers):
        is_full = (swa_win <= 0) or ((l_i + 1) % swa_every == 0) or (l_i == n_layers - 1)
        out.append(-1 if is_full else swa_win)
    return out


class Qwen3KVsconvBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = int(c["hidden"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]), int(c["inter"])
        self.layer_idx = int(layer_idx)
        self.D, self.H, self.KV, self.hd = D, H, KV, hd
        self.gate_in_dim = min(32, D)
        self.eps = float(c.get("eps", 1e-5))
        self.use_sconv = bool(c.get("use_sconv", True))
        self.use_attn_gate = bool(c.get("use_attn_gate", True))
        self.use_block_attn_res = bool(c.get("use_block_attn_res", True))
        self.attn_res_block_size = max(1, int(c.get("attn_res_block_size", 4)))
        self.is_block_boundary = self.use_block_attn_res and (self.layer_idx % self.attn_res_block_size == 0)
        self.ve_table_idx = int(c["ve_layer_map"][layer_idx]) if (layer_idx < len(c.get("ve_layer_map", []))) else -1
        self.window = int(c["layer_windows"][layer_idx])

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
            self.register_parameter("k_sconv", None)
            self.register_parameter("v_sconv", None)

        if self.ve_table_idx >= 0:
            self.ve_gate = nn.Linear(self.gate_in_dim, KV, bias=True)
        else:
            self.ve_gate = None

        if self.use_attn_gate:
            self.attn_gate = nn.Linear(self.gate_in_dim, H, bias=True)
        else:
            self.attn_gate = None

        if self.use_block_attn_res:
            if self.layer_idx > 0:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("attn_res_query", None)
            self.mlp_res_query = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("attn_res_query", None)
            self.register_parameter("mlp_res_query", None)

    def forward(
        self, x, normed_blocks, cos, sin, cu_seqlens, max_seqlen: int,
        same1, same2, same3, ve, drop_p: float,
    ):
        if self.use_block_attn_res and self.attn_res_query is not None:
            h = TK.fused_block_attn_res_norm(x, self.attn_res_query, self.input_layernorm, self.eps, normed_blocks)
        else:
            h = TK.fused_rms_norm(x, self.input_layernorm, self.eps)
            if x.is_cuda and h.dtype != torch.bfloat16:
                h = h.to(torch.bfloat16)

        ve_gw = self.ve_gate.weight if (ve is not None and self.ve_gate is not None) else None
        ve_gb = self.ve_gate.bias if (ve is not None and self.ve_gate is not None) else None
        q, k, v = _QWEN3_PRE_FROM_H(
            h,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, self.k_sconv, self.v_sconv,
            ve, ve_gw, ve_gb,
            cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, self.gate_in_dim, self.eps,
        )
        o = M.gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, self.window)

        attn_gw = self.attn_gate.weight if self.attn_gate is not None else None
        attn_gb = self.attn_gate.bias if self.attn_gate is not None else None

        if self.use_block_attn_res:
            if self.is_block_boundary:
                nbr, residual = _QWEN3_ATTN_OUT_BOUNDARY(
                    x, h, o, attn_gw, attn_gb, self.o_proj.weight, self.post_attn_layernorm,
                    self.gate_in_dim, self.eps, drop_p, self.training,
                )
                normed_blocks = (*normed_blocks, nbr)
            else:
                residual = _QWEN3_ATTN_OUT_INNER(
                    x, h, o, attn_gw, attn_gb, self.o_proj.weight, self.post_attn_layernorm,
                    self.gate_in_dim, self.eps, drop_p, self.training,
                )
            hm = TK.fused_block_attn_res_norm(
                residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, normed_blocks
            )
            x_out = _QWEN3_MLP_OUT(
                residual, hm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_layernorm, self.eps, drop_p, self.training,
            )
            return x_out, normed_blocks

        x_out = _QWEN3_POST_STD(
            x, h, o, attn_gw, attn_gb, self.o_proj.weight,
            self.post_attn_layernorm, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.gate_in_dim, self.eps, drop_p, self.training,
        )
        return x_out, normed_blocks


class Qwen3KVsconvVESoftcap(nn.Module):
    """Pure-static Qwen3+ (`Block AttnRes + Multi-Scale SWA + AttnGate + K/V ShortConv + VE + DualSurface + Softcap`)."""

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
        self.c["use_attn_gate"] = bool(c.get("use_attn_gate", True))
        self.c["use_block_attn_res"] = bool(c.get("use_block_attn_res", True))
        self.c["attn_res_block_size"] = max(1, int(c.get("attn_res_block_size", 4)))
        self.c["layer_windows"] = resolve_layer_windows(self.c)

        num_ve_tables = int(c.get("num_ve_tables", 5))
        if "ve_layer_map" not in self.c:
            if num_ve_tables > 0:
                self.c["ve_layer_map"] = [-1] + [(l - 1) % num_ve_tables for l in range(1, L)]
            else:
                self.c["ve_layer_map"] = [-1] * L

        self.use_block_attn_res = bool(self.c["use_block_attn_res"])
        self.logit_softcap = bool(c.get("logit_softcap", False))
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
        if self.use_block_attn_res:
            self.final_input_query = nn.Parameter(torch.zeros(D))
        else:
            self.register_parameter("final_input_query", None)
        self.lm_head = nn.Linear(D, V, bias=False)

        # Train-only compile-away DualSurface lookup tables (`None` after `fold_surfaces_()`)
        self.embed_surface_rows = None
        self.head_surface_rows = None
        self._eval_W_cache = None

    def compile_blocks(self, **kw):
        compile_qwen3_blocks(**kw)

    def uncompile_blocks(self):
        uncompile_qwen3_blocks()

    @torch.no_grad()
    def set_surface_rows(self, embed_rows: torch.Tensor | None, head_rows: torch.Tensor | None = None):
        dev = self.embed.weight.device
        if head_rows is None:
            head_rows = embed_rows
        self.embed_surface_rows = embed_rows.to(device=dev, dtype=torch.long) if embed_rows is not None else None
        self.head_surface_rows = head_rows.to(device=dev, dtype=torch.long) if head_rows is not None else None
        self._eval_W_cache = None
        if self.embed_surface_rows is not None:
            LEX.zero_non_owner_(self.embed.weight, self.embed_surface_rows)
        if self.head_surface_rows is not None:
            LEX.zero_non_owner_(self.lm_head.weight, self.head_surface_rows)

    @torch.no_grad()
    def fold_surfaces_(self):
        if self.embed_surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.embed_surface_rows)
            self.embed_surface_rows = None
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None
        self._eval_W_cache = None

    @torch.no_grad()
    def embed_tokens_detached(self, ids: torch.Tensor) -> torch.Tensor:
        w = self.embed.weight.detach()
        if self.embed_surface_rows is not None:
            x = LEX.embed(ids, w, self.embed_surface_rows)
        else:
            x = F.embedding(ids, w)
        return x.to(torch.bfloat16) if x.is_cuda else x.float()

    @torch.no_grad()
    def reset_parameters(self, seed: int):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device, dtype=torch.float32)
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
        self.norm.fill_(1.0)
        if self.final_input_query is not None:
            self.final_input_query.zero_()

        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
            for lin in (blk.o_proj, blk.down_proj):
                lin.weight.copy_((tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1])) * o_scale)
            blk.input_layernorm.fill_(1.0)
            blk.post_attn_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.post_mlp_layernorm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.k_sconv is not None:
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            if blk.ve_gate is not None:
                blk.ve_gate.weight.zero_()
                blk.ve_gate.bias.fill_(-2.2)
            if blk.attn_gate is not None:
                blk.attn_gate.weight.zero_()
                blk.attn_gate.bias.zero_()
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            if blk.mlp_res_query is not None:
                blk.mlp_res_query.zero_()

    def _embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.embed_surface_rows is not None:
            x = LEX.embed(ids, self.embed.weight, self.embed_surface_rows)
        else:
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
        normed_blocks = ()
        eps = float(self.c.get("eps", 1e-5))

        for l_idx, blk in enumerate(self.layers):
            ve = ve_cache[blk.ve_table_idx] if (ve_cache is not None and blk.ve_table_idx >= 0) else None
            if use_ckpt:
                def _run_blk(_x, _ve, *_nbs, _blk=blk):
                    return _blk(_x, _nbs, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, _ve, drop_p)
                x, normed_blocks = _ckpt(_run_blk, x, ve, *normed_blocks, use_reentrant=False)
            else:
                x, normed_blocks = blk(
                    x, normed_blocks, cos, sin, cu_seqlens, max_seqlen, same1, same2, same3, ve, drop_p
                )
            if return_mid and l_idx == mid_idx:
                if self.use_block_attn_res and self.final_input_query is not None and normed_blocks:
                    h_mid = TK.fused_block_attn_res_norm(x, self.final_input_query, self.norm, eps, normed_blocks)
                else:
                    h_mid = TK.fused_rms_norm(x, self.norm, eps)

        if self.use_block_attn_res and self.final_input_query is not None and normed_blocks:
            h = TK.fused_block_attn_res_norm(x, self.final_input_query, self.norm, eps, normed_blocks)
        else:
            h = TK.fused_rms_norm(x, self.norm, eps)
            if x.is_cuda and h.dtype != torch.bfloat16:
                h = h.to(torch.bfloat16)

        if self.training and self.head_drop > 0.0:
            h = F.dropout(h, p=self.head_drop, training=True)
        if return_mid:
            return h, (h if h_mid is None else h_mid)
        if return_aux:
            return h, {}
        return h

    def forward_logits(self, h: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        if self.head_surface_rows is not None:
            W_t = LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows).to(h.dtype).t()
            V = W_t.shape[1]
        else:
            w_p = self.lm_head.weight
            V = w_p.shape[0]
            if not self.training:
                ck = (w_p.data_ptr(), w_p._version, h.dtype, w_p.device)
                if self._eval_W_cache is not None and self._eval_W_cache[0] == ck:
                    W_t = self._eval_W_cache[1]
                else:
                    W_t = w_p.to(h.dtype).t()
                    self._eval_W_cache = (ck, W_t)
            else:
                W_t = w_p.to(h.dtype).t()
        N = h.shape[0]
        if N == 0:
            return torch.empty((0, V), dtype=torch.float32, device=h.device)
        if N <= chunk:
            raw = (h @ W_t).float()
            return apply_logit_softcap(raw) if self.logit_softcap else raw
        out = torch.empty((N, V), dtype=torch.float32, device=h.device)
        for i in range(0, N, chunk):
            raw = (h[i:i + chunk] @ W_t).float()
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
