"""Orthogonal Family B: DeepQwen3KVsconvVE (sr-66/exp07).

Unlooped 24L Hopper-FA3 Qwen3 with 3:1 SWA-2048:Full-32K, 4-tap K/V ShortConv,
8 Untied Token Value Embeddings (VE), Asymmetric Sigmoid Logit Softcap
(`23.0 * sigmoid((raw + 5.0) / 7.5)`), Fused Triton BlockAttnRes, and compile-away
DualSurface (`surface_rows` + `head_surface_rows`).

100% pure-static causal LM trunk — ZERO copy / pointer / copy-mixer / TTA modules.
"""

import inspect
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


CONFIG_DEEP24_QWEN_VE = dict(
    arch="qwen3_kvsconv_ve",
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    hidden=1280,
    inter=3072,
    layers=24,
    heads=20,
    kv_heads=4,
    head_dim=64,
    rope_theta=1000000.0,
    sliding_window_size=2048,
    global_every=4,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    ve_layers=[1, 2, 3, 4, 19, 20, 21, 22],
    ve_gate_dim=32,
    ve_init_std=0.02,
    n_layers_per_attn_res_block=4,
    out_init_scale=0.5,
    checkpoint_every=2,
    logit_softcap="asym_sigmoid",
    eps=1e-6,
    seq_len=32768,
)

CONFIG_DEEP16_QWEN_VE = dict(**CONFIG_DEEP24_QWEN_VE)
CONFIG_DEEP16_QWEN_VE.update(
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    ve_layers=[1, 2, 3, 12, 13, 14],
    checkpoint_every=0,
)

CONFIG_TINY_QWEN_VE = dict(**CONFIG_DEEP24_QWEN_VE)
CONFIG_TINY_QWEN_VE.update(
    hidden=128,
    inter=256,
    layers=4,
    heads=4,
    kv_heads=2,
    head_dim=32,
    sliding_window_size=64,
    global_every=2,
    ve_layers=[0, 3],
    ve_gate_dim=16,
    n_layers_per_attn_res_block=2,
    checkpoint_every=0,
    seq_len=256,
)


def apply_logit_softcap(logits: torch.Tensor, mode: str = "none") -> torch.Tensor:
    if mode == "asym_sigmoid":
        return 23.0 * torch.sigmoid((logits + 5.0) * (1.0 / 7.5))
    return logits


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int):
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    start = torch.repeat_interleave(cu_seqlens[:-1], lengths, dim=0, output_size=n_tokens).contiguous()
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    same1 = (pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else start.new_zeros((0, 1), dtype=torch.float32)
    same2 = (pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else start.new_zeros((0, 1), dtype=torch.float32)
    same3 = (pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else start.new_zeros((0, 1), dtype=torch.float32)
    return start, pos, same1, same2, same3


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


# ------------------------------------------------------------------ Fused Triton BlockAttnRes
if _HAS_TRITON:
    @triton.jit
    def _ar_col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _ar_pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _ar_pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _ar_col(pr, cw, NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _ar_col(pr, cw, k)[:, None] * x
            tl.store(Out + rbase[:, None] + cols[None, :], acc0, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D
            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                g0 = tl.load(G + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                qv = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32)
                sp += tl.where(cw[None, :] == NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)

            seg = cw < KP
            tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
            t = tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                g0 = tl.load(G + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _ar_col(ds, cw, NB)
                dx = _ar_col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _ar_col(ds, cw, k)
                    dx = _ar_col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    dsk = _ar_pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)

    class _BlockAttnRes(torch.autograd.Function):
        FWD_CFG = (8, 64, 4)
        BWD_CFG = (8, 64, 4)
        BWD_TILES = 16

        @staticmethod
        def forward(ctx, query, partial, eps, *blocks):
            D = partial.shape[-1]
            N = partial.numel() // D
            if N == 0:
                ctx.is_empty = True
                ctx.meta = (D, query.shape, query.dtype, partial.dtype, tuple(b.dtype for b in blocks))
                return torch.empty((0, D), device=partial.device, dtype=torch.float32)
            ctx.is_empty = False
            partial_c = partial.contiguous()
            blocks_c = tuple(b.contiguous() for b in blocks)
            qw = query.reshape(1, D).contiguous()
            nb = len(blocks_c)
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = kp
            out = torch.empty((N, D), device=partial.device, dtype=torch.float32)
            rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
            probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
            bn, bd, nw = _BlockAttnRes.FWD_CFG
            scale = D ** -0.5
            _ar_fwd_kernel[(triton.cdiv(N, bn),)](
                blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
                D=D, NB=nb, NQ=1, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
            )
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (kp, w, N, D, scale, query.shape)
            return out

        @staticmethod
        def backward(ctx, gout):
            if ctx.is_empty:
                D, qshape, qdt, pdt, bdts = ctx.meta
                return (
                    torch.zeros(qshape, device=gout.device, dtype=qdt),
                    torch.empty((0, D), device=gout.device, dtype=pdt),
                    None,
                    *(torch.empty((0, D), device=gout.device, dtype=dt) for dt in bdts),
                )
            qw, partial, rstd, probs, *blocks = ctx.saved_tensors
            kp, w, N, D, scale, qshape = ctx.meta
            g = gout.contiguous()
            bn, bd, nw = _BlockAttnRes.BWD_CFG
            grid = triton.cdiv(N, bn * _BlockAttnRes.BWD_TILES)
            d_blocks = tuple(torch.empty_like(b) for b in blocks)
            d_partial = torch.empty_like(partial)
            dq_part = torch.empty((grid, D), device=partial.device, dtype=torch.float32)
            _ar_bwd_kernel[(grid,)](
                tuple(blocks) or (partial,), partial, qw, g, rstd, probs,
                d_blocks or (d_partial,), d_partial, dq_part,
                N, scale, D=D, NB=len(blocks), NQ=1, KP=kp, W=w,
                BLOCK_N=bn, BLOCK_D=bd, TILES=_BlockAttnRes.BWD_TILES, num_warps=nw,
            )
            dq = (dq_part.sum(0) * scale).reshape(qshape).to(qw.dtype)
            return (dq, d_partial, None, *d_blocks)


def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    qf = query.float() * scale
    scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, 0:1] * states[0].float()
    for k in range(1, len(states)):
        out = out + probs[:, k:k + 1] * states[k].float()
    return out


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if (
        _HAS_TRITON
        and partial.is_cuda
        and partial.shape[-1] >= 16
        and query.ndim == 1
        and len({b.dtype for b in normed_blocks}) <= 1
    ):
        return _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


# ------------------------------------------------------------------ Qwen3 stages + compile toggle
def _apply_rope_fn(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat((-xf[..., d:], xf[..., :d]), dim=-1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _qwen_attn_pre(
    h_in: torch.Tensor, ln_w: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    qn_w: torch.Tensor, kn_w: torch.Tensor,
    k_sconv_w: torch.Tensor, v_sconv_w: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    H: int, KV: int, hd: int, eps: float,
):
    N = h_in.shape[0]
    xn = rms_norm_f32(h_in, ln_w, eps).to(torch.bfloat16)
    q = F.linear(xn, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(xn, wk.to(torch.bfloat16))
    v_raw = F.linear(xn, wv.to(torch.bfloat16))
    k = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    q = rms_norm_f32(q, qn_w, eps).to(torch.bfloat16)
    k = rms_norm_f32(k, kn_w, eps).to(torch.bfloat16)
    q = _apply_rope_fn(q, cos, sin)
    k = _apply_rope_fn(k, cos, sin)
    return xn, q, k, v


def _qwen_attn_out(h_res: torch.Tensor, attn_out: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    N = h_res.shape[0]
    y = F.linear(attn_out.reshape(N, -1).to(torch.bfloat16), wo.to(torch.bfloat16))
    return (h_res.float() + y.float()).to(torch.bfloat16)


def _qwen_mlp_stage(
    h_res: torch.Tensor, h_in: torch.Tensor, ln_w: torch.Tensor,
    wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, eps: float,
) -> torch.Tensor:
    xn = rms_norm_f32(h_in, ln_w, eps).to(torch.bfloat16)
    g = F.linear(xn, wg.to(torch.bfloat16))
    u = F.linear(xn, wu.to(torch.bfloat16))
    act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    y = F.linear(act, wd.to(torch.bfloat16))
    return (h_res.float() + y.float()).to(torch.bfloat16)


_QWEN_PRE = _qwen_attn_pre
_QWEN_OUT = _qwen_attn_out
_QWEN_MLP = _qwen_mlp_stage
_BLOCK_AR = _block_attn_res_dispatch
_QWEN_COMPILED_CACHE = None
_QWEN_IS_COMPILED = False


def compile_qwen_blocks(**kw):
    global _QWEN_COMPILED_CACHE
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.cache_size_limit = max(64, int(_dynamo.config.cache_size_limit))
    except Exception:
        pass
    _QWEN_COMPILED_CACHE = (
        torch.compile(_qwen_attn_pre, **kw),
        torch.compile(_qwen_attn_out, **kw),
        torch.compile(_qwen_mlp_stage, **kw),
    )
    set_compiled_qwen_blocks(True)


def set_compiled_qwen_blocks(enabled: bool) -> bool:
    global _QWEN_PRE, _QWEN_OUT, _QWEN_MLP, _QWEN_IS_COMPILED
    prev = _QWEN_IS_COMPILED
    if enabled and _QWEN_COMPILED_CACHE is not None:
        _QWEN_PRE, _QWEN_OUT, _QWEN_MLP = _QWEN_COMPILED_CACHE
        _QWEN_IS_COMPILED = True
    else:
        _QWEN_PRE = _qwen_attn_pre
        _QWEN_OUT = _qwen_attn_out
        _QWEN_MLP = _qwen_mlp_stage
        _QWEN_IS_COMPILED = False
    return prev


def reset_compiled_qwen_blocks():
    global _QWEN_COMPILED_CACHE
    set_compiled_qwen_blocks(False)
    _QWEN_COMPILED_CACHE = None
    try:
        import torch._dynamo as _dynamo
        _dynamo.reset()
    except Exception:
        pass


# ------------------------------------------------------------------ Hopper FA3 Varlen + Fallback
_FA3_CAPS: dict = {}


def _probe_fa3(H: int, KV: int, hd: int):
    key = (int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    try:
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
        has_win = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.inference_mode(False), torch.enable_grad():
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


def _rope_tables(max_t: int, head_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(max_t, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _cpu_varlen_causal_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens: torch.Tensor, window_size: int = -1,
) -> torch.Tensor:
    N, H, hd = q.shape
    KV = k.shape[1]
    scale = hd ** -0.5
    cu_cpu = cu_seqlens.detach().cpu().tolist()
    outs = []
    for i in range(len(cu_cpu) - 1):
        a, b = int(cu_cpu[i]), int(cu_cpu[i + 1])
        L = b - a
        if L <= 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        if H != KV:
            rep = H // KV
            ki = ki.repeat_interleave(rep, dim=1)
            vi = vi.repeat_interleave(rep, dim=1)
        if window_size > 0 and window_size < L:
            idx = torch.arange(L, device=q.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < window_size)
            oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, scale=scale)
        else:
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale)
        outs.append(oi.squeeze(0).transpose(0, 1).to(q.dtype))
    if not outs:
        return q.new_zeros((N, H, hd))
    return torch.cat(outs, dim=0)


def _fa3_varlen_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens: torch.Tensor, max_seqlen: int, window_size: int = -1,
) -> torch.Tensor:
    if q.is_cuda:
        N, H, hd = q.shape
        KV = k.shape[1]
        mod, glob_ok, win_ok = _probe_fa3(H, KV, hd)
        if glob_ok and mod is not None:
            kw = dict(softmax_scale=hd ** -0.5, causal=True)
            if window_size > 0 and win_ok:
                kw["window_size"] = (int(window_size) - 1, 0)
            o = mod.flash_attn_varlen_func(
                q.contiguous(), k.contiguous(), v.contiguous(),
                cu_seqlens, cu_seqlens, int(max_seqlen), int(max_seqlen),
                **kw,
            )
            return o[0] if isinstance(o, tuple) else o
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, window_size=window_size)


class Qwen3KVsconvVEBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        sconv_k = int(c.get("sconv_kernel_size", 4))
        self.layer_idx = int(layer_idx)
        self.H, self.KV, self.hd = int(H), int(KV), int(hd)
        self.eps = float(c.get("eps", 1e-6))
        glob_every = int(c.get("global_every", 4))
        self.is_global = ((layer_idx + 1) % glob_every == 0)
        self.window = -1 if self.is_global else int(c.get("sliding_window_size", 2048))
        blk_sz = int(c.get("n_layers_per_attn_res_block", 4))
        self.is_block_boundary = (layer_idx % blk_sz == 0)

        self.attn_res_query = None if self.is_block_boundary else nn.Parameter(torch.zeros(D))
        self.mlp_res_query = nn.Parameter(torch.zeros(D))
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.k_sconv = nn.Parameter(torch.zeros(sconv_k, 1, KV * hd))
        self.v_sconv = nn.Parameter(torch.zeros(sconv_k, 1, KV * hd))

        ve_layers = set(c.get("ve_layers", ()))
        self.has_ve = (layer_idx in ve_layers)
        self.ve_gate_dim = int(c.get("ve_gate_dim", 32))
        if self.has_ve:
            self.ve_embed = nn.Embedding(int(c["vocab"]), KV * hd)
            self.ve_embed.weight._adam_only = True
            self.ve_embed.weight._is_embed = True
            self.ve_gate = nn.Linear(self.ve_gate_dim, KV, bias=False)
            self.ve_gate.weight._adam_only = True
        else:
            self.ve_embed = None
            self.ve_gate = None

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(
        self, hidden_states, normed_blocks, ids, cos, sin,
        cu_seqlens, max_seqlen, same1, same2, same3,
    ):
        eps = self.eps
        nbr = None
        if self.is_block_boundary:
            nbr = unweighted_rms_norm_f32(hidden_states, eps).to(hidden_states.dtype)
            cur_blocks = [*normed_blocks, nbr]
            h_attn_in = hidden_states
        else:
            cur_blocks = normed_blocks
            h_attn_in = (
                _BLOCK_AR(cur_blocks, hidden_states, self.attn_res_query, eps)
                if self.attn_res_query is not None
                else hidden_states
            )

        xn, q, k, v = _QWEN_PRE(
            h_attn_in, self.input_layernorm,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, self.k_sconv, self.v_sconv,
            cos, sin, same1, same2, same3,
            self.H, self.KV, self.hd, eps,
        )

        if self.has_ve:
            ve = F.embedding(ids, self.ve_embed.weight).to(v.dtype).view(-1, self.KV, self.hd)
            g = (2.0 * torch.sigmoid(
                F.linear(xn[:, :self.ve_gate_dim], self.ve_gate.weight.to(xn.dtype)).float()
            )).to(v.dtype).unsqueeze(-1)
            v = v + g * ve

        attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, max_seqlen, window_size=self.window)
        hidden_states = _QWEN_OUT(hidden_states, attn_out, self.o_proj.weight)

        h_mlp_in = _BLOCK_AR(cur_blocks, hidden_states, self.mlp_res_query, eps)
        hidden_states = _QWEN_MLP(
            hidden_states, h_mlp_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, eps,
        )
        return hidden_states, nbr


class DeepQwen3KVsconvVE(nn.Module):
    def __init__(self, c=CONFIG_DEEP24_QWEN_VE):
        super().__init__()
        self.c = dict(c)
        D = int(self.c["hidden"])
        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        self.embed.weight._is_embed = True
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Qwen3KVsconvVEBlock(self.c, i) for i in range(int(self.c["layers"]))])
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False)
        self.surface_rows = None
        self.head_surface_rows = None
        self._rope_cache = {}

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        ve_std = float(self.c.get("ve_init_std", 0.02))
        out_scale = float(self.c.get("out_init_scale", 0.5))

        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()

        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                m = getattr(blk, name)
                m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            for name in ("o_proj", "down_proj"):
                m = getattr(blk, name)
                m.weight.copy_(tn(m.weight.shape) * (out_scale / math.sqrt(m.weight.shape[1])))
            blk.input_layernorm.fill_(1.0)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_norm.fill_(1.0)
            blk.k_norm.fill_(1.0)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
            blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            if blk.has_ve:
                blk.ve_embed.weight.copy_(tn(blk.ve_embed.weight.shape) * ve_std)
                blk.ve_gate.weight.zero_()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        ve_p = sum(blk.ve_embed.weight.numel() for blk in self.layers if blk.has_ve)
        return dict(total_params=total, embed_params=emb, ve_params=ve_p, lm_head_params=head, non_embed_params=total - emb - head - ve_p)

    @torch.no_grad()
    def prepare_bf16_eval(self):
        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                mod = getattr(blk, name)
                if mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.has_ve and blk.ve_embed.weight.dtype != torch.bfloat16:
                blk.ve_embed.weight.data = blk.ve_embed.weight.data.to(torch.bfloat16)
        if self.lm_head.weight.dtype != torch.bfloat16:
            self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16)
        return self

    def _get_rope(self, need_t: int, device: torch.device):
        max_t = max(int(self.c.get("seq_len", 32768)), int(need_t))
        key = (device, max_t)
        cached = self._rope_cache.get(key)
        if cached is None:
            cached = _rope_tables(max_t, int(self.c["head_dim"]), float(self.c.get("rope_theta", 1000000.0)), device)
            self._rope_cache[key] = cached
        return cached

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        emb_drop_p: float = 0.0,
        head_drop_p: float = 0.0,
    ):
        eps = float(self.c.get("eps", 1e-6))
        N = ids.numel()
        if max_seqlen <= 0 and N > 0:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        doc_start, pos_i32, same1, same2, same3 = build_doc_meta(cu_seqlens, N)
        pos_in_doc = pos_i32.long()
        cos_tbl, sin_tbl = self._get_rope(max(max_seqlen, 1), ids.device)
        cos = cos_tbl.index_select(0, pos_in_doc)
        sin = sin_tbl.index_select(0, pos_in_doc)

        if self.surface_rows is not None:
            import lexical as LEX
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        hidden_states = rms_norm(emb_raw, self.embed_norm, eps).to(torch.bfloat16)
        if self.training and emb_drop_p > 0.0:
            hidden_states = F.dropout(hidden_states, p=float(emb_drop_p), training=True)

        normed_blocks = []
        ckpt_every = int(self.c.get("checkpoint_every", 0))
        use_ckpt = torch.is_grad_enabled() and ckpt_every > 0

        for li, blk in enumerate(self.layers):
            if use_ckpt and (li % ckpt_every == 0):
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, ids, cos, sin, cu_seqlens, max_seqlen,
                    same1, same2, same3,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(
                    hidden_states, normed_blocks, ids, cos, sin, cu_seqlens, max_seqlen,
                    same1, same2, same3,
                )
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_h = rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)
        if self.training and head_drop_p > 0.0:
            out_h = F.dropout(out_h, p=float(head_drop_p), training=True)
        return out_h

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        w = self.lm_head.weight.to(h.dtype)
        raw = F.linear(h, w).float()
        return apply_logit_softcap(raw, self.c.get("logit_softcap", "none"))
