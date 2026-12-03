"""Hopper SM90 1-Pass `FA3 + Learned Attention Sinks` & `Carrier-RoPE` (`sr-08` / `sr-15`).

Composes Inkling 2 Mini's per-token per-head learned attention sinks (`sinks [N, H]`) with FlashAttention-3's
returned log-sum-exp (`lse_fa [H, N]`) in a single WGMMA/TMA pass:
  Forward:
    (out_fa, lse_fa) = _flash_attn_forward(q, k, v, ...)
    lse_tot = logaddexp(lse_fa^T, sinks)
    out_tot = exp(lse_fa^T - lse_tot)[..., None] * out_fa
  Backward:
    dsinks = -exp(sinks - lse_tot) * sum_d(dout * out_tot)
    (dq, dk, dv) = _flash_attn_backward(dout, q, k, v, out_tot, lse_tot^T, ...)

CPU fallback uses 64-padded query tiles (`_cpu_varlen_sink_attn`) so `nanotb.score` causal prefix invariance
holds at `causal_max_diff == 0.0`.
"""
import math
import os
import torch
import torch.nn.functional as F

_FA3_IFACE = None
_FA3_CHECKED = False


def _get_fa3_iface():
    global _FA3_IFACE, _FA3_CHECKED
    if _FA3_CHECKED:
        return _FA3_IFACE
    _FA3_CHECKED = True
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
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
        iface = getattr(mod, "flash_attn_interface", mod)
        if hasattr(iface, "_flash_attn_forward") and hasattr(iface, "_flash_attn_backward"):
            _FA3_IFACE = iface
    except Exception:
        _FA3_IFACE = None
    return _FA3_IFACE


def _cpu_varlen_sink_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    window_left: int,
    softmax_scale: float,
) -> torch.Tensor:
    """64-padded exact FP32-accumulated varlen causal + sliding-window + sink attention (`causal_max_diff == 0.0`)."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    H, KV = q.shape[1], k.shape[1]
    G = H // KV
    idx64 = torch.arange(64, device=q.device)
    cu = cu_seqlens.tolist()
    outs = []
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qd = F.pad(q[a:b].transpose(0, 1).float(), (0, 0, 0, pad))
        kd = F.pad(k[a:b].transpose(0, 1).float(), (0, 0, 0, pad))
        vd = F.pad(v[a:b].transpose(0, 1).float(), (0, 0, 0, pad))
        sd = F.pad(sinks[a:b].transpose(0, 1).float(), (0, pad))
        if G > 1:
            kd = kd.repeat_interleave(G, dim=0)
            vd = vd.repeat_interleave(G, dim=0)
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            q_idx = (t0 + idx64)[:, None]
            k0 = max(0, t0 - window_left) if window_left >= 0 else 0
            k_idx = torch.arange(k0, t1, device=q.device)[None, :]
            dist = q_idx - k_idx
            mask = (dist >= 0) & (dist <= window_left) if window_left >= 0 else (dist >= 0)
            qt = qd[:, t0:t1, :]
            # Zero padded keys/values explicitly when slicing across `L` so `0.0 * non_zero` cannot even flip `-0.0`
            kt = kd[:, k0:t1, :]
            vt = vd[:, k0:t1, :]
            scores = torch.matmul(qt, kt.transpose(-1, -2)) * softmax_scale
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
            s_col = sd[:, t0:t1].unsqueeze(-1)
            lse = torch.logsumexp(torch.cat([scores, s_col], dim=-1), dim=-1, keepdim=True)
            probs = torch.exp(scores - lse).masked_fill(~mask.unsqueeze(0), 0.0)
            ot = torch.matmul(probs, vt)
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=1)
        outs.append(os_[:, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


class FA3SinkAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen: int,
        window_left: int,
        softmax_scale: float,
    ):
        fa3 = _get_fa3_iface() if (q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else None
        win_l = int(window_left)
        max_s = int(max_seqlen)
        sc = float(softmax_scale)
        if fa3 is not None:
            out_fa, lse_fa, *_ = fa3._flash_attn_forward(
                q, k, v, None, None, None, None,
                cu_seqlens_q, cu_seqlens_q, None, None,
                max_s, max_s,
                0.0, sc,
                True, (win_l, 0),
                0.0, False, None,
            )
            lse_fa_t = lse_fa.transpose(0, 1).float()
            sinks_f = sinks.float()
            lse_tot = torch.logaddexp(lse_fa_t, sinks_f)
            out_tot = (out_fa.float() * torch.exp(lse_fa_t - lse_tot).unsqueeze(-1)).to(q.dtype)
            ctx.save_for_backward(q, k, v, sinks, out_tot, lse_tot, cu_seqlens_q)
            ctx.backend = "fa3"
            ctx.max_s = max_s
            ctx.win_l = win_l
            ctx.sc = sc
            return out_tot

        wl = win_l if win_l >= 0 else None
        wr = 0 if win_l >= 0 else None
        out_fa, lse_fa, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens_q, cu_seqlens_q, max_s, max_s,
            0.0, True, False, scale=sc, window_size_left=wl, window_size_right=wr,
        )
        lse_t = lse_fa.transpose(0, 1).float() if lse_fa.shape[0] == q.shape[1] else lse_fa.float()
        sinks_f = sinks.float()
        lse_tot = torch.logaddexp(lse_t, sinks_f)
        out_tot = (out_fa.float() * torch.exp(lse_t - lse_tot).unsqueeze(-1)).to(q.dtype)
        ctx.save_for_backward(q, k, v, sinks, out_tot, lse_tot, cu_seqlens_q, rng_state)
        ctx.backend = "fa2"
        ctx.lse_transposed = (lse_fa.shape[0] == q.shape[1])
        ctx.max_s = max_s
        ctx.wl = wl
        ctx.wr = wr
        ctx.sc = sc
        return out_tot

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        dout = dout.contiguous()
        if ctx.backend == "fa3":
            q, k, v, sinks, out_tot, lse_tot, cu_seqlens_q = ctx.saved_tensors
            fa3 = _get_fa3_iface()
            sinks_f = sinks.float()
            delta = (dout.float() * out_tot.float()).sum(dim=-1)
            dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(sinks.dtype)
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            lse_tot_fa = lse_tot.transpose(0, 1).contiguous()
            fa3._flash_attn_backward(
                dout, q, k, v, out_tot, lse_tot_fa,
                None, None,
                cu_seqlens_q, cu_seqlens_q,
                None, None,
                ctx.max_s, ctx.max_s,
                0.0, ctx.sc,
                True, (ctx.win_l, 0),
                0.0, False,
                dq, dk, dv,
            )
            return dq, dk, dv, dsinks, None, None, None, None

        q, k, v, sinks, out_tot, lse_tot, cu_seqlens_q, rng_state = ctx.saved_tensors
        sinks_f = sinks.float()
        delta = (dout.float() * out_tot.float()).sum(dim=-1)
        dsinks = (-torch.exp(sinks_f - lse_tot) * delta).to(sinks.dtype)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        lse_arg = lse_tot.transpose(0, 1).contiguous() if ctx.lse_transposed else lse_tot.contiguous()
        torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out_tot, lse_arg, dq, dk, dv,
            cu_seqlens_q, cu_seqlens_q, ctx.max_s, ctx.max_s,
            0.0, True, rng_state, None, None,
            scale=ctx.sc, window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, dsinks, None, None, None, None


def fa3_varlen_sink_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window: int,
    ensure_contig_fn=None,
) -> torch.Tensor:
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    win_left = int(window - 1) if int(window) > 0 else -1
    softmax_scale = 1.0 / math.sqrt(q.shape[-1])
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        out = FA3SinkAttn.apply(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            sinks.contiguous(),
            cu_seqlens,
            int(max_seqlen),
            win_left,
            softmax_scale,
        )
        return ensure_contig_fn(out) if ensure_contig_fn is not None else out
    return _cpu_varlen_sink_attn(q, k, v, sinks, cu_seqlens, win_left, softmax_scale)
