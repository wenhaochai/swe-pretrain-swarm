"""Fused Triton + CPU Block-Parallel Causal Linear Recurrence Scan for H-Net.

Computes exact causal recurrence:
    y[t] = a[t] * y[t - 1] + b[t],   y[-1] = 0
for t = 0 .. N-1, with exact document-boundary reset wherever a[t] == 0.

Supports:
  - b: [N, C] (fp32 or bf16)
  - a: [N, C] or [N, 1] (broadcasted across C), values in [0, 1]
  - CUDA path: 3-pass block-register Triton kernel (exact FP32 accumulation, 64-bit offsets)
  - CPU path: exact block-parallel Hillis-Steele associative scan (zero Python loop over N)
  - Exact analytic reverse-time backward scan for both `da` and `db`
  - 100% `torch.inference_mode()`-safe
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _cpu_scan_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    N, C = b.shape
    a_f = a.float()
    if a_f.shape[-1] == 1 and C > 1:
        a_f = a_f.expand(N, C)
    b_f = b.float()
    if N <= 1:
        return b_f.clone()

    B = 64
    if N <= B:
        ca, cb = a_f, b_f
        d = 1
        while d < N:
            nb = cb.clone()
            na = ca.clone()
            nb[d:] = cb[d:] + ca[d:] * cb[:-d]
            na[d:] = ca[d:] * ca[:-d]
            ca, cb = na, nb
            d <<= 1
        return cb

    pad = (-N) % B
    if pad > 0:
        ap = F.pad(a_f, (0, 0, 0, pad), value=0.0)
        bp = F.pad(b_f, (0, 0, 0, pad), value=0.0)
    else:
        ap, bp = a_f, b_f
    K = ap.shape[0] // B
    ca = ap.view(K, B, C)
    cb = bp.view(K, B, C)

    d = 1
    while d < B:
        nb = cb.clone()
        na = ca.clone()
        nb[:, d:, :] = cb[:, d:, :] + ca[:, d:, :] * cb[:, :-d, :]
        na[:, d:, :] = ca[:, d:, :] * ca[:, :-d, :]
        ca, cb = na, nb
        d <<= 1

    sa = ca[:, -1, :]
    sb = cb[:, -1, :]
    d = 1
    while d < K:
        nsb = sb.clone()
        nsa = sa.clone()
        nsb[d:] = sb[d:] + sa[d:] * sb[:-d]
        nsa[d:] = sa[d:] * sa[:-d]
        sa, sb = nsa, nsb
        d <<= 1

    carry = F.pad(sb[:-1], (0, 0, 1, 0))
    y = (cb + ca * carry.unsqueeze(1)).reshape(K * B, C)
    return y[:N] if pad > 0 else y


def _cpu_scan_bwd(a: torch.Tensor, y: torch.Tensor, dy: torch.Tensor, a_is_bcast: bool):
    N, C = dy.shape
    a_f = a.float()
    if a_is_bcast and C > 1:
        a_f = a_f.expand(N, C)
    dy_f = dy.float()
    if N > 1:
        a_next = F.pad(a_f[1:], (0, 0, 0, 1), value=0.0)
        g = torch.flip(_cpu_scan_fwd(torch.flip(a_next, (0,)), torch.flip(dy_f, (0,))), (0,))
        y_prev = F.pad(y[:-1].float(), (0, 0, 1, 0), value=0.0)
    else:
        g = dy_f.clone()
        y_prev = torch.zeros_like(y, dtype=torch.float32)

    db = g
    da_full = g * y_prev
    da = da_full.sum(dim=-1, keepdim=True) if a_is_bcast else da_full
    return da, db


if _HAS_TRITON:
    @triton.jit
    def _scan_fwd_pass1(
        A, B, Y, BLK_A, BLK_Y,
        N, C,
        san, sac, sbn, sbc, syn, syc, sba_k, sba_c,
        A_BCAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m_c = offs_c < C
        t0 = pid_k * BLOCK_T

        y = tl.zeros([BLOCK_C], dtype=tl.float32)
        aa = tl.full([BLOCK_C], 1.0, dtype=tl.float32)

        for i in range(BLOCK_T):
            row = t0 + i
            in_b = row < N
            m = m_c & in_b
            if A_BCAST:
                a_val = tl.load(A + row * san, mask=in_b, other=0.0).to(tl.float32)
                a_vec = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a_val
            else:
                a_vec = tl.load(A + row * san + offs_c * sac, mask=m, other=0.0).to(tl.float32)
            b_vec = tl.load(B + row * sbn + offs_c * sbc, mask=m, other=0.0).to(tl.float32)
            y = tl.where(in_b, a_vec * y + b_vec, y)
            aa = tl.where(in_b, a_vec * aa, aa)
            tl.store(Y + row * syn + offs_c * syc, y, mask=m)

        tl.store(BLK_A + pid_k * sba_k + offs_c * sba_c, aa, mask=m_c)
        tl.store(BLK_Y + pid_k * sba_k + offs_c * sba_c, y, mask=m_c)

    @triton.jit
    def _scan_fwd_pass3(
        A, Y, CARRY,
        N, C,
        san, sac, syn, syc, sc_k, sc_c,
        A_BCAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        if pid_k == 0:
            return
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m_c = offs_c < C
        t0 = pid_k * BLOCK_T
        c_prev = tl.load(CARRY + pid_k * sc_k + offs_c * sc_c, mask=m_c, other=0.0).to(tl.float32)

        for i in range(BLOCK_T):
            row = t0 + i
            in_b = row < N
            m = m_c & in_b
            if A_BCAST:
                a_val = tl.load(A + row * san, mask=in_b, other=0.0).to(tl.float32)
                a_vec = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a_val
            else:
                a_vec = tl.load(A + row * san + offs_c * sac, mask=m, other=0.0).to(tl.float32)
            c_prev = a_vec * c_prev
            y_cur = tl.load(Y + row * syn + offs_c * syc, mask=m, other=0.0).to(tl.float32)
            tl.store(Y + row * syn + offs_c * syc, y_cur + c_prev, mask=m)

    @triton.jit
    def _scan_bwd_pass1(
        A, DY, G, BLK_A, BLK_G,
        N, C,
        san, sac, sdyn, sdyc, sgn, sgc, sba_k, sba_c,
        A_BCAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m_c = offs_c < C
        t0 = pid_k * BLOCK_T

        g = tl.zeros([BLOCK_C], dtype=tl.float32)
        aa = tl.full([BLOCK_C], 1.0, dtype=tl.float32)

        for rev_i in range(BLOCK_T):
            row = t0 + (BLOCK_T - 1 - rev_i)
            in_b = row < N
            m = m_c & in_b
            next_row = row + 1
            has_next = next_row < N
            if A_BCAST:
                a_val = tl.load(A + next_row * san, mask=has_next, other=0.0).to(tl.float32)
                a_next = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a_val
            else:
                a_next = tl.load(A + next_row * san + offs_c * sac, mask=m_c & has_next, other=0.0).to(tl.float32)
            dy_vec = tl.load(DY + row * sdyn + offs_c * sdyc, mask=m, other=0.0).to(tl.float32)
            g = tl.where(in_b, a_next * g + dy_vec, g)
            if A_BCAST:
                a_self_val = tl.load(A + row * san, mask=in_b, other=1.0).to(tl.float32)
                a_self = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a_self_val
            else:
                a_self = tl.load(A + row * san + offs_c * sac, mask=m, other=1.0).to(tl.float32)
            aa = tl.where(in_b, a_self * aa, aa)
            tl.store(G + row * sgn + offs_c * sgc, g, mask=m)

        in_t0 = t0 < N
        if A_BCAST:
            a0_val = tl.load(A + t0 * san, mask=in_t0, other=0.0).to(tl.float32)
            a0 = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a0_val
        else:
            a0 = tl.load(A + t0 * san + offs_c * sac, mask=m_c & in_t0, other=0.0).to(tl.float32)
        tl.store(BLK_A + pid_k * sba_k + offs_c * sba_c, aa, mask=m_c)
        tl.store(BLK_G + pid_k * sba_k + offs_c * sba_c, a0 * g, mask=m_c)

    @triton.jit
    def _scan_bwd_pass3(
        A, G, CARRY,
        N, C, K,
        san, sac, sgn, sgc, sc_k, sc_c,
        A_BCAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        if pid_k >= K - 1:
            return
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        m_c = offs_c < C
        t0 = pid_k * BLOCK_T
        c_next = tl.load(CARRY + pid_k * sc_k + offs_c * sc_c, mask=m_c, other=0.0).to(tl.float32)

        for rev_i in range(BLOCK_T):
            row = t0 + (BLOCK_T - 1 - rev_i)
            in_b = row < N
            m = m_c & in_b
            g_cur = tl.load(G + row * sgn + offs_c * sgc, mask=m, other=0.0).to(tl.float32)
            tl.store(G + row * sgn + offs_c * sgc, g_cur + c_next, mask=m)
            if A_BCAST:
                a_val = tl.load(A + row * san, mask=in_b, other=0.0).to(tl.float32)
                a_self = tl.full([BLOCK_C], 0.0, dtype=tl.float32) + a_val
            else:
                a_self = tl.load(A + row * san + offs_c * sac, mask=m, other=0.0).to(tl.float32)
            c_next = a_self * c_next


def _triton_scan_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    N, C = b.shape
    a_c = a.contiguous()
    b_c = b.contiguous()
    a_bcast = (a_c.shape[-1] == 1)
    BLOCK_T = 128
    BLOCK_C = 64
    K = (N + BLOCK_T - 1) // BLOCK_T
    Y = torch.empty((N, C), dtype=torch.float32, device=b.device)
    BLK_A = torch.empty((K, C), dtype=torch.float32, device=b.device)
    BLK_Y = torch.empty((K, C), dtype=torch.float32, device=b.device)

    grid = (K, (C + BLOCK_C - 1) // BLOCK_C)
    _scan_fwd_pass1[grid](
        a_c, b_c, Y, BLK_A, BLK_Y,
        N, C,
        a_c.stride(0), a_c.stride(1),
        b_c.stride(0), b_c.stride(1),
        Y.stride(0), Y.stride(1),
        BLK_A.stride(0), BLK_A.stride(1),
        A_BCAST=a_bcast, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
    )
    if K > 1:
        sb = _cpu_scan_fwd(BLK_A, BLK_Y)
        carry = F.pad(sb[:-1], (0, 0, 1, 0)).contiguous()
        _scan_fwd_pass3[grid](
            a_c, Y, carry,
            N, C,
            a_c.stride(0), a_c.stride(1),
            Y.stride(0), Y.stride(1),
            carry.stride(0), carry.stride(1),
            A_BCAST=a_bcast, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
        )
    return Y


def _triton_scan_bwd(a: torch.Tensor, y: torch.Tensor, dy: torch.Tensor, a_bcast: bool):
    N, C = dy.shape
    a_c = a.contiguous()
    dy_c = dy.contiguous()
    BLOCK_T = 128
    BLOCK_C = 64
    K = (N + BLOCK_T - 1) // BLOCK_T
    G = torch.empty((N, C), dtype=torch.float32, device=dy.device)
    BLK_A = torch.empty((K, C), dtype=torch.float32, device=dy.device)
    BLK_G = torch.empty((K, C), dtype=torch.float32, device=dy.device)

    grid = (K, (C + BLOCK_C - 1) // BLOCK_C)
    _scan_bwd_pass1[grid](
        a_c, dy_c, G, BLK_A, BLK_G,
        N, C,
        a_c.stride(0), a_c.stride(1),
        dy_c.stride(0), dy_c.stride(1),
        G.stride(0), G.stride(1),
        BLK_A.stride(0), BLK_A.stride(1),
        A_BCAST=a_bcast, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
    )
    if K > 1:
        rev_s = _cpu_scan_fwd(torch.flip(BLK_A, (0,)), torch.flip(BLK_G, (0,)))
        exiting_left = torch.flip(rev_s, (0,))
        carry = F.pad(exiting_left[1:], (0, 0, 0, 1)).contiguous()
        _scan_bwd_pass3[grid](
            a_c, G, carry,
            N, C, K,
            a_c.stride(0), a_c.stride(1),
            G.stride(0), G.stride(1),
            carry.stride(0), carry.stride(1),
            A_BCAST=a_bcast, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C,
        )

    y_prev = F.pad(y[:-1].float(), (0, 0, 1, 0), value=0.0) if N > 1 else torch.zeros_like(y, dtype=torch.float32)
    da_full = G * y_prev
    da = da_full.sum(dim=-1, keepdim=True) if a_bcast else da_full
    return da, G


class _CausalLinearScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor):
        use_triton = _HAS_TRITON and (
            b.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1"
        )
        if use_triton:
            y = _triton_scan_fwd(a, b)
        else:
            y = _cpu_scan_fwd(a, b)
        ctx.save_for_backward(a, y)
        ctx.a_bcast = (a.shape[-1] == 1)
        ctx.use_triton = use_triton
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a, y = ctx.saved_tensors
        if ctx.use_triton:
            da, db = _triton_scan_bwd(a, y, dy, ctx.a_bcast)
        else:
            da, db = _cpu_scan_bwd(a, y, dy, ctx.a_bcast)
        return da.to(a.dtype), db.to(dy.dtype)


def causal_linear_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Differentiable causal linear recurrence y[t] = a[t] * y[t-1] + b[t] in FP32."""
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        use_triton = _HAS_TRITON and (
            b.is_cuda or os.environ.get("TRITON_INTERPRET", "0") == "1"
        )
        return _triton_scan_fwd(a, b) if use_triton else _cpu_scan_fwd(a, b)
    return _CausalLinearScanFn.apply(a, b)
