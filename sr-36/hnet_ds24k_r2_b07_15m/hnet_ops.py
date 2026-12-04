"""Strictly causal, document-boundary-isolated sequence ops for 1-stage H-Net + Inkling 2 Mini.

Provides:
1. `causal_gated_ema(x, g, same1)`:
     y[t] = (1 - g[t]) * same1[t] * y[t-1] + g[t] * x[t]
   Supports both scalar gate `g: [N]` (H-Net dechunker smoothing) and channel gate `g: [N, D]`
   (Mamba/RG-LRU-style byte encoder/decoder).
   - Pure-PyTorch chunked parallel associative scan (exact FP32, O(N) work, O(log B) depth, no
     Python loop over N — fast on CPU and CUDA, exact autograd).
   - Optional Triton 2-pass block-parallel scan on CUDA (inference_mode-safe custom autograd.Function).
2. `causal_depthwise_conv4(x, w, same1, same2, same3)`:
     y[t] = w[0]*x[t] + w[1]*same1[t]*x[t-1] + w[2]*same2[t]*x[t-2] + w[3]*same3[t]*x[t-3]
   Exact document-boundary isolation matching Inkling 2 Mini.
"""
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _scan_affine_block(a: torch.Tensor, b: torch.Tensor):
    """Exact Hillis-Steele associative scan inside each block along dim=1.

    Input:  a, b of shape [n_blk, B, D] (fp32), where y[t] = a[t] * y[t-1] + b[t].
    Output: (A_pref, B_pref) of shape [n_blk, B, D] such that
            y_local[t] = A_pref[t] * y_init + B_pref[t].
    """
    B = a.shape[1]
    A = a
    S = b
    step = 1
    while step < B:
        # Compose (A[t], S[t]) o (A[t-step], S[t-step]) = (A[t]*A[t-step], A[t]*S[t-step] + S[t])
        A_prev = A[:, :-step]
        S_prev = S[:, :-step]
        A_cur = A[:, step:]
        S_cur = S[:, step:]
        A = torch.cat([A[:, :step], A_cur * A_prev], dim=1)
        S = torch.cat([S[:, :step], A_cur * S_prev + S_cur], dim=1)
        step <<= 1
    return A, S


def _causal_affine_scan_pytorch(a: torch.Tensor, b: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Exact O(N) chunked parallel scan for y[t] = a[t] * y[t-1] + b[t], t=0..N-1.

    a: [N, D] or [N, 1] (fp32), with a[0] == 0 and a[doc_start] == 0.
    b: [N, D] (fp32).
    Returns y: [N, D] (fp32).
    """
    N, D = b.shape
    if N == 0:
        return b
    if N == 1:
        return b
    if a.shape[-1] == 1 and D > 1:
        a = a.expand(N, D)
    B = block_size
    if N <= B:
        _, y = _scan_affine_block(a.unsqueeze(0), b.unsqueeze(0))
        return y.squeeze(0)

    n_blk = (N + B - 1) // B
    pad = n_blk * B - N
    if pad > 0:
        a_pad = F.pad(a, (0, 0, 0, pad), value=0.0)
        b_pad = F.pad(b, (0, 0, 0, pad), value=0.0)
    else:
        a_pad, b_pad = a, b

    a_blk = a_pad.view(n_blk, B, D)
    b_blk = b_pad.view(n_blk, B, D)
    # Pass 1: intra-block parallel scan
    A_loc, S_loc = _scan_affine_block(a_blk, b_blk)
    # Pass 2: inter-block scan over block summaries (A_loc[:, -1], S_loc[:, -1])
    A_sum = A_loc[:, -1, :]  # [n_blk, D]
    S_sum = S_loc[:, -1, :]  # [n_blk, D]
    # Recursively scan the block summaries (n_blk is 64x smaller!)
    if n_blk <= B:
        _, carry_end = _scan_affine_block(A_sum.unsqueeze(0), S_sum.unsqueeze(0))
        carry_end = carry_end.squeeze(0)  # [n_blk, D]
    else:
        carry_end = _causal_affine_scan_pytorch(A_sum, S_sum, block_size=B)

    # carry_in[k] = carry_end[k-1] for k >= 1, 0 for k == 0
    carry_in = F.pad(carry_end[:-1], (0, 0, 1, 0), value=0.0)  # [n_blk, D]
    # Pass 3: combine
    y_blk = A_loc * carry_in.unsqueeze(1) + S_loc
    y = y_blk.reshape(n_blk * B, D)
    return y[:N] if pad > 0 else y


if _HAS_TRITON:
    @triton.jit
    def _affine_scan_fwd_blk_kernel(
        A_ptr, B_ptr, Y_ptr,
        ASum_ptr, BSum_ptr,
        N, D,
        a_stride_n, a_stride_d,
        b_stride_n, b_stride_d,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t0 = pid_t * BLOCK_T

        acc_a = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
        acc_y = tl.zeros([BLOCK_D], dtype=tl.float32)
        for i in range(BLOCK_T):
            t = t0 + i
            valid = (t < N) & mask_d
            a_val = tl.load(A_ptr + t * a_stride_n + offs_d * a_stride_d, mask=valid, other=0.0).to(tl.float32)
            b_val = tl.load(B_ptr + t * b_stride_n + offs_d * b_stride_d, mask=valid, other=0.0).to(tl.float32)
            acc_a = tl.where(t < N, acc_a * a_val, acc_a)
            acc_y = tl.where(t < N, acc_y * a_val + b_val, acc_y)
            tl.store(Y_ptr + t * b_stride_n + offs_d * b_stride_d, acc_y, mask=valid)
        tl.store(ASum_ptr + pid_t * D + offs_d, acc_a, mask=mask_d)
        tl.store(BSum_ptr + pid_t * D + offs_d, acc_y, mask=mask_d)

    @triton.jit
    def _affine_scan_fwd_apply_kernel(
        A_ptr, Y_ptr, Carry_ptr,
        N, D,
        a_stride_n, a_stride_d,
        b_stride_n, b_stride_d,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        if pid_t == 0:
            return
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t0 = pid_t * BLOCK_T
        carry = tl.load(Carry_ptr + (pid_t - 1) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        prefix_a = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
        for i in range(BLOCK_T):
            t = t0 + i
            valid = (t < N) & mask_d
            a_val = tl.load(A_ptr + t * a_stride_n + offs_d * a_stride_d, mask=valid, other=0.0).to(tl.float32)
            y_loc = tl.load(Y_ptr + t * b_stride_n + offs_d * b_stride_d, mask=valid, other=0.0).to(tl.float32)
            prefix_a = prefix_a * a_val
            y_out = y_loc + prefix_a * carry
            tl.store(Y_ptr + t * b_stride_n + offs_d * b_stride_d, y_out, mask=valid)

    @triton.jit
    def _affine_scan_bwd_blk_kernel(
        A_ptr, DY_ptr, DB_ptr,
        ASum_ptr, DSum_ptr,
        N, D,
        a_stride_n, a_stride_d,
        b_stride_n, b_stride_d,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Reverse scan inside each block for db[t] = dy[t] + a[t+1] * db[t+1]."""
        pid_t = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t0 = pid_t * BLOCK_T

        # Track product of a[t] across the block (from t0+BLOCK_T-1 down to t0) and reverse suffix sum
        acc_a = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
        acc_d = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rev in range(BLOCK_T):
            i = BLOCK_T - 1 - rev
            t = t0 + i
            valid = (t < N) & mask_d
            dy_val = tl.load(DY_ptr + t * b_stride_n + offs_d * b_stride_d, mask=valid, other=0.0).to(tl.float32)
            # Load a[t+1] to propagate acc_d from t+1 to t
            t_next = t + 1
            valid_next = (t_next < N) & mask_d
            a_next = tl.load(A_ptr + t_next * a_stride_n + offs_d * a_stride_d, mask=valid_next, other=0.0).to(tl.float32)
            # For last position in block (i == BLOCK_T - 1), no intra-block successor
            a_step = tl.where(i < BLOCK_T - 1, a_next, 0.0)
            acc_d = tl.where(t < N, dy_val + a_step * acc_d, 0.0)
            tl.store(DB_ptr + t * b_stride_n + offs_d * b_stride_d, acc_d, mask=valid)
            a_cur = tl.load(A_ptr + t * a_stride_n + offs_d * a_stride_d, mask=valid, other=1.0).to(tl.float32)
            acc_a = tl.where(t < N, acc_a * a_cur, acc_a)
        # Summary for inter-block reverse scan:
        # db_carry_out = a[t0] * db[t0] (contribution of this block to t0 - 1)
        # Wait: store acc_d (which is db_local[t0]) and acc_a (product a[t0]..a[t_end])
        # Actually, for reverse carry into block k from block k+1:
        #   db[t] = db_local[t] + (prod_{s=t+1}^{t_end} a[s]) * a[t_end+1] * db[t_end+1]
        # Let carry_in[k] = a[t0_{k+1}] * db[t0_{k+1}].
        # Then for block k: carry_out[k] = a[t0_k] * (db_local[t0_k] + prod_{s=t0_k+1}^{t_end_k} a[s] * carry_in[k])
        #                                = a[t0_k] * db_local[t0_k] + (prod_{s=t0_k}^{t_end_k} a[s]) * carry_in[k]
        t_first = t0
        a_first = tl.load(A_ptr + t_first * a_stride_n + offs_d * a_stride_d, mask=(t_first < N) & mask_d, other=0.0).to(tl.float32)
        tl.store(ASum_ptr + pid_t * D + offs_d, acc_a, mask=mask_d)
        tl.store(DSum_ptr + pid_t * D + offs_d, a_first * acc_d, mask=mask_d)

    @triton.jit
    def _affine_scan_bwd_apply_kernel(
        A_ptr, DB_ptr, Carry_ptr,
        N, D, n_blk,
        a_stride_n, a_stride_d,
        b_stride_n, b_stride_d,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        if pid_t >= n_blk - 1:
            return
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        t0 = pid_t * BLOCK_T
        # carry = a[t0_{k+1}] * db[t0_{k+1}]
        carry = tl.load(Carry_ptr + (pid_t + 1) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        suffix_a = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
        for rev in range(BLOCK_T):
            i = BLOCK_T - 1 - rev
            t = t0 + i
            valid = (t < N) & mask_d
            db_loc = tl.load(DB_ptr + t * b_stride_n + offs_d * b_stride_d, mask=valid, other=0.0).to(tl.float32)
            db_out = db_loc + suffix_a * carry
            tl.store(DB_ptr + t * b_stride_n + offs_d * b_stride_d, db_out, mask=valid)
            a_val = tl.load(A_ptr + t * a_stride_n + offs_d * a_stride_d, mask=valid, other=0.0).to(tl.float32)
            suffix_a = suffix_a * a_val


def _triton_affine_scan_fwd(a: torch.Tensor, b: torch.Tensor, block_t: int = 128) -> torch.Tensor:
    N, D = b.shape
    a_c = a.contiguous()
    b_c = b.contiguous()
    y = torch.empty((N, D), dtype=torch.float32, device=b.device)
    n_blk = (N + block_t - 1) // block_t
    a_sum = torch.empty((n_blk, D), dtype=torch.float32, device=b.device)
    b_sum = torch.empty((n_blk, D), dtype=torch.float32, device=b.device)
    block_d = 64
    grid = (n_blk, (D + block_d - 1) // block_d)
    a_sd = a_c.stride(1) if a_c.shape[1] > 1 else 0
    _affine_scan_fwd_blk_kernel[grid](
        a_c, b_c, y, a_sum, b_sum,
        N, D,
        a_c.stride(0), a_sd,
        b_c.stride(0), b_c.stride(1),
        BLOCK_T=block_t, BLOCK_D=block_d,
    )
    if n_blk > 1:
        carry = _causal_affine_scan_pytorch(a_sum, b_sum, block_size=64)
        _affine_scan_fwd_apply_kernel[grid](
            a_c, y, carry,
            N, D,
            a_c.stride(0), a_sd,
            b_c.stride(0), b_c.stride(1),
            BLOCK_T=block_t, BLOCK_D=block_d,
        )
    return y


def _triton_affine_scan_bwd(a: torch.Tensor, dy: torch.Tensor, block_t: int = 128) -> torch.Tensor:
    N, D = dy.shape
    a_c = a.contiguous()
    dy_c = dy.contiguous()
    db = torch.empty((N, D), dtype=torch.float32, device=dy.device)
    n_blk = (N + block_t - 1) // block_t
    a_sum = torch.empty((n_blk, D), dtype=torch.float32, device=dy.device)
    d_sum = torch.empty((n_blk, D), dtype=torch.float32, device=dy.device)
    block_d = 64
    grid = (n_blk, (D + block_d - 1) // block_d)
    a_sd = a_c.stride(1) if a_c.shape[1] > 1 else 0
    _affine_scan_bwd_blk_kernel[grid](
        a_c, dy_c, db, a_sum, d_sum,
        N, D,
        a_c.stride(0), a_sd,
        dy_c.stride(0), dy_c.stride(1),
        BLOCK_T=block_t, BLOCK_D=block_d,
    )
    if n_blk > 1:
        # Reverse scan on block summaries: carry[k] = d_sum[k] + a_sum[k] * carry[k+1]
        a_rev = torch.flip(a_sum, dims=[0])
        d_rev = torch.flip(d_sum, dims=[0])
        carry_rev = _causal_affine_scan_pytorch(a_rev, d_rev, block_size=64)
        carry = torch.flip(carry_rev, dims=[0]).contiguous()
        _affine_scan_bwd_apply_kernel[grid](
            a_c, db, carry,
            N, D, n_blk,
            a_c.stride(0), a_sd,
            dy_c.stride(0), dy_c.stride(1),
            BLOCK_T=block_t, BLOCK_D=block_d,
        )
    return db


class _CausalAffineScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor):
        a_f = a.float()
        b_f = b.float()
        if _HAS_TRITON and b_f.is_cuda and b_f.shape[0] >= 128:
            y = _triton_affine_scan_fwd(a_f, b_f)
        else:
            y = _causal_affine_scan_pytorch(a_f, b_f)
        if not torch.is_inference_mode_enabled():
            ctx.save_for_backward(a_f, y)
            ctx.a_scalar = (a_f.shape[1] == 1)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a_f, y = ctx.saved_tensors
        dy_f = dy.float()
        if _HAS_TRITON and dy_f.is_cuda and dy_f.shape[0] >= 128:
            db = _triton_affine_scan_bwd(a_f, dy_f)
        else:
            # Reverse scan: db[t] = dy[t] + a[t+1] * db[t+1]
            # Let a_next[t] = a[t+1] for t < N-1, 0 at N-1
            a_next = F.pad(a_f[1:], (0, 0, 0, 1), value=0.0)
            db_rev = _causal_affine_scan_pytorch(torch.flip(a_next, [0]), torch.flip(dy_f, [0]))
            db = torch.flip(db_rev, [0])
        # da[t] = db[t] * y[t-1] (0 at t=0)
        y_prev = F.pad(y[:-1], (0, 0, 1, 0), value=0.0)
        da = db * y_prev
        if ctx.a_scalar:
            da = da.sum(dim=1, keepdim=True)
        return da, db


def causal_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Strictly causal linear recurrence y[t] = a[t] * y[t-1] + b[t] in fp32."""
    if a.ndim == 1:
        a = a.unsqueeze(1)
    return _CausalAffineScanFn.apply(a.float(), b.float())


def causal_gated_ema(x: torch.Tensor, g: torch.Tensor, same1: torch.Tensor) -> torch.Tensor:
    """Strictly causal document-isolated gated EMA:
        y[t] = (1 - g[t]) * same1[t] * y[t-1] + g[t] * x[t]

    Args:
        x: [N, D] values (any float dtype)
        g: [N] or [N, 1] or [N, D] update gates in [0, 1]
        same1: [N, 1] or [N] float/bool indicator (0.0 at doc_start, 1.0 elsewhere)
    Returns:
        y: [N, D] in fp32
    """
    if g.ndim == 1:
        g = g.unsqueeze(1)
    if same1.ndim == 1:
        same1 = same1.unsqueeze(1)
    g_f = g.float()
    s1 = same1.float()
    a = (1.0 - g_f) * s1
    b = g_f * x.float()
    return _CausalAffineScanFn.apply(a, b)


def causal_depthwise_conv4(
    x: torch.Tensor,
    w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Strictly causal document-isolated depthwise conv1d (kernel size 4).

    Args:
        x: [N, D]
        w: [4, D] (w[0] = lag 0, w[1] = lag 1, w[2] = lag 2, w[3] = lag 3)
        same1, same2, same3: [N, 1] float masks
    Returns:
        y: [N, D] same dtype as x
    """
    N, D = x.shape
    dt = x.dtype
    xf = x.float()
    wf = w.float()
    y = xf * wf[0]
    if N > 1:
        x1 = F.pad(xf[:-1], (0, 0, 1, 0)) * same1.float()
        y = y + x1 * wf[1]
    if N > 2:
        x2 = F.pad(xf[:-2], (0, 0, 2, 0)) * same2.float()
        y = y + x2 * wf[2]
    if N > 3:
        x3 = F.pad(xf[:-3], (0, 0, 3, 0)) * same3.float()
        y = y + x3 * wf[3]
    return y.to(dt)


def build_hnet_same_masks(cu_seqlens: torch.Tensor, n_tokens: int):
    """Build full-length [N, 1] float same-document lag-{1,2,3} masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    if n_tokens > 1:
        same1 = F.pad((seg[1:] == seg[:-1]).float(), (1, 0), value=0.0).unsqueeze(-1)
    else:
        same1 = idx.new_zeros((n_tokens, 1), dtype=torch.float32)
    if n_tokens > 2:
        same2 = F.pad((seg[2:] == seg[:-2]).float(), (2, 0), value=0.0).unsqueeze(-1)
    else:
        same2 = idx.new_zeros((n_tokens, 1), dtype=torch.float32)
    if n_tokens > 3:
        same3 = F.pad((seg[3:] == seg[:-3]).float(), (3, 0), value=0.0).unsqueeze(-1)
    else:
        same3 = idx.new_zeros((n_tokens, 1), dtype=torch.float32)
    return same1, same2, same3
