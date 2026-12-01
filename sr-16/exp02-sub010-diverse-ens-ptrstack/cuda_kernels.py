"""Hopper SM90 Gen-10 396-CTA 100%-SMEM Branchless Vector-Max Pure-BF16 Online-Softmax HomoConj-CE (`nanotb-16/exp10`).

Gen-10 Upgrades over Gen-9:
  1. Preserves Gen-8/9's guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax (8x SFU ILP), zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor` (58.7 MB).
  2. Fuses Transducer Escape/Gutter `HomoConj-CE` (`conj_targets`, `beta_conj`) with ZERO extra SMEM, ZERO extra
     barriers, and ZERO extra warp branches (`conj_i = -1` when disabled -> 0 overhead in Stage 3).
  3. Supports `compute_wgrad=False` and `alloc_wgrad=False` so zero-sync fixed-budget `topk` Detached-Head
     `<tool_call>` `TF-MTP-{2,3}` shares the exact same 396-CTA SMEM CE kernel with 0 `wgrad` GEMM / 0 extra HBM.
"""
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
_CE_KERNEL_CACHE = {}

_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE = r"""
#include <cuda_bf16.h>

#define int64_t long long

struct __align__(16) U4BF16 {
    uint4 v;
};

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses
) {
    constexpr int VEC_WIDTH = 8;
    constexpr int STRIDE = BLOCK_SIZE * VEC_WIDTH;
    constexpr int NUM_FULL_LOADS = VOCAB_SIZE / STRIDE;
    constexpr int NUM_LOADS = CEIL_DIV(VOCAB_SIZE, STRIDE);
    static_assert(VOCAB_SIZE % VEC_WIDTH == 0);
    static_assert(SMEM_ELEMS % STRIDE == 0);

    const int64_t row = (int64_t)blockIdx.x;
    const float w_i = weights[row];
    const float ta_i = ta_mask[row];
    const int64_t target64 = targets[row];
    const bool valid_tgt = (target64 >= 0 && target64 < VOCAB_SIZE);
    const int tgt_i = valid_tgt ? (int)target64 : -1;
    const int64_t conj64 = conj_targets[row];
    const float b_raw = *beta_conj_ptr;
    const bool has_conj = (b_raw > 0.0f && conj64 >= 0 && conj64 < VOCAB_SIZE && (int)conj64 != tgt_i);
    const int conj_i = has_conj ? (int)conj64 : -1;
    const float b_eff = has_conj ? b_raw : 0.0f;
    const int64_t row_offset = row * (int64_t)VOCAB_SIZE;
    __nv_bfloat16* row_ptr = logits_and_grad + row_offset;

    // Fast exit on zero-weight / invalid-target rows: never read HBM logits!
    if ((w_i == 0.0f && ta_i == 0.0f) || !valid_tgt) {
        if (threadIdx.x == 0) {
            w_losses[row] = 0.0f;
            ta_losses[row] = 0.0f;
        }
        U4BF16 zeros;
        zeros.v = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 8
        for (int i = 0; i < NUM_LOADS; i++) {
            int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
            if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = zeros;
            }
        }
        return;
    }

    // Overflow guard only if VOCAB_SIZE > SMEM_ELEMS (never taken at V=32,768)
    float z_t_overflow = 0.0f;
    float z_c_overflow = 0.0f;
    if (threadIdx.x == 0) {
        if (tgt_i >= SMEM_ELEMS) {
            z_t_overflow = __bfloat162float(row_ptr[tgt_i]);
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            z_c_overflow = __bfloat162float(row_ptr[conj_i]);
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax (8x SFU ILP)
    float m = -1e30f;
    float d = 0.0f;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            if (idx < SMEM_ELEMS) {
                *reinterpret_cast<U4BF16*>(&smem[idx]) = u;
            }
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            float mv = fmaxf(
                fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))
            );
            float m_new = fmaxf(m, mv);
            d = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
            d += (__expf(f0.x - m_new) + __expf(f0.y - m_new))
               + (__expf(f1.x - m_new) + __expf(f1.y - m_new))
               + (__expf(f2.x - m_new) + __expf(f2.y - m_new))
               + (__expf(f3.x - m_new) + __expf(f3.y - m_new));
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
        float s1 = (d_o == 0.0f) ? 0.0f : (d_o * __expf(m_o - m_new));
        d = s0 + s1;
        m = m_new;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            block_d += dw * __expf(warp_m[w] - block_m);
        }
    }
    const float lse = block_m + __logf(block_d);

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float tgt_sub = scale * (1.0f - b_eff);
    const float conj_sub = scale * b_eff;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = (idx < SMEM_ELEMS)
                ? *reinterpret_cast<const U4BF16*>(&smem[idx])
                : *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            U4BF16 out_u;
            __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f2 = __bfloat1622float2(b2[k]);
                int c0 = idx + 2 * k;
                float g0 = scale * __expf(f2.x - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = scale * __expf(f2.y - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                out_b2[k] = __floats2bfloat162_rn(g0, g1);
            }
            *reinterpret_cast<U4BF16*>(&row_ptr[idx]) = out_u;
        }
    }
}
"""


def _ensure_cuda_include_dirs():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nv_rt = os.path.join(sp, "nvidia", "cuda_runtime")
    if (not os.environ.get("CUDA_HOME") or not os.path.isdir(os.environ.get("CUDA_HOME", ""))) and os.path.isdir(nv_rt):
        os.environ["CUDA_HOME"] = nv_rt
        try:
            import torch.utils.cpp_extension as _cext
            _cext.CUDA_HOME = nv_rt
        except Exception:
            pass
    inc = [p for p in (os.path.join(nv_rt, "include"), "/usr/local/cuda/include") if os.path.isdir(p)]
    return inc or ["/usr/local/cuda/include"]


_cuda_include_dirs = _ensure_cuda_include_dirs


def _probe_bf16_mm_fp32_out(device: torch.device):
    use_mm = False
    use_addmm = False
    try:
        _a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
        _b = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
        _o = torch.empty((16, 16), dtype=torch.float32, device=device)
        torch.mm(_a.t(), _b, out=_o, out_dtype=torch.float32)
        use_mm = True
        try:
            torch.addmm(_o, _a.t(), _b, out=_o)
            use_addmm = True
        except Exception:
            use_addmm = False
    except Exception:
        use_mm = False
    return use_mm, use_addmm


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, vocab_size)
    if key in _CE_KERNEL_CACHE:
        return _CE_KERNEL_CACHE[key]

    try:
        inc_dirs = _ensure_cuda_include_dirs()
        stride = CE_BLOCK_SIZE * CE_VEC_WIDTH  # 2048
        max_smem_elems = 98304 if major >= 9 else 49152
        if vocab_size <= max_smem_elems and vocab_size % stride == 0:
            smem_elems = vocab_size
        else:
            smem_elems = min(max_smem_elems, (vocab_size // stride) * stride)
        min_blocks = 3 if (major >= 9 and smem_elems <= 32768) else 2
        decls = (
            f"constexpr int VOCAB_SIZE = {vocab_size};\n"
            f"constexpr int BLOCK_SIZE = {CE_BLOCK_SIZE};\n"
            f"constexpr int SMEM_ELEMS = {smem_elems};\n"
            f"constexpr int MIN_BLOCKS = {min_blocks};\n"
        )
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            decls + _DENSE_CE_ONLINE_BF16_INPLACE_SOURCE,
            "dense_ce_online_bf16_inplace_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        if smem_elems > 0:
            kern.set_shared_memory_config(smem_elems * 2)
        _CE_KERNEL_CACHE[key] = (kern, smem_elems)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] SM90 BF16 SMEM CE kernel compile fallback: {exc}", flush=True)
        _CE_KERNEL_CACHE[key] = None
    return _CE_KERNEL_CACHE[key]


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM HomoConj-CE + Sharded lm_head."""

    def __init__(
        self, chunk: int, vocab: int, hidden: int, device: torch.device,
        world: int = 1, alloc_wgrad: bool = True,
    ):
        self.chunk = int(chunk)
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.device = device
        self.world = max(1, int(world))
        self.head_per_rank = (self.vocab + self.world - 1) // self.world
        self.vocab_pad = self.head_per_rank * self.world
        act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.buf_bf16 = torch.empty((chunk, vocab), dtype=act_dt, device=device)
        self.w_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.ta_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
        self.use_mm_fp32_out = False
        self.use_addmm_fp32_out = False
        if alloc_wgrad:
            try:
                _a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _b = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
                _o = torch.empty((16, 16), dtype=torch.float32, device=device)
                torch.mm(_a.t(), _b, out=_o, out_dtype=torch.float32)
                self.use_mm_fp32_out = True
                try:
                    torch.addmm(_o, _a.t(), _b, out=_o)
                    self.use_addmm_fp32_out = True
                except Exception:
                    self.use_addmm_fp32_out = False
            except Exception:
                self.use_mm_fp32_out = False
            if self.use_mm_fp32_out and not self.use_addmm_fp32_out:
                self.gW_chunk = torch.empty((vocab, hidden), dtype=torch.float32, device=device)
            elif not self.use_mm_fp32_out:
                self.gW_chunk = torch.empty((vocab, hidden), dtype=torch.bfloat16, device=device)
            else:
                self.gW_chunk = None
        else:
            self.gW_chunk = None


class FusedDenseBF16CE(torch.autograd.Function):
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`.

    Overlaps `lm_head` FP32 `reduce_scatter_tensor` (58.7 MB ring traffic vs 117.4 MB `all_reduce`) 100%
    with the entire 12-layer GAU trunk backward! Also supports `compute_wgrad=False` for detached-head TF-MTP.
    """

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        kern_info = get_dense_bf16_ce_kernel(V) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        W_t = W_bf16.t()
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]

            torch.mm(hc, W_t, out=buf_c)
            if kern_info is not None:
                kern, smem_elems = kern_info
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        tgt[i:i + m],
                        ct_c,
                        w[i:i + m],
                        a_mask[i:i + m],
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        wl_c,
                        tl_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                lf = buf_c.float()
                logp = F.log_softmax(lf, dim=-1)
                nll_t = F.nll_loss(logp, tc, reduction="none")
                g_f = logp.exp()
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_eff = nll_t
                    g_f.scatter_add_(1, tc[:, None], torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32))
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                g_f.mul_((wc * inv_w)[:, None])
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0:
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad:
            if ws.vocab_pad > V:
                ws.gW_fp32_pad[V:].zero_()

            if head_works_list is not None and dist.is_initialized() and dist.get_world_size() > 1:
                if g_head_sh is not None and dist.get_backend() != "gloo":
                    head_works_list.append(
                        dist.reduce_scatter_tensor(g_head_sh, ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
                else:
                    head_works_list.append(
                        dist.all_reduce(ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
            elif g_head_sh is not None:
                g_head_sh.copy_(ws.gW_fp32_pad[:g_head_sh.shape[0]])

        if args_stats_out is not None:
            args_stats_out[0] = a_nll.detach()
            args_stats_out[1] = a_mask.sum().detach()
        ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE."""
    if get_dense_bf16_ce_kernel(vocab) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for beta_conj in (0.0, 0.10):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        logp2 = F.log_softmax(logits2, dim=-1)
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
            return False
    return True


# ==============================================================================
# Dual-Surface Transduced Pointer Scanner + Fused Shared-Head MoS-2 + Pointer-4 CE
# ==============================================================================

_PTR_KERNEL_CACHE = {}
_MOS_CE_KERNEL_CACHE = {}

_DUAL_SURFACE_BUILD_SOURCE = r"""
extern "C" __global__ void dual_surface_build_chains_kernel(
    const long long* __restrict__ ids,
    const int* __restrict__ cu,
    const int* __restrict__ canon_id,
    const unsigned char* __restrict__ dfa_next,
    int* __restrict__ can_buf,
    int* __restrict__ prev_raw2,
    int* __restrict__ prev_can2,
    int* __restrict__ prev_can1,
    int* __restrict__ entry_raw2,
    int* __restrict__ entry_can2,
    int* __restrict__ entry_can1,
    int* __restrict__ seg_lo_out,
    unsigned char* __restrict__ state_after,
    int num_segs,
    int vocab_size
) {
    int seg = (int)blockIdx.x;
    if (seg >= num_segs) return;
    int lo = cu[seg];
    int hi = cu[seg + 1];
    int L = hi - lo;
    if (L <= 0) return;

    __shared__ int head_raw2[4096];
    __shared__ int head_can2[4096];
    __shared__ int head_can1[2048];

    int tid = (int)threadIdx.x;
    for (int i = tid; i < 4096; i += (int)blockDim.x) {
        head_raw2[i] = -1;
        head_can2[i] = -1;
    }
    for (int i = tid; i < 2048; i += (int)blockDim.x) {
        head_can1[i] = -1;
    }
    for (int j = tid; j < L; j += (int)blockDim.x) {
        int tok = (int)ids[lo + j];
        if (tok < 0 || tok >= vocab_size) tok = 0;
        can_buf[lo + j] = canon_id[tok];
        seg_lo_out[lo + j] = lo;
    }
    __syncthreads();

    if (tid == 0) {
        unsigned char st = 0;
        for (int j = 0; j < L; ++j) {
            int idx = lo + j;
            int r_cur = (int)ids[idx];
            if (r_cur < 0 || r_cur >= vocab_size) r_cur = 0;
            int c_cur = can_buf[idx];
            st = dfa_next[r_cur * 16 + (int)st];
            state_after[idx] = st;

            int h1 = ((unsigned int)c_cur * 2654435761u) & 2047u;
            entry_can1[idx] = head_can1[h1];

            unsigned int hr = 0u, hc = 0u;
            if (j >= 1) {
                int r_prev = (int)ids[idx - 1];
                if (r_prev < 0 || r_prev >= vocab_size) r_prev = 0;
                int c_prev = can_buf[idx - 1];
                hr = (((unsigned int)r_prev * 2654435761u) ^ ((unsigned int)r_cur * 2246822519u)) & 4095u;
                hc = (((unsigned int)c_prev * 2654435761u) ^ ((unsigned int)c_cur * 2246822519u)) & 4095u;
                entry_raw2[idx] = head_raw2[hr];
                entry_can2[idx] = head_can2[hc];
            } else {
                entry_raw2[idx] = -1;
                entry_can2[idx] = -1;
            }

            // Insert idx AFTER querying entry_*[idx] so any future idx' >= idx + 1 sees p <= idx' - 1 (p + 1 <= idx'!)
            prev_can1[idx] = head_can1[h1];
            head_can1[h1] = idx;
            if (j >= 1) {
                prev_raw2[idx] = head_raw2[hr];
                head_raw2[hr] = idx;
                prev_can2[idx] = head_can2[hc];
                head_can2[hc] = idx;
            } else {
                prev_raw2[idx] = -1;
                prev_can2[idx] = -1;
            }
        }
    }
}
"""

_DUAL_SURFACE_QUERY_SOURCE = r"""
__device__ __forceinline__ void upsert_cand4(
    int cand_tok,
    int rl,
    int cl,
    int dist,
    int c_id[4],
    int c_rl[4],
    int c_cl[4],
    int c_cnt[4],
    int c_dist[4],
    int vocab_size
) {
    if (cand_tok < 0 || cand_tok >= vocab_size) return;
    int score = (rl > cl ? rl : cl);
    for (int s = 0; s < 4; ++s) {
        if (c_id[s] == cand_tok) {
            c_cnt[s] += 1;
            if (rl > c_rl[s]) c_rl[s] = rl;
            if (cl > c_cl[s]) c_cl[s] = cl;
            if (dist < c_dist[s]) c_dist[s] = dist;
            return;
        }
    }
    for (int s = 0; s < 4; ++s) {
        if (c_id[s] < 0) {
            c_id[s] = cand_tok;
            c_rl[s] = rl;
            c_cl[s] = cl;
            c_cnt[s] = 1;
            c_dist[s] = dist;
            return;
        }
    }
    int worst_s = 0;
    int worst_sc = (c_rl[0] > c_cl[0] ? c_rl[0] : c_cl[0]);
    for (int s = 1; s < 4; ++s) {
        int sc_s = (c_rl[s] > c_cl[s] ? c_rl[s] : c_cl[s]);
        if (sc_s < worst_sc || (sc_s == worst_sc && c_dist[s] > c_dist[worst_s])) {
            worst_sc = sc_s;
            worst_s = s;
        }
    }
    if (score > worst_sc || (score == worst_sc && dist < c_dist[worst_s])) {
        c_id[worst_s] = cand_tok;
        c_rl[worst_s] = rl;
        c_cl[worst_s] = cl;
        c_cnt[worst_s] = 1;
        c_dist[worst_s] = dist;
    }
}

extern "C" __global__ void dual_surface_query_top4_kernel(
    const long long* __restrict__ ids,
    const int* __restrict__ can_buf,
    const int* __restrict__ prev_raw2,
    const int* __restrict__ prev_can2,
    const int* __restrict__ prev_can1,
    const int* __restrict__ entry_raw2,
    const int* __restrict__ entry_can2,
    const int* __restrict__ entry_can1,
    const int* __restrict__ seg_lo_arr,
    const unsigned char* __restrict__ state_after,
    const int* __restrict__ raw_rep,
    const int* __restrict__ esc_rep,
    const unsigned char* __restrict__ is_gutter,
    const int* __restrict__ indent_slot,
    const int* __restrict__ nl_indent_slot,
    const int* __restrict__ esc_nl_indent,
    long long* __restrict__ cand_ids_out,
    float* __restrict__ cand_feats_out,
    int N,
    int vocab_size,
    int num_indents
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;

    int lo = seg_lo_arr[idx];
    int c_id[4] = {-1, -1, -1, -1};
    int c_rl[4] = {0, 0, 0, 0};
    int c_cl[4] = {0, 0, 0, 0};
    int c_cnt[4] = {0, 0, 0, 0};
    int c_dist[4] = {1 << 29, 1 << 29, 1 << 29, 1 << 29};

    if (idx > lo) {
        unsigned char st = state_after[idx];
        bool in_json = (st == 12 || st == 13);

        // 1. Exact raw bigram chain (up to 24 steps)
        int p = entry_raw2[idx];
        int steps = 0;
        while (p >= lo && steps < 24) {
            int rl = 2;
            while (rl < 32 && (p - rl) >= lo && (idx - rl) >= lo && ids[p - rl] == ids[idx - rl]) {
                ++rl;
            }
            int tok_next = (int)ids[p + 1];  // strictly causal since p <= idx - 1 => p + 1 <= idx
            int dist = idx - p;
            // Also compute canonical projection if surface differs
            if (tok_next >= 0 && tok_next < vocab_size) {
                if (in_json && is_gutter[tok_next]) {
                    if (p + 2 <= idx) {
                        int t2 = (int)ids[p + 2];
                        int sl = (t2 >= 0 && t2 < vocab_size) ? indent_slot[t2] : -1;
                        if (sl >= 0 && sl < num_indents && esc_nl_indent[sl] >= 0) {
                            upsert_cand4(esc_nl_indent[sl], 0, rl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
                        }
                    }
                    int c_nx = can_buf[p + 1];
                    upsert_cand4(esc_rep[c_nx], 0, rl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
                } else {
                    upsert_cand4(tok_next, rl, rl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
                }
            }
            p = prev_raw2[p];
            ++steps;
        }

        // 2. Canonical / transduced bigram chain with 2-to-1 gutter+indent <-> \n+indent bridge (up to 28 steps)
        p = entry_can2[idx];
        steps = 0;
        while (p >= lo && steps < 28) {
            int pa = p, qa = idx, cl = 0;
            while (cl < 32 && pa >= lo && qa >= lo) {
                if (can_buf[pa] == can_buf[qa]) {
                    --pa; --qa; ++cl;
                } else {
                    int tq = (int)ids[qa], tp = (int)ids[pa];
                    int nl_q = (tq >= 0 && tq < vocab_size) ? nl_indent_slot[tq] : -1;
                    int nl_p = (tp >= 0 && tp < vocab_size) ? nl_indent_slot[tp] : -1;
                    if (nl_q >= 0 && pa > lo && tp >= 0 && tp < vocab_size && indent_slot[tp] == nl_q) {
                        int tp_prev = (int)ids[pa - 1];
                        if (tp_prev >= 0 && tp_prev < vocab_size && is_gutter[tp_prev]) {
                            pa -= 2; qa -= 1; ++cl; continue;
                        }
                    }
                    if (nl_p >= 0 && qa > lo && tq >= 0 && tq < vocab_size && indent_slot[tq] == nl_p) {
                        int tq_prev = (int)ids[qa - 1];
                        if (tq_prev >= 0 && tq_prev < vocab_size && is_gutter[tq_prev]) {
                            pa -= 1; qa -= 2; ++cl; continue;
                        }
                    }
                    break;
                }
            }
            int p1_tok = (int)ids[p + 1];
            int dist = idx - p;
            if (p1_tok >= 0 && p1_tok < vocab_size) {
                if (in_json && is_gutter[p1_tok] && (p + 2) <= idx) {
                    int t2 = (int)ids[p + 2];
                    int sl = (t2 >= 0 && t2 < vocab_size) ? indent_slot[t2] : -1;
                    if (sl >= 0 && sl < num_indents && esc_nl_indent[sl] >= 0) {
                        upsert_cand4(esc_nl_indent[sl], 0, cl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
                    }
                }
                int c_nx = can_buf[p + 1];
                int proj = in_json ? esc_rep[c_nx] : raw_rep[c_nx];
                int rl_eq = (proj == p1_tok && p >= lo + 1 && idx >= lo + 1 && ids[p] == ids[idx] && ids[p - 1] == ids[idx - 1]) ? 2 : 0;
                upsert_cand4(proj, rl_eq, cl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
            }
            p = prev_can2[p];
            ++steps;
        }

        // 3. Canonical unigram fallback (up to 10 steps) so post-edit / rare-identifier anchors still populate top-4
        p = entry_can1[idx];
        steps = 0;
        while (p >= lo && steps < 10) {
            int pa = p, qa = idx, cl = 0;
            while (cl < 32 && pa >= lo && qa >= lo) {
                if (can_buf[pa] == can_buf[qa]) {
                    --pa; --qa; ++cl;
                } else {
                    int tq = (int)ids[qa], tp = (int)ids[pa];
                    int nl_q = (tq >= 0 && tq < vocab_size) ? nl_indent_slot[tq] : -1;
                    if (nl_q >= 0 && pa > lo && tp >= 0 && tp < vocab_size && indent_slot[tp] == nl_q) {
                        int tp_prev = (int)ids[pa - 1];
                        if (tp_prev >= 0 && tp_prev < vocab_size && is_gutter[tp_prev]) {
                            pa -= 2; qa -= 1; ++cl; continue;
                        }
                    }
                    break;
                }
            }
            int p1_tok = (int)ids[p + 1];
            int dist = idx - p;
            if (p1_tok >= 0 && p1_tok < vocab_size && cl >= 1) {
                if (in_json && is_gutter[p1_tok] && (p + 2) <= idx) {
                    int t2 = (int)ids[p + 2];
                    int sl = (t2 >= 0 && t2 < vocab_size) ? indent_slot[t2] : -1;
                    if (sl >= 0 && sl < num_indents && esc_nl_indent[sl] >= 0) {
                        upsert_cand4(esc_nl_indent[sl], 0, cl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
                    }
                }
                int c_nx = can_buf[p + 1];
                int proj = in_json ? esc_rep[c_nx] : raw_rep[c_nx];
                int rl_eq = (ids[p] == ids[idx] && proj == p1_tok) ? 1 : 0;
                upsert_cand4(proj, rl_eq, cl, dist, c_id, c_rl, c_cl, c_cnt, c_dist, vocab_size);
            }
            p = prev_can1[p];
            ++steps;
        }

        // Sort 4 slots descending by max(rl, cl), tie-breaking by smaller dist so slot 0 is always strongest
        for (int a = 0; a < 3; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                bool valid_a = (c_id[a] >= 0), valid_b = (c_id[b] >= 0);
                int sa = (c_rl[a] > c_cl[a] ? c_rl[a] : c_cl[a]);
                int sb = (c_rl[b] > c_cl[b] ? c_rl[b] : c_cl[b]);
                if ((!valid_a && valid_b) || (valid_a && valid_b && (sb > sa || (sb == sa && c_dist[b] < c_dist[a])))) {
                    int ti = c_id[a]; c_id[a] = c_id[b]; c_id[b] = ti;
                    int tr = c_rl[a]; c_rl[a] = c_rl[b]; c_rl[b] = tr;
                    int tc = c_cl[a]; c_cl[a] = c_cl[b]; c_cl[b] = tc;
                    int tn = c_cnt[a]; c_cnt[a] = c_cnt[b]; c_cnt[b] = tn;
                    int td = c_dist[a]; c_dist[a] = c_dist[b]; c_dist[b] = td;
                }
            }
        }
    }

    long long* out_id = cand_ids_out + ((long long)idx) * 4LL;
    float* out_ft = cand_feats_out + ((long long)idx) * 16LL;
    for (int s = 0; s < 4; ++s) {
        out_id[s] = (long long)c_id[s];
        float* f = out_ft + s * 4;
        if (c_id[s] >= 0) {
            f[0] = 0.30f * log1pf((float)c_rl[s]);
            f[1] = 0.30f * log1pf((float)c_cl[s]);
            f[2] = 0.35f * log1pf((float)c_cnt[s]);
            f[3] = 1.0f / (1.0f + 0.15f * log1pf((float)c_dist[s]));
        } else {
            f[0] = 0.0f; f[1] = 0.0f; f[2] = 0.0f; f[3] = 0.0f;
        }
    }
}
"""


def get_dual_surface_ptr_kernels():
    if not torch.cuda.is_available() or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _PTR_KERNEL_CACHE:
        return _PTR_KERNEL_CACHE[dev_idx]
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = f"{props.major}{props.minor}"
        inc_dirs = _cuda_include_dirs()
        k_build = torch.cuda._compile_kernel(
            _DUAL_SURFACE_BUILD_SOURCE,
            "dual_surface_build_chains_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        k_query = torch.cuda._compile_kernel(
            _DUAL_SURFACE_QUERY_SOURCE,
            "dual_surface_query_top4_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _PTR_KERNEL_CACHE[dev_idx] = (k_build, k_query)
    except Exception:
        _PTR_KERNEL_CACHE[dev_idx] = None
    return _PTR_KERNEL_CACHE[dev_idx]


class DualSurfacePtrWorkspace:
    """Reusable GPU/CPU scratchpad for 2-pass exact Dual-Surface Transduced Pointer scan."""

    def __init__(self, max_tokens: int, device: torch.device):
        self.max_tokens = 0
        self.device = device
        self.ensure_capacity(max_tokens, device)

    def ensure_capacity(self, n_tokens: int, device: torch.device):
        if n_tokens <= self.max_tokens and device == self.device:
            return
        cap = max(int(n_tokens), 1024)
        self.max_tokens = cap
        self.device = device
        self.can_buf = torch.empty(cap, dtype=torch.int32, device=device)
        self.prev_raw2 = torch.empty(cap, dtype=torch.int32, device=device)
        self.prev_can2 = torch.empty(cap, dtype=torch.int32, device=device)
        self.prev_can1 = torch.empty(cap, dtype=torch.int32, device=device)
        self.entry_raw2 = torch.empty(cap, dtype=torch.int32, device=device)
        self.entry_can2 = torch.empty(cap, dtype=torch.int32, device=device)
        self.entry_can1 = torch.empty(cap, dtype=torch.int32, device=device)
        self.seg_lo = torch.empty(cap, dtype=torch.int32, device=device)
        self.state_after = torch.empty(cap, dtype=torch.uint8, device=device)


def _dual_surface_ptr_scan_cpu(
    ids_np,
    cu_np,
    canon_id_np,
    raw_rep_np,
    esc_rep_np,
    dfa_next_np,
    is_gutter_np,
    indent_slot_np,
    nl_indent_slot_np,
    esc_nl_indent_np,
):
    """Bit-exact CPU reference implementation matching the 2-pass NVRTC kernels."""
    import math as _math

    N = int(ids_np.shape[0])
    V = int(canon_id_np.shape[0])
    n_ind = int(esc_nl_indent_np.shape[0])
    cand_ids = np.full((N, 4), -1, dtype=np.int64)
    cand_feats = np.zeros((N, 4, 4), dtype=np.float32)
    if N == 0:
        return cand_ids, cand_feats

    ids_clamped = np.clip(ids_np, 0, max(0, V - 1))
    can_buf = canon_id_np[ids_clamped]
    dfa_2d = dfa_next_np.reshape(V, 16)
    num_segs = int(cu_np.shape[0]) - 1

    def _upsert(slots, tok, rl, cl, dist):
        if tok < 0 or tok >= V:
            return
        sc = rl if rl > cl else cl
        for s in slots:
            if s[0] == tok:
                s[3] += 1
                if rl > s[1]:
                    s[1] = rl
                if cl > s[2]:
                    s[2] = cl
                if dist < s[4]:
                    s[4] = dist
                return
        if len(slots) < 4:
            slots.append([int(tok), int(rl), int(cl), 1, int(dist)])
            return
        worst_i = 0
        worst_sc = max(slots[0][1], slots[0][2])
        for i in range(1, 4):
            sc_i = max(slots[i][1], slots[i][2])
            if sc_i < worst_sc or (sc_i == worst_sc and slots[i][4] > slots[worst_i][4]):
                worst_sc = sc_i
                worst_i = i
        if sc > worst_sc or (sc == worst_sc and dist < slots[worst_i][4]):
            slots[worst_i] = [int(tok), int(rl), int(cl), 1, int(dist)]

    for seg in range(num_segs):
        lo = int(cu_np[seg])
        hi = int(cu_np[seg + 1])
        L = hi - lo
        if L <= 0:
            continue
        head_raw2 = {}
        head_can2 = {}
        head_can1 = {}
        prev_raw2 = [-1] * L
        prev_can2 = [-1] * L
        prev_can1 = [-1] * L
        st = 0
        for j in range(L):
            idx = lo + j
            r_cur = int(ids_clamped[idx])
            c_cur = int(can_buf[idx])
            st = int(dfa_2d[r_cur, st])
            h1 = (c_cur * 2654435761) & 2047
            e_c1 = head_can1.get(h1, -1)
            if j >= 1:
                r_prev = int(ids_clamped[idx - 1])
                c_prev = int(can_buf[idx - 1])
                hr = (((r_prev * 2654435761) & 0xFFFFFFFF) ^ ((r_cur * 2246822519) & 0xFFFFFFFF)) & 4095
                hc = (((c_prev * 2654435761) & 0xFFFFFFFF) ^ ((c_cur * 2246822519) & 0xFFFFFFFF)) & 4095
                e_r2 = head_raw2.get(hr, -1)
                e_c2 = head_can2.get(hc, -1)
            else:
                hr = hc = 0
                e_r2 = e_c2 = -1

            if j > 0:
                in_json = st in (12, 13)
                slots = []
                p = e_r2
                steps = 0
                while p >= lo and steps < 24:
                    rl = 2
                    while rl < 32 and (p - rl) >= lo and (idx - rl) >= lo and ids_np[p - rl] == ids_np[idx - rl]:
                        rl += 1
                    t_nx = int(ids_np[p + 1])
                    dist = idx - p
                    if 0 <= t_nx < V:
                        if in_json and is_gutter_np[t_nx]:
                            if p + 2 <= idx:
                                t2 = int(ids_np[p + 2])
                                sl = int(indent_slot_np[t2]) if 0 <= t2 < V else -1
                                if 0 <= sl < n_ind and esc_nl_indent_np[sl] >= 0:
                                    _upsert(slots, int(esc_nl_indent_np[sl]), 0, rl, dist)
                            _upsert(slots, int(esc_rep_np[can_buf[p + 1]]), 0, rl, dist)
                        else:
                            _upsert(slots, t_nx, rl, rl, dist)
                    p = prev_raw2[p - lo]
                    steps += 1

                p = e_c2
                steps = 0
                while p >= lo and steps < 28:
                    pa, qa, cl = p, idx, 0
                    while cl < 32 and pa >= lo and qa >= lo:
                        if can_buf[pa] == can_buf[qa]:
                            pa -= 1
                            qa -= 1
                            cl += 1
                        else:
                            tq, tp = int(ids_np[qa]), int(ids_np[pa])
                            nl_q = int(nl_indent_slot_np[tq]) if 0 <= tq < V else -1
                            nl_p = int(nl_indent_slot_np[tp]) if 0 <= tp < V else -1
                            if nl_q >= 0 and pa > lo and 0 <= tp < V and int(indent_slot_np[tp]) == nl_q:
                                tp_prev = int(ids_np[pa - 1])
                                if 0 <= tp_prev < V and is_gutter_np[tp_prev]:
                                    pa -= 2
                                    qa -= 1
                                    cl += 1
                                    continue
                            if nl_p >= 0 and qa > lo and 0 <= tq < V and int(indent_slot_np[tq]) == nl_p:
                                tq_prev = int(ids_np[qa - 1])
                                if 0 <= tq_prev < V and is_gutter_np[tq_prev]:
                                    pa -= 1
                                    qa -= 2
                                    cl += 1
                                    continue
                            break
                    p1_tok = int(ids_np[p + 1])
                    dist = idx - p
                    if 0 <= p1_tok < V:
                        if in_json and is_gutter_np[p1_tok] and (p + 2) <= idx:
                            t2 = int(ids_np[p + 2])
                            sl = int(indent_slot_np[t2]) if 0 <= t2 < V else -1
                            if 0 <= sl < n_ind and esc_nl_indent_np[sl] >= 0:
                                _upsert(slots, int(esc_nl_indent_np[sl]), 0, cl, dist)
                        c_nx = int(can_buf[p + 1])
                        proj = int(esc_rep_np[c_nx] if in_json else raw_rep_np[c_nx])
                        rl_eq = 2 if (proj == p1_tok and p >= lo + 1 and idx >= lo + 1 and ids_np[p] == ids_np[idx] and ids_np[p - 1] == ids_np[idx - 1]) else 0
                        _upsert(slots, proj, rl_eq, cl, dist)
                    p = prev_can2[p - lo]
                    steps += 1

                p = e_c1
                steps = 0
                while p >= lo and steps < 10:
                    pa, qa, cl = p, idx, 0
                    while cl < 32 and pa >= lo and qa >= lo:
                        if can_buf[pa] == can_buf[qa]:
                            pa -= 1
                            qa -= 1
                            cl += 1
                        else:
                            tq, tp = int(ids_np[qa]), int(ids_np[pa])
                            nl_q = int(nl_indent_slot_np[tq]) if 0 <= tq < V else -1
                            if nl_q >= 0 and pa > lo and 0 <= tp < V and int(indent_slot_np[tp]) == nl_q:
                                tp_prev = int(ids_np[pa - 1])
                                if 0 <= tp_prev < V and is_gutter_np[tp_prev]:
                                    pa -= 2
                                    qa -= 1
                                    cl += 1
                                    continue
                            break
                    p1_tok = int(ids_np[p + 1])
                    dist = idx - p
                    if 0 <= p1_tok < V and cl >= 1:
                        if in_json and is_gutter_np[p1_tok] and (p + 2) <= idx:
                            t2 = int(ids_np[p + 2])
                            sl = int(indent_slot_np[t2]) if 0 <= t2 < V else -1
                            if 0 <= sl < n_ind and esc_nl_indent_np[sl] >= 0:
                                _upsert(slots, int(esc_nl_indent_np[sl]), 0, cl, dist)
                        c_nx = int(can_buf[p + 1])
                        proj = int(esc_rep_np[c_nx] if in_json else raw_rep_np[c_nx])
                        rl_eq = 1 if (ids_np[p] == ids_np[idx] and proj == p1_tok) else 0
                        _upsert(slots, proj, rl_eq, cl, dist)
                    p = prev_can1[p - lo]
                    steps += 1

                slots.sort(key=lambda x: (-max(x[1], x[2]), x[4]))
                for s_i, sl_v in enumerate(slots[:4]):
                    cand_ids[idx, s_i] = sl_v[0]
                    cand_feats[idx, s_i, 0] = 0.30 * _math.log1p(sl_v[1])
                    cand_feats[idx, s_i, 1] = 0.30 * _math.log1p(sl_v[2])
                    cand_feats[idx, s_i, 2] = 0.35 * _math.log1p(sl_v[3])
                    cand_feats[idx, s_i, 3] = 1.0 / (1.0 + 0.15 * _math.log1p(sl_v[4]))

            prev_can1[j] = e_c1
            head_can1[h1] = idx
            if j >= 1:
                prev_raw2[j] = e_r2
                head_raw2[hr] = idx
                prev_can2[j] = e_c2
                head_can2[hc] = idx

    return cand_ids, cand_feats


@torch.no_grad()
def dual_surface_ptr_scan(
    ids: torch.Tensor,
    cu: torch.Tensor,
    tables: dict,
    ws: DualSurfacePtrWorkspace = None,
):
    """Computes strictly causal `(cand_ids [N, 4], cand_feats [N, 4, 4])` across packed `cu_seqlens`."""
    N = int(ids.numel())
    dev = ids.device
    if N == 0:
        return (
            torch.empty((0, 4), dtype=torch.long, device=dev),
            torch.empty((0, 4, 4), dtype=torch.float32, device=dev),
        )
    kerns = get_dual_surface_ptr_kernels() if dev.type == "cuda" else None
    if kerns is not None:
        k_build, k_query = kerns
        if ws is None:
            ws = DualSurfacePtrWorkspace(N, dev)
        else:
            ws.ensure_capacity(N, dev)
        ids_c = ids.contiguous()
        cu_c = cu.to(dtype=torch.int32).contiguous()
        num_segs = int(cu_c.numel()) - 1
        V = int(tables["canon_id"].numel())
        n_ind = int(tables["esc_nl_indent"].numel())
        cand_ids = torch.empty((N, 4), dtype=torch.long, device=dev)
        cand_feats = torch.empty((N, 4, 4), dtype=torch.float32, device=dev)
        if num_segs > 0:
            k_build(
                grid=(num_segs, 1, 1),
                block=(256, 1, 1),
                args=(
                    ids_c,
                    cu_c,
                    tables["canon_id"],
                    tables["dfa_next"],
                    ws.can_buf,
                    ws.prev_raw2,
                    ws.prev_can2,
                    ws.prev_can1,
                    ws.entry_raw2,
                    ws.entry_can2,
                    ws.entry_can1,
                    ws.seg_lo,
                    ws.state_after,
                    num_segs,
                    V,
                ),
            )
            k_query(
                grid=((N + 127) // 128, 1, 1),
                block=(128, 1, 1),
                args=(
                    ids_c,
                    ws.can_buf,
                    ws.prev_raw2,
                    ws.prev_can2,
                    ws.prev_can1,
                    ws.entry_raw2,
                    ws.entry_can2,
                    ws.entry_can1,
                    ws.seg_lo,
                    ws.state_after,
                    tables["raw_rep"],
                    tables["esc_rep"],
                    tables["is_gutter"],
                    tables["indent_slot"],
                    tables["nl_indent_slot"],
                    tables["esc_nl_indent"],
                    cand_ids,
                    cand_feats,
                    N,
                    V,
                    n_ind,
                ),
            )
        else:
            cand_ids.fill_(-1)
            cand_feats.zero_()
        return cand_ids, cand_feats

    c_ids_np, c_ft_np = _dual_surface_ptr_scan_cpu(
        ids.detach().cpu().numpy(),
        cu.detach().cpu().numpy(),
        tables["canon_id_cpu"],
        tables["raw_rep_cpu"],
        tables["esc_rep_cpu"],
        tables["dfa_next_cpu"],
        tables["is_gutter_cpu"],
        tables["indent_slot_cpu"],
        tables["nl_indent_slot_cpu"],
        tables["esc_nl_indent_cpu"],
    )
    return (
        torch.from_numpy(c_ids_np).to(device=dev, dtype=torch.long),
        torch.from_numpy(c_ft_np).to(device=dev, dtype=torch.float32),
    )


_MOS2_PTR4_CE_ONLINE_BF16_SOURCE = r"""
#include <cuda_bf16.h>

extern "C" __global__ __launch_bounds__(256, 4) void mos2_ptr4_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits01,
    const long long* __restrict__ target,
    const long long* __restrict__ conj_target,
    const float* __restrict__ log_pi,
    const long long* __restrict__ cand_ids,
    const float* __restrict__ ptr_logp,
    const float* __restrict__ weights,
    const float* __restrict__ args_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    float* __restrict__ wloss_out,
    float* __restrict__ tloss_out,
    float* __restrict__ g_log_pi_out,
    float* __restrict__ g_ptr_logp_out,
    int M,
    int V,
    int stride
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int V8 = V >> 3;

    __shared__ float sm_m0[8];
    __shared__ float sm_s0[8];
    __shared__ float sm_m1[8];
    __shared__ float sm_s1[8];
    __shared__ float sm_bcast[8];

    const float inv_n = *inv_n_ptr;
    const float beta_conj = *beta_conj_ptr;

    for (int r = (int)blockIdx.x; r < M; r += (int)gridDim.x) {
        __nv_bfloat16* row0 = logits01 + ((long long)r) * stride;
        __nv_bfloat16* row1 = logits01 + ((long long)(M + r)) * stride;
        uint4* row0_v8 = reinterpret_cast<uint4*>(row0);
        uint4* row1_v8 = reinterpret_cast<uint4*>(row1);

        const float w = weights[r];
        const float am = args_mask[r];
        float* g_pi = g_log_pi_out + ((long long)r) * 3LL;
        float* g_pl = g_ptr_logp_out + ((long long)r) * 4LL;

        if (w == 0.0f && am == 0.0f) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < V8; idx += 256) {
                row0_v8[idx] = z4;
                row1_v8[idx] = z4;
            }
            if (tid == 0) {
                wloss_out[r] = 0.0f;
                tloss_out[r] = 0.0f;
                g_pi[0] = 0.0f; g_pi[1] = 0.0f; g_pi[2] = 0.0f;
                g_pl[0] = 0.0f; g_pl[1] = 0.0f; g_pl[2] = 0.0f; g_pl[3] = 0.0f;
            }
            continue;
        }

        float m0 = -INFINITY, s0 = 0.0f;
        float m1 = -INFINITY, s1 = 0.0f;
        for (int idx = tid; idx < V8; idx += 256) {
            uint4 u0 = row0_v8[idx];
            uint4 u1 = row1_v8[idx];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __bfloat1622float2(p0[k]);
                float bmax0 = fmaxf(f0.x, f0.y);
                if (bmax0 > m0) {
                    s0 = s0 * __expf(m0 - bmax0) + __expf(f0.x - bmax0) + __expf(f0.y - bmax0);
                    m0 = bmax0;
                } else {
                    s0 += __expf(f0.x - m0) + __expf(f0.y - m0);
                }
                float2 f1 = __bfloat1622float2(p1[k]);
                float bmax1 = fmaxf(f1.x, f1.y);
                if (bmax1 > m1) {
                    s1 = s1 * __expf(m1 - bmax1) + __expf(f1.x - bmax1) + __expf(f1.y - bmax1);
                    m1 = bmax1;
                } else {
                    s1 += __expf(f1.x - m1) + __expf(f1.y - m1);
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om0 = __shfl_down_sync(0xffffffffu, m0, off);
            float os0 = __shfl_down_sync(0xffffffffu, s0, off);
            if (om0 > m0) { s0 = s0 * __expf(m0 - om0) + os0; m0 = om0; }
            else { s0 += os0 * __expf(om0 - m0); }

            float om1 = __shfl_down_sync(0xffffffffu, m1, off);
            float os1 = __shfl_down_sync(0xffffffffu, s1, off);
            if (om1 > m1) { s1 = s1 * __expf(m1 - om1) + os1; m1 = om1; }
            else { s1 += os1 * __expf(om1 - m1); }
        }
        if (lane == 0) {
            sm_m0[warp] = m0; sm_s0[warp] = s0;
            sm_m1[warp] = m1; sm_s1[warp] = s1;
        }
        __syncthreads();

        if (tid == 0) {
            float gm0 = sm_m0[0], gs0 = sm_s0[0];
            float gm1 = sm_m1[0], gs1 = sm_s1[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) {
                float bm0 = sm_m0[i], bs0 = sm_s0[i];
                if (bm0 > gm0) { gs0 = gs0 * __expf(gm0 - bm0) + bs0; gm0 = bm0; }
                else { gs0 += bs0 * __expf(bm0 - gm0); }

                float bm1 = sm_m1[i], bs1 = sm_s1[i];
                if (bm1 > gm1) { gs1 = gs1 * __expf(gm1 - bm1) + bs1; gm1 = bm1; }
                else { gs1 += bs1 * __expf(bm1 - gm1); }
            }
            float lse0 = gm0 + logf(gs0);
            float lse1 = gm1 + logf(gs1);

            const float* lp_row = log_pi + ((long long)r) * 3LL;
            const long long* cid_row = cand_ids + ((long long)r) * 4LL;
            const float* plp_row = ptr_logp + ((long long)r) * 4LL;
            float lp0 = lp_row[0], lp1 = lp_row[1], lp2 = lp_row[2];

            const int t = (int)target[r];
            const int ct = (int)conj_target[r];
            const bool has_c = (beta_conj > 0.0f) && (ct >= 0) && (ct < V) && (ct != t);
            const float b_eff = has_c ? beta_conj : 0.0f;

            // Target t exact log-space responsibility
            float a0_t = lp0 + (__bfloat162float(row0[t]) - lse0);
            float a1_t = lp1 + (__bfloat162float(row1[t]) - lse1);
            float amx_t = fmaxf(a0_t, a1_t);
            for (int s = 0; s < 4; ++s) {
                if ((int)cid_row[s] == t) {
                    amx_t = fmaxf(amx_t, lp2 + plp_row[s]);
                }
            }
            float u0_t = expf(a0_t - amx_t);
            float u1_t = expf(a1_t - amx_t);
            float u2s_t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u2_t = 0.0f;
            for (int s = 0; s < 4; ++s) {
                if ((int)cid_row[s] == t) {
                    u2s_t[s] = expf(lp2 + plp_row[s] - amx_t);
                    u2_t += u2s_t[s];
                }
            }
            float usum_t = u0_t + u1_t + u2_t;
            float nll_t = -(amx_t + logf(usum_t));
            float r0_t = u0_t / usum_t;
            float r1_t = u1_t / usum_t;
            float r2_t = u2_t / usum_t;

            float nll_eff = nll_t;
            float r0_bar = r0_t, r1_bar = r1_t, r2_bar = r2_t;
            float r0_c = 0.0f, r1_c = 0.0f;
            float u2s_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float usum_c = 1.0f;

            if (has_c) {
                float a0_c = lp0 + (__bfloat162float(row0[ct]) - lse0);
                float a1_c = lp1 + (__bfloat162float(row1[ct]) - lse1);
                float amx_c = fmaxf(a0_c, a1_c);
                for (int s = 0; s < 4; ++s) {
                    if ((int)cid_row[s] == ct) {
                        amx_c = fmaxf(amx_c, lp2 + plp_row[s]);
                    }
                }
                float u0_c = expf(a0_c - amx_c);
                float u1_c = expf(a1_c - amx_c);
                float u2_c = 0.0f;
                for (int s = 0; s < 4; ++s) {
                    if ((int)cid_row[s] == ct) {
                        u2s_c[s] = expf(lp2 + plp_row[s] - amx_c);
                        u2_c += u2s_c[s];
                    }
                }
                usum_c = u0_c + u1_c + u2_c;
                float nll_c = -(amx_c + logf(usum_c));
                r0_c = u0_c / usum_c;
                r1_c = u1_c / usum_c;
                float r2_c = u2_c / usum_c;
                nll_eff = (1.0f - b_eff) * nll_t + b_eff * nll_c;
                r0_bar = (1.0f - b_eff) * r0_t + b_eff * r0_c;
                r1_bar = (1.0f - b_eff) * r1_t + b_eff * r1_c;
                r2_bar = (1.0f - b_eff) * r2_t + b_eff * r2_c;
            }

            wloss_out[r] = nll_eff * w;
            tloss_out[r] = nll_t * am;
            float alpha = w * inv_n;
            g_pi[0] = -alpha * r0_bar;
            g_pi[1] = -alpha * r1_bar;
            g_pi[2] = -alpha * r2_bar;
            for (int s = 0; s < 4; ++s) {
                float gs = (1.0f - b_eff) * (u2s_t[s] / usum_t) + b_eff * (u2s_c[s] / usum_c);
                g_pl[s] = -alpha * gs;
            }

            sm_bcast[0] = lse0;
            sm_bcast[1] = lse1;
            sm_bcast[2] = alpha * r0_bar;
            sm_bcast[3] = alpha * r1_bar;
            sm_bcast[4] = alpha * (1.0f - b_eff) * r0_t;
            sm_bcast[5] = alpha * (1.0f - b_eff) * r1_t;
            sm_bcast[6] = alpha * b_eff * r0_c;
            sm_bcast[7] = alpha * b_eff * r1_c;
        }
        __syncthreads();

        const float lse0 = sm_bcast[0];
        const float lse1 = sm_bcast[1];
        const float ar0_bar = sm_bcast[2];
        const float ar1_bar = sm_bcast[3];
        const float sub0_t = sm_bcast[4];
        const float sub1_t = sm_bcast[5];
        const float sub0_c = sm_bcast[6];
        const float sub1_c = sm_bcast[7];
        const int t = (int)target[r];
        const int ct = (int)conj_target[r];
        const bool has_c = (sub0_c > 0.0f || sub1_c > 0.0f);

        if (w == 0.0f) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < V8; idx += 256) {
                row0_v8[idx] = z4;
                row1_v8[idx] = z4;
            }
        } else {
            for (int idx = tid; idx < V8; idx += 256) {
                const int base = idx << 3;
                uint4 u0 = row0_v8[idx];
                uint4 u1 = row1_v8[idx];
                __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&u0);
                __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&u1);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int c0 = base + (k << 1);
                    const int c1 = c0 + 1;
                    float2 f0 = __bfloat1622float2(p0[k]);
                    float g0x = ar0_bar * __expf(f0.x - lse0)
                              - ((c0 == t) ? sub0_t : 0.0f)
                              - ((has_c && c0 == ct) ? sub0_c : 0.0f);
                    float g0y = ar0_bar * __expf(f0.y - lse0)
                              - ((c1 == t) ? sub0_t : 0.0f)
                              - ((has_c && c1 == ct) ? sub0_c : 0.0f);
                    p0[k] = __floats2bfloat162_rn(g0x, g0y);

                    float2 f1 = __bfloat1622float2(p1[k]);
                    float g1x = ar1_bar * __expf(f1.x - lse1)
                              - ((c0 == t) ? sub1_t : 0.0f)
                              - ((has_c && c0 == ct) ? sub1_c : 0.0f);
                    float g1y = ar1_bar * __expf(f1.y - lse1)
                              - ((c1 == t) ? sub1_t : 0.0f)
                              - ((has_c && c1 == ct) ? sub1_c : 0.0f);
                    p1[k] = __floats2bfloat162_rn(g1x, g1y);
                }
                row0_v8[idx] = u0;
                row1_v8[idx] = u1;
            }
        }
        __syncthreads();
    }
}
"""


def get_mos2_ptr4_bf16_ce_kernel(vocab: int):
    if not torch.cuda.is_available() or not hasattr(torch.cuda, "_compile_kernel"):
        return None
    if vocab % 8 != 0:
        return None
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, int(vocab))
    if key in _MOS_CE_KERNEL_CACHE:
        return _MOS_CE_KERNEL_CACHE[key]
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = f"{props.major}{props.minor}"
        n_sms = int(props.multi_processor_count)
        kern = torch.cuda._compile_kernel(
            _MOS2_PTR4_CE_ONLINE_BF16_SOURCE,
            "mos2_ptr4_ce_online_bf16_inplace_kernel",
            compute_capability=cc,
            cuda_include_dirs=_cuda_include_dirs(),
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _MOS_CE_KERNEL_CACHE[key] = (kern, n_sms * 4)
    except Exception:
        _MOS_CE_KERNEL_CACHE[key] = None
    return _MOS_CE_KERNEL_CACHE[key]


class MoS2Ptr4CEWorkspace:
    """Reusable workspace for Shared-Head 2-Expert MoS-DOC + 4-Slot DualSurfacePtr BF16 CE."""

    def __init__(
        self,
        chunk: int,
        vocab: int,
        hidden: int,
        device: torch.device,
        world: int = 1,
        alloc_wgrad: bool = True,
    ):
        self.chunk = int(chunk)
        self.vocab = int(vocab)
        self.vocab_pad = ((self.vocab + max(1, int(world)) - 1) // max(1, int(world))) * max(1, int(world))
        self.hidden = int(hidden)
        self.device = device
        self.alloc_wgrad = bool(alloc_wgrad)

        logit_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.buf01 = torch.empty((2 * self.chunk, self.vocab_pad), dtype=logit_dtype, device=device)
        self.h01_chunk = torch.empty((2 * self.chunk, self.hidden), dtype=logit_dtype, device=device)
        self.gh01_chunk = torch.empty((2 * self.chunk, self.hidden), dtype=logit_dtype, device=device)
        self.wloss = torch.empty(self.chunk, dtype=torch.float32, device=device)
        self.tloss = torch.empty(self.chunk, dtype=torch.float32, device=device)
        self.g_log_pi = torch.empty((self.chunk, 3), dtype=torch.float32, device=device)
        self.g_ptr_logp = torch.empty((self.chunk, 4), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.ones(1, dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros(1, dtype=torch.float32, device=device)
        self.neg_ones_tgt = torch.full((self.chunk,), -1, dtype=torch.long, device=device)

        if self.alloc_wgrad:
            self.gW_fp32_pad = torch.empty((self.vocab_pad, self.hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            self.use_mm_fp32_out, self.use_addmm_fp32_out = (
                _probe_bf16_mm_fp32_out(device) if device.type == "cuda" else (False, False)
            )
            self.gW_chunk = (
                torch.empty((self.vocab, self.hidden), dtype=torch.float32, device=device)
                if (self.use_mm_fp32_out and not self.use_addmm_fp32_out)
                else None
            )
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.use_mm_fp32_out = False
            self.use_addmm_fp32_out = False
            self.gW_chunk = None


def _mos2_ptr4_ce_fallback_chunk(
    z0_f: torch.Tensor,
    z1_f: torch.Tensor,
    tc: torch.Tensor,
    ct_c: torch.Tensor,
    lpi_c: torch.Tensor,
    cid_c: torch.Tensor,
    plp_c: torch.Tensor,
    wc: torch.Tensor,
    ac: torch.Tensor,
    inv_w: torch.Tensor,
    b_conj_val: float,
    V: int,
):
    """Exact IEEE-754 FP32 log-space reference for `FusedMoS2Ptr4BF16CE` (CPU + GPU fallback)."""
    m = z0_f.shape[0]
    lse0 = torch.logsumexp(z0_f, dim=-1, keepdim=True)
    lse1 = torch.logsumexp(z1_f, dim=-1, keepdim=True)
    p0 = (z0_f - lse0).exp()
    p1 = (z1_f - lse1).exp()

    def _resp_for_tok(tok_1d):
        a0 = lpi_c[:, 0] + (z0_f.gather(1, tok_1d[:, None]).squeeze(1) - lse0.squeeze(1))
        a1 = lpi_c[:, 1] + (z1_f.gather(1, tok_1d[:, None]).squeeze(1) - lse1.squeeze(1))
        match = cid_c == tok_1d[:, None]
        a2_slots = torch.where(match, lpi_c[:, 2:3] + plp_c, torch.full_like(plp_c, -1e30))
        amx = torch.maximum(torch.maximum(a0, a1), a2_slots.max(dim=-1).values)
        u0 = (a0 - amx).exp()
        u1 = (a1 - amx).exp()
        u2s = torch.where(match, (lpi_c[:, 2:3] + plp_c - amx[:, None]).exp(), torch.zeros_like(plp_c))
        u2 = u2s.sum(dim=-1)
        usum = u0 + u1 + u2
        nll = -(amx + torch.log(usum))
        return nll, u0 / usum, u1 / usum, u2 / usum, u2s / usum[:, None]

    nll_t, r0_t, r1_t, r2_t, r2s_t = _resp_for_tok(tc)
    if b_conj_val > 0.0:
        has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
        ct_safe = ct_c.clamp(min=0, max=V - 1)
        nll_c, r0_c, r1_c, r2_c, r2s_c = _resp_for_tok(ct_safe)
        b_vec = torch.where(has_c, b_conj_val, 0.0)
        nll_eff = (1.0 - b_vec) * nll_t + b_vec * nll_c
        r0_bar = (1.0 - b_vec) * r0_t + b_vec * r0_c
        r1_bar = (1.0 - b_vec) * r1_t + b_vec * r1_c
        r2_bar = (1.0 - b_vec) * r2_t + b_vec * r2_c
        r2s_bar = (1.0 - b_vec)[:, None] * r2s_t + b_vec[:, None] * r2s_c
    else:
        has_c = None
        ct_safe = None
        b_vec = None
        nll_eff = nll_t
        r0_bar, r1_bar, r2_bar, r2s_bar = r0_t, r1_t, r2_t, r2s_t

    alpha = wc * inv_w
    gz0 = p0 * (alpha * r0_bar)[:, None]
    gz1 = p1 * (alpha * r1_bar)[:, None]
    if b_conj_val > 0.0:
        gz0.scatter_add_(1, tc[:, None], (-(alpha * (1.0 - b_vec) * r0_t))[:, None])
        gz0.scatter_add_(1, ct_safe[:, None], (-(alpha * b_vec * r0_c))[:, None])
        gz1.scatter_add_(1, tc[:, None], (-(alpha * (1.0 - b_vec) * r1_t))[:, None])
        gz1.scatter_add_(1, ct_safe[:, None], (-(alpha * b_vec * r1_c))[:, None])
    else:
        gz0.scatter_add_(1, tc[:, None], (-(alpha * r0_t))[:, None])
        gz1.scatter_add_(1, tc[:, None], (-(alpha * r1_t))[:, None])

    g_lpi = -alpha[:, None] * torch.stack([r0_bar, r1_bar, r2_bar], dim=-1)
    g_plp = -alpha[:, None] * r2s_bar
    return (nll_eff * wc).sum(), (nll_t * ac).sum(), gz0, gz1, g_lpi, g_plp


class FusedMoS2Ptr4BF16CE(torch.autograd.Function):
    """Fused Shared-Head 2-Expert MoS-DOC + 4-Slot DualSurfacePtr BF16 CE with async ZeRO-1 reduce_scatter."""

    @staticmethod
    def forward(
        ctx,
        h0: torch.Tensor,
        h1: torch.Tensor,
        log_pi: torch.Tensor,
        cand_ids: torch.Tensor,
        ptr_logp: torch.Tensor,
        W: torch.Tensor,
        tgt: torch.Tensor,
        w: torch.Tensor,
        a_mask: torch.Tensor,
        w_mean: torch.Tensor,
        w_work,
        w_min_clamp: float,
        ws: MoS2Ptr4CEWorkspace,
        g_head_sh: torch.Tensor = None,
        head_works_list: list = None,
        args_stats_out: list = None,
        conj_tgt: torch.Tensor = None,
        beta_conj: float = 0.0,
        compute_wgrad: bool = True,
    ):
        N, D = h0.shape
        V = W.shape[0]
        dev = h0.device
        dt = h0.dtype

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=float(w_min_clamp))
        ws.inv_n_buf.copy_(inv_w.reshape(1))

        b_conj_val = float(beta_conj) if conj_tgt is not None else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)

        W_act = W.detach().to(dt)
        gh0 = torch.empty_like(h0)
        gh1 = torch.empty_like(h1)
        g_log_pi_all = torch.empty_like(log_pi, dtype=torch.float32)
        g_ptr_logp_all = torch.empty_like(ptr_logp, dtype=torch.float32)

        loss = torch.zeros((), dtype=torch.float32, device=dev)
        a_nll = torch.zeros((), dtype=torch.float32, device=dev)

        kern_info = (
            get_mos2_ptr4_bf16_ce_kernel(V)
            if (dev.type == "cuda" and dt == torch.bfloat16)
            else None
        )
        stride = int(ws.buf01.stride(0))
        chunk = ws.chunk

        if compute_wgrad and not (ws.use_mm_fp32_out and kern_info is not None):
            ws.gW_fp32.zero_()

        lpi_f32 = log_pi.detach().float().contiguous()
        cid_i64 = cand_ids.detach().to(torch.long).contiguous()
        plp_f32 = ptr_logp.detach().float().contiguous()

        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            h01 = ws.h01_chunk[: 2 * m]
            h01[:m].copy_(h0.detach()[i : i + m])
            h01[m : 2 * m].copy_(h1.detach()[i : i + m])

            buf_2m = ws.buf01[: 2 * m, :V]
            torch.mm(h01, W_act.t(), out=buf_2m)
            ct_c = conj_tgt[i : i + m] if (conj_tgt is not None and b_conj_val > 0.0) else ws.neg_ones_tgt[:m]

            if kern_info is not None:
                kern, max_grid = kern_info
                wl_c = ws.wloss[:m]
                tl_c = ws.tloss[:m]
                g_lpi_c = ws.g_log_pi[:m]
                g_plp_c = ws.g_ptr_logp[:m]
                kern(
                    (min(m, max_grid), 1, 1),
                    (256, 1, 1),
                    (
                        buf_2m,
                        tgt[i : i + m],
                        ct_c,
                        lpi_f32[i : i + m],
                        cid_i64[i : i + m],
                        plp_f32[i : i + m],
                        w[i : i + m],
                        a_mask[i : i + m],
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        wl_c,
                        tl_c,
                        g_lpi_c,
                        g_plp_c,
                        m,
                        V,
                        stride,
                    ),
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                g_log_pi_all[i : i + m].copy_(g_lpi_c)
                g_ptr_logp_all[i : i + m].copy_(g_plp_c)
            else:
                l_c, a_c, gz0, gz1, g_lpi_c, g_plp_c = _mos2_ptr4_ce_fallback_chunk(
                    buf_2m[:m].float(),
                    buf_2m[m : 2 * m].float(),
                    tgt[i : i + m],
                    ct_c,
                    lpi_f32[i : i + m],
                    cid_i64[i : i + m],
                    plp_f32[i : i + m],
                    w[i : i + m],
                    a_mask[i : i + m],
                    inv_w,
                    b_conj_val,
                    V,
                )
                loss = loss + l_c
                a_nll = a_nll + a_c
                buf_2m[:m].copy_(gz0.to(buf_2m.dtype))
                buf_2m[m : 2 * m].copy_(gz1.to(buf_2m.dtype))
                g_log_pi_all[i : i + m].copy_(g_lpi_c)
                g_ptr_logp_all[i : i + m].copy_(g_plp_c)

            gh01 = ws.gh01_chunk[: 2 * m]
            torch.mm(buf_2m, W_act, out=gh01)
            gh0[i : i + m].copy_(gh01[:m])
            gh1[i : i + m].copy_(gh01[m : 2 * m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0:
                        torch.mm(buf_2m.t(), h01, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_2m.t(), h01, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_2m.t(), h01, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_2m.t(), h01).float())

        if compute_wgrad:
            if ws.vocab_pad > V:
                ws.gW_fp32_pad[V:].zero_()
            if head_works_list is not None and dist.is_initialized() and dist.get_world_size() > 1:
                if g_head_sh is not None and dist.get_backend() != "gloo":
                    head_works_list.append(
                        dist.reduce_scatter_tensor(g_head_sh, ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
                else:
                    head_works_list.append(
                        dist.all_reduce(ws.gW_fp32_pad, op=dist.ReduceOp.AVG, async_op=True)
                    )
            elif g_head_sh is not None:
                g_head_sh.copy_(ws.gW_fp32_pad[: g_head_sh.shape[0]])

        if args_stats_out is not None:
            args_stats_out[0] = a_nll.detach()
            args_stats_out[1] = a_mask.sum().detach()
        ctx.save_for_backward(gh0, gh1, g_log_pi_all, g_ptr_logp_all)
        ctx.lpi_dtype = log_pi.dtype
        ctx.plp_dtype = ptr_logp.dtype
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        gh0, gh1, g_lpi, g_plp = ctx.saved_tensors
        go_f = go.float()
        return (
            gh0 * go.to(gh0.dtype),
            gh1 * go.to(gh1.dtype),
            (g_lpi * go_f).to(ctx.lpi_dtype),
            None,
            (g_plp * go_f).to(ctx.plp_dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
        )


@torch.no_grad()
def eval_mos2_ptr4_logits(
    h0: torch.Tensor,
    h1: torch.Tensor,
    log_pi: torch.Tensor,
    cand_ids: torch.Tensor,
    ptr_logp: torch.Tensor,
    W: torch.Tensor,
    chunk: int = 2048,
) -> torch.Tensor:
    """Exact normalized log-probability tensor `[N, V]` (`float32`) for MoS-2 + DualSurfacePtr-4.
    Uses FP32 Tensor-Core GEMM output (`F.linear(h.float(), W_f32)`) to avoid BF16 0.25-ULP rounding cliffs.
    """
    N = h0.shape[0]
    V = W.shape[0]
    dev = h0.device
    W_f32 = W.float().contiguous()
    out = torch.empty((N, V), dtype=torch.float32, device=dev)
    lpi_f = log_pi.float()
    plp_f = ptr_logp.float()
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        z0 = F.linear(h0[a:b].float(), W_f32)
        z1 = F.linear(h1[a:b].float(), W_f32)
        lp0 = z0 - torch.logsumexp(z0, dim=-1, keepdim=True) + lpi_f[a:b, 0:1]
        lp1 = z1 - torch.logsumexp(z1, dim=-1, keepdim=True) + lpi_f[a:b, 1:2]
        out_c = torch.logaddexp(lp0, lp1)
        cid_c = cand_ids[a:b]
        lp2_c = lpi_f[a:b, 2]
        for s in range(4):
            cs = cid_c[:, s]
            valid_s = (cs >= 0) & (cs < V)
            if bool(valid_s.any()):
                cs_safe = cs.clamp(min=0, max=V - 1).unsqueeze(1)
                cur = out_c.gather(1, cs_safe).squeeze(1)
                ptr_term = lp2_c + plp_f[a:b, s]
                upd = torch.where(valid_s, torch.logaddexp(cur, ptr_term), cur)
                out_c.scatter_(1, cs_safe, upd.unsqueeze(1))
        out[a:b] = out_c
    return out


def verify_mos2_ptr4_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Pre-clock numerical equivalence self-test of `FusedMoS2Ptr4BF16CE` against exact `eval_mos2_ptr4_logits` NLL."""
    gen = torch.Generator(device=device).manual_seed(24680)
    N = 512
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    h0 = (torch.randn((N, hidden), generator=gen, device=device, dtype=dt) * 0.5).requires_grad_(True)
    h1 = (torch.randn((N, hidden), generator=gen, device=device, dtype=dt) * 0.5).requires_grad_(True)
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=dt) * 0.05
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    cand_ids = torch.randint(0, vocab, (N, 4), generator=gen, device=device, dtype=torch.long)
    # Ensure distinct candidates per row + test empty rows & exact target hits
    for s in range(1, 4):
        cand_ids[:, s] = (cand_ids[:, 0] + s * 17) % vocab
    cand_ids[::5, 0] = tgt[::5]
    cand_ids[:16, :] = -1
    cand_ids[16:32, 2:] = -1

    has_any = cand_ids[:, 0] >= 0
    raw_gate = (torch.randn((N, 3), generator=gen, device=device, dtype=torch.float32) * 0.6).requires_grad_(True)
    raw_ptr = (torch.randn((N, 4), generator=gen, device=device, dtype=torch.float32) * 0.8).requires_grad_(True)

    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:32] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.6).float()
    w_mean = w.sum()
    ws = MoS2Ptr4CEWorkspace(256, vocab, hidden, device, world=1)

    for beta_conj in (0.0, 0.10):
        h0_a = h0.detach().clone().requires_grad_(True)
        h1_a = h1.detach().clone().requires_grad_(True)
        rg_a = raw_gate.detach().clone().requires_grad_(True)
        rp_a = raw_ptr.detach().clone().requires_grad_(True)
        gate_masked = rg_a.clone()
        gate_masked[:, 2] = torch.where(has_any, rg_a[:, 2], torch.full_like(rg_a[:, 2], -1e9))
        lpi_a = F.log_softmax(gate_masked, dim=-1)
        ptr_masked = torch.where(cand_ids >= 0, rp_a, torch.full_like(rp_a, -1e9))
        ptr_masked = torch.where(has_any[:, None], ptr_masked, torch.zeros_like(rp_a))
        plp_a = F.log_softmax(ptr_masked, dim=-1)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedMoS2Ptr4BF16CE.apply(
            h0_a, h1_a, lpi_a, cand_ids, plp_a, W, tgt, w, a_mask, w_mean, None, 1.0, ws,
            None, None, stats, conj if beta_conj > 0.0 else None, beta_conj, True,
        )
        loss1.backward()

        h0_b = h0.detach().float().clone().requires_grad_(True)
        h1_b = h1.detach().float().clone().requires_grad_(True)
        W_b = W.detach().float().clone().requires_grad_(True)
        rg_b = raw_gate.detach().clone().requires_grad_(True)
        rp_b = raw_ptr.detach().clone().requires_grad_(True)
        gate_m2 = rg_b.clone()
        gate_m2[:, 2] = torch.where(has_any, rg_b[:, 2], torch.full_like(rg_b[:, 2], -1e9))
        lpi_b = F.log_softmax(gate_m2, dim=-1)
        ptr_m2 = torch.where(cand_ids >= 0, rp_b, torch.full_like(rp_b, -1e9))
        ptr_m2 = torch.where(has_any[:, None], ptr_m2, torch.zeros_like(rp_b))
        plp_b = F.log_softmax(ptr_m2, dim=-1)

        z0 = h0_b @ W_b.t()
        z1 = h1_b @ W_b.t()
        lp0 = F.log_softmax(z0, dim=-1) + lpi_b[:, 0:1]
        lp1 = F.log_softmax(z1, dim=-1) + lpi_b[:, 1:2]
        log_mix = torch.logaddexp(lp0, lp1)
        for s in range(4):
            cs = cand_ids[:, s]
            vs = (cs >= 0) & (cs < vocab)
            cs_s = cs.clamp(0, vocab - 1).unsqueeze(1)
            cur = log_mix.gather(1, cs_s).squeeze(1)
            upd = torch.where(vs, torch.logaddexp(cur, lpi_b[:, 2] + plp_b[:, s]), cur)
            log_mix = log_mix.scatter(1, cs_s, upd.unsqueeze(1))
        nll_t2 = F.nll_loss(log_mix, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(log_mix, conj.clamp(0, vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        tol = 2.5e-2 if device.type == "cuda" else 1e-5
        l_err = abs(float(loss1.item()) - float(loss2.item()))
        gh0_rel = float((h0_a.grad.float() - h0_b.grad).norm() / h0_b.grad.norm().clamp(min=1e-8))
        gh1_rel = float((h1_a.grad.float() - h1_b.grad).norm() / h1_b.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W_b.grad).norm() / W_b.grad.norm().clamp(min=1e-8))
        gg_rel = float((rg_a.grad.float() - rg_b.grad).norm() / rg_b.grad.norm().clamp(min=1e-8))
        gp_rel = float((rp_a.grad.float() - rp_b.grad).norm() / rp_b.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and gh0_rel < tol and gh1_rel < tol and gw_rel < tol and gg_rel < tol and gp_rel < tol):
            return False
    return True

