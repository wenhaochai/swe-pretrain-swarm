"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Branchless Vector-Max Pure-BF16 Online-Softmax HomoConj-CE (`sr-57/exp09`).

Gen-11 Upgrades over Gen-10:
  1. Preserves Gen-8/9/10's guaranteed 396 resident CTAs (`__launch_bounds__(256, 3)` at `V <= 32,768` / 64 KiB SMEM),
     NVRTC `--use_fast_math`, `U4BF16` 128-bit vector loads/stores, native SM90 `__bfloat1622float2` /
     `__floats2bfloat162_rn` conversions, branchless 8-wide Vector-Max online softmax (8x SFU ILP), zero-cold-HBM
     SMEM target read, and chunk-0 direct FP32 TensorCore epilogue -> async FP32 `reduce_scatter_tensor` (58.7 MB).
  2. Compile-time `SOFTCAP_MODE`:
     - `SOFTCAP_MODE == 0`: raw linear logits (`MHGAU` / linear readout).
     - `SOFTCAP_MODE == 1`: `asym23 + marginal_bias` (`z_v = 23 * sigmoid((r_v + 5) / 7.5) + b_v`, `sr-51` `#33e57c7`).
     - `SOFTCAP_MODE == 2`: symmetric `tanh30 + marginal_bias` (`z_v = 30 * tanh(r_v / 30) + b_v`, `dz/dr = 1 - t^2`;
       unit slope at `r=0`, `+30` nat headroom, native SM90 `tanh.approx.f32`).
     - `SOFTCAP_MODE == 3`: `linear + marginal_bias` (`z_v = r_v + b_v`, `dz/dr = dz/db = 1`).
     - `SOFTCAP_MODE == 4`: pre-tanh `tanh30_pre` (`z_v = 30 * tanh((r_v + b_v) / 30)`, `dz/dr = dz/db = 1 - t^2`;
       identical derivative wrt `r_v` and `b_v`, so learnable `marginal_bias` accumulates exact `grad_b = buf_c.sum(0)`
       with zero extra SMEM, zero extra GEMMs, and zero kernel atomicAdds).
       All `SOFTCAP_MODE > 0` modes keep raw `r_v` in 64 KiB BF16 SMEM (ZERO extra SMEM bytes, preserving 396
       resident CTAs!) and write exact chain-rule `dL/dr_v = (scale * exp(z_v - lse) - sub) * dz/dr_v` back to
       `row_ptr` in BF16 so `torch.mm` computes exact `gh` and `gW_fp32` with zero extra HBM buffers or GEMMs.
  3. Fuses Transducer Escape/Gutter `HomoConj-CE` (`conj_targets`, `beta_conj`) and `compute_wgrad=False` for TF-MTP.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

import lexical as LEX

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

__device__ __forceinline__ float softcap_fwd(float r, float b_v) {
    if constexpr (SOFTCAP_MODE == 1) {
        float u = 1.0f / (1.0f + __expf(-(r + 5.0f) * (1.0f / 7.5f)));
        return 23.0f * u + b_v;
    } else if constexpr (SOFTCAP_MODE == 2) {
        return 30.0f * tanhf(r * (1.0f / 30.0f)) + b_v;
    } else if constexpr (SOFTCAP_MODE == 3) {
        return r + b_v;
    } else if constexpr (SOFTCAP_MODE == 4) {
        return 30.0f * tanhf((r + b_v) * (1.0f / 30.0f));
    } else {
        return r;
    }
}

__device__ __forceinline__ void softcap_fwd_grad(float r, float b_v, float& z_out, float& dzdr_out) {
    if constexpr (SOFTCAP_MODE == 1) {
        float u = 1.0f / (1.0f + __expf(-(r + 5.0f) * (1.0f / 7.5f)));
        z_out = 23.0f * u + b_v;
        dzdr_out = (23.0f / 7.5f) * u * (1.0f - u);
    } else if constexpr (SOFTCAP_MODE == 2) {
        float t = tanhf(r * (1.0f / 30.0f));
        z_out = 30.0f * t + b_v;
        dzdr_out = 1.0f - t * t;
    } else if constexpr (SOFTCAP_MODE == 3) {
        z_out = r + b_v;
        dzdr_out = 1.0f;
    } else if constexpr (SOFTCAP_MODE == 4) {
        float t = tanhf((r + b_v) * (1.0f / 30.0f));
        z_out = 30.0f * t;
        dzdr_out = 1.0f - t * t;
    } else {
        z_out = r;
        dzdr_out = 1.0f;
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ marginal_bias,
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
    float r_t_overflow = 0.0f;
    float r_c_overflow = 0.0f;
    if (threadIdx.x == 0) {
        if (tgt_i >= SMEM_ELEMS) {
            r_t_overflow = __bfloat162float(row_ptr[tgt_i]);
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            r_c_overflow = __bfloat162float(row_ptr[conj_i]);
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax (8x SFU ILP)
    float m = -1e30f;
    float d = 0.0f;
    #pragma unroll 4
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
            if constexpr (SOFTCAP_MODE > 0) {
                const float4 mb0 = *reinterpret_cast<const float4*>(&marginal_bias[idx]);
                const float4 mb1 = *reinterpret_cast<const float4*>(&marginal_bias[idx + 4]);
                f0.x = softcap_fwd(f0.x, mb0.x);
                f0.y = softcap_fwd(f0.y, mb0.y);
                f1.x = softcap_fwd(f1.x, mb0.z);
                f1.y = softcap_fwd(f1.y, mb0.w);
                f2.x = softcap_fwd(f2.x, mb1.x);
                f2.y = softcap_fwd(f2.y, mb1.y);
                f3.x = softcap_fwd(f3.x, mb1.z);
                f3.y = softcap_fwd(f3.y, mb1.w);
            }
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

    // Zero cold HBM read: fetch r_t (and optional r_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float r_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : r_t_overflow;
        float z_t = (SOFTCAP_MODE > 0) ? softcap_fwd(r_t, marginal_bias[tgt_i]) : r_t;
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float r_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : r_c_overflow;
            float z_c = (SOFTCAP_MODE > 0) ? softcap_fwd(r_c, marginal_bias[conj_i]) : r_c;
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float tgt_sub = scale * (1.0f - b_eff);
    const float conj_sub = scale * b_eff;
    #pragma unroll 4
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
                if constexpr (SOFTCAP_MODE > 0) {
                    const float2 mb2 = *reinterpret_cast<const float2*>(&marginal_bias[c0]);
                    float z0, dz0, z1, dz1;
                    softcap_fwd_grad(f2.x, mb2.x, z0, dz0);
                    softcap_fwd_grad(f2.y, mb2.y, z1, dz1);
                    float g0 = (scale * __expf(z0 - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f)) * dz0;
                    float g1 = (scale * __expf(z1 - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f)) * dz1;
                    out_b2[k] = __floats2bfloat162_rn(g0, g1);
                } else {
                    float g0 = scale * __expf(f2.x - lse) - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                    float g1 = scale * __expf(f2.y - lse) - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
                    out_b2[k] = __floats2bfloat162_rn(g0, g1);
                }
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


def get_dense_bf16_ce_kernel(vocab_size: int, softcap_mode: int = 0):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    sc_mode = int(softcap_mode)
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, vocab_size, sc_mode)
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
            f"constexpr int SOFTCAP_MODE = {sc_mode};\n"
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
            print(f"[warn] SM90 BF16 SMEM CE kernel compile fallback (mode={sc_mode}): {exc}", flush=True)
        _CE_KERNEL_CACHE[key] = None
    return _CE_KERNEL_CACHE[key]


class DenseBF16CEWorkspace:
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM HomoConj-CE + Sharded lm_head."""

    def __init__(
        self, chunk: int, vocab: int, hidden: int, device: torch.device,
        world: int = 1, alloc_wgrad: bool = True, surf_rows=None,
        softcap_mode: int = 0, marginal_bias: torch.Tensor = None,
    ):
        self.chunk = int(chunk)
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.device = device
        self.world = max(1, int(world))
        self.softcap_mode = int(softcap_mode)
        self.head_per_rank = (self.vocab + self.world - 1) // self.world
        self.vocab_pad = self.head_per_rank * self.world
        act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.buf_bf16 = torch.empty((chunk, vocab), dtype=act_dt, device=device)
        self.w_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.ta_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        if marginal_bias is not None:
            self.marginal_bias = marginal_bias.to(device=device, dtype=torch.float32).contiguous()
        else:
            self.marginal_bias = torch.zeros((vocab,), dtype=torch.float32, device=device)
        self.surf_rows = surf_rows.to(device=device, dtype=torch.long) if surf_rows is not None else None
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            self.surf_tmp = (
                torch.empty((vocab, max(1, hidden // 4)), dtype=torch.float32, device=device)
                if self.surf_rows is not None
                else None
            )
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.surf_tmp = None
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        marginal_bias=None,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        sc_mode = ws.softcap_mode
        kern_info = (
            get_dense_bf16_ce_kernel(V, sc_mode)
            if (h.is_cuda and h.dtype == torch.bfloat16)
            else None
        )

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)

        mb_raw = marginal_bias if marginal_bias is not None else ws.marginal_bias
        mb_ptr = (
            mb_raw.detach()
            if (mb_raw.dtype == torch.float32 and mb_raw.is_contiguous() and mb_raw.device == h.device)
            else mb_raw.detach().to(device=h.device, dtype=torch.float32).contiguous()
        )
        want_mb_grad = bool(
            marginal_bias is not None
            and marginal_bias.requires_grad
            and compute_wgrad
            and sc_mode in (3, 4)
        )
        g_mb = torch.zeros((V,), device=h.device, dtype=torch.float32) if want_mb_grad else None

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
                        mb_ptr,
                        wl_c,
                        tl_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                if g_mb is not None:
                    g_mb.add_(buf_c.sum(dim=0, dtype=torch.float32))
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                rf = buf_c.float()
                if sc_mode == 1:
                    u_sig = torch.sigmoid((rf + 5.0) * (1.0 / 7.5))
                    t_sc = None
                    lf = 23.0 * u_sig + mb_ptr
                elif sc_mode == 2:
                    u_sig = None
                    t_sc = torch.tanh(rf * (1.0 / 30.0))
                    lf = 30.0 * t_sc + mb_ptr
                elif sc_mode == 3:
                    u_sig = None
                    t_sc = None
                    lf = rf + mb_ptr
                elif sc_mode == 4:
                    u_sig = None
                    t_sc = torch.tanh((rf + mb_ptr) * (1.0 / 30.0))
                    lf = 30.0 * t_sc
                else:
                    u_sig = None
                    t_sc = None
                    lf = rf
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
                if sc_mode == 1:
                    g_f.mul_((23.0 / 7.5) * u_sig * (1.0 - u_sig))
                elif sc_mode in (2, 4):
                    g_f.mul_(1.0 - t_sc * t_sc)
                if g_mb is not None:
                    g_mb.add_(g_f.sum(dim=0))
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
            if ws.surf_rows is not None:
                LEX.scatter_surface_grad_(ws.gW_fp32, ws.surf_rows, ws.surf_tmp)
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
        ctx.has_g_mb = g_mb is not None
        if g_mb is not None:
            ctx.save_for_backward(gh, g_mb)
        else:
            ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        if ctx.has_g_mb:
            gh, g_mb = ctx.saved_tensors
            g_mb_out = g_mb * go.to(torch.float32)
        else:
            (gh,) = ctx.saved_tensors
            g_mb_out = None
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            g_mb_out,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device, softcap_mode: int = 0) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE (modes 0..4)."""
    sc_req = int(softcap_mode)
    modes = (0, sc_req) if sc_req > 0 else (0,)
    for sc_m in modes:
        if get_dense_bf16_ce_kernel(vocab, sc_m) is None:
            return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    mb = torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 2.5
    mb = mb - mb.mean()
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    w_mean = w.sum()

    for sc_m in modes:
        ws = DenseBF16CEWorkspace(
            512, vocab, hidden, device, world=1,
            softcap_mode=sc_m, marginal_bias=(mb if sc_m > 0 else None),
        )
        for beta_conj in (0.0, 0.10):
            h1 = h.detach().clone().requires_grad_(True)
            mb1 = mb.detach().clone().requires_grad_(sc_m in (3, 4)) if sc_m > 0 else None
            stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
            loss1 = FusedDenseBF16CE.apply(
                h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
                conj if beta_conj > 0.0 else None, beta_conj, True, mb1,
            )
            loss1.backward()

            h2 = h.detach().float().clone().requires_grad_(True)
            W2 = W.detach().float().clone().requires_grad_(True)
            mb2 = mb.detach().float().clone().requires_grad_(sc_m in (3, 4))
            raw2 = h2 @ W2.t()
            if sc_m == 1:
                logits2 = 23.0 * torch.sigmoid((raw2 + 5.0) / 7.5) + mb2
            elif sc_m == 2:
                logits2 = 30.0 * torch.tanh(raw2 / 30.0) + mb2
            elif sc_m == 3:
                logits2 = raw2 + mb2
            elif sc_m == 4:
                logits2 = 30.0 * torch.tanh((raw2 + mb2) / 30.0)
            else:
                logits2 = raw2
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
            gmb_ok = True
            if sc_m in (3, 4):
                gmb_rel = float((mb1.grad - mb2.grad).norm() / mb2.grad.norm().clamp(min=1e-8))
                gmb_ok = (gmb_rel < 2.5e-2)
            if not (l_err < 2e-2 and a_err < 4e-1 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2 and gmb_ok):
                return False
    return True
