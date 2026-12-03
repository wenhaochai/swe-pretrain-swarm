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

#if USE_SOFTCAP
__device__ __forceinline__ float _softcap_fwd(float raw) {
    float arg = -(raw + 5.0f) * (1.0f / 7.5f);
    arg = fminf(fmaxf(arg, -80.0f), 80.0f);
    return 23.0f / (1.0f + __expf(arg));
}
__device__ __forceinline__ void _softcap_fwd_deriv(float raw, float &c, float &dc) {
    float arg = -(raw + 5.0f) * (1.0f / 7.5f);
    arg = fminf(fmaxf(arg, -80.0f), 80.0f);
    float s = 1.0f / (1.0f + __expf(arg));
    c = 23.0f * s;
    dc = (23.0f / 7.5f) * s * (1.0f - s);
}
#endif

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ conf_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ conf_beta_ptr,
    const float* __restrict__ z_loss_c_ptr,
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
    const float conf_b = (*conf_beta_ptr) * conf_mask[row];
    const float z_c = *z_loss_c_ptr;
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
#if USE_SOFTCAP
            z_t_overflow = _softcap_fwd(z_t_overflow);
#endif
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            z_c_overflow = __bfloat162float(row_ptr[conj_i]);
#if USE_SOFTCAP
            z_c_overflow = _softcap_fwd(z_c_overflow);
#endif
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax + shifted entropy (edz)
    float m = -1e30f;
    float d = 0.0f;
    float edz = 0.0f;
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
#if USE_SOFTCAP
            f0.x = _softcap_fwd(f0.x); f0.y = _softcap_fwd(f0.y);
            f1.x = _softcap_fwd(f1.x); f1.y = _softcap_fwd(f1.y);
            f2.x = _softcap_fwd(f2.x); f2.y = _softcap_fwd(f2.y);
            f3.x = _softcap_fwd(f3.x); f3.y = _softcap_fwd(f3.y);
#endif
            float mv = fmaxf(
                fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
                fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y))
            );
            float m_new = fmaxf(m, mv);
            if (d == 0.0f) {
                d = 0.0f;
                edz = 0.0f;
            } else {
                float dm = m - m_new;
                float sd = __expf(dm);
                if (conf_b > 0.0f) {
                    edz = sd * (edz + dm * d);
                }
                d = d * sd;
            }
            float dz0x = f0.x - m_new, dz0y = f0.y - m_new;
            float dz1x = f1.x - m_new, dz1y = f1.y - m_new;
            float dz2x = f2.x - m_new, dz2y = f2.y - m_new;
            float dz3x = f3.x - m_new, dz3y = f3.y - m_new;
            float e0x = __expf(dz0x), e0y = __expf(dz0y);
            float e1x = __expf(dz1x), e1y = __expf(dz1y);
            float e2x = __expf(dz2x), e2y = __expf(dz2y);
            float e3x = __expf(dz3x), e3y = __expf(dz3y);
            d += (e0x + e0y) + (e1x + e1y) + (e2x + e2y) + (e3x + e3y);
            if (conf_b > 0.0f) {
                edz += (e0x * dz0x + e0y * dz0y)
                     + (e1x * dz1x + e1y * dz1y)
                     + (e2x * dz2x + e2y * dz2y)
                     + (e3x * dz3x + e3y * dz3y);
            }
            m = m_new;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    __shared__ float warp_m[NUM_WARPS];
    __shared__ float warp_d[NUM_WARPS];
    __shared__ float warp_edz[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float edz_o = __shfl_down_sync(0xFFFFFFFF, edz, offset);
        float m_new = fmaxf(m, m_o);
        float dm0 = m - m_new;
        float dm1 = m_o - m_new;
        float s0 = (d == 0.0f) ? 0.0f : __expf(dm0);
        float s1 = (d_o == 0.0f) ? 0.0f : __expf(dm1);
        if (conf_b > 0.0f) {
            float e0 = (d == 0.0f) ? 0.0f : s0 * (edz + dm0 * d);
            float e1 = (d_o == 0.0f) ? 0.0f : s1 * (edz_o + dm1 * d_o);
            edz = e0 + e1;
        }
        d = (d == 0.0f ? 0.0f : d * s0) + (d_o == 0.0f ? 0.0f : d_o * s1);
        m = m_new;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_edz[warp_id] = edz;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    float block_edz = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            float dm = warp_m[w] - block_m;
            float sw = __expf(dm);
            block_d += dw * sw;
            if (conf_b > 0.0f) {
                block_edz += sw * (warp_edz[w] + dm * dw);
            }
        }
    }
    const float log_d = __logf(block_d);
    const float lse = block_m + log_d;
    const float H = (conf_b > 0.0f) ? (log_d - block_edz / block_d) : 0.0f;

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
#if USE_SOFTCAP
        if (tgt_i < SMEM_ELEMS) z_t = _softcap_fwd(z_t);
#endif
        float nll_t = lse - z_t;
        float nll_eff = nll_t;
        if (has_conj) {
            float z_cv = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
#if USE_SOFTCAP
            if (conj_i < SMEM_ELEMS) z_cv = _softcap_fwd(z_cv);
#endif
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_cv);
        }
        float row_loss = nll_eff - conf_b * H + z_c * (lse * lse);
        w_losses[row] = w_i * row_loss;
        ta_losses[row] = ta_i * nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float tgt_sub = scale * (1.0f - b_eff);
    const float conj_sub = scale * b_eff;
    const float base_p_mult = 1.0f + 2.0f * z_c * lse;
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
#if USE_SOFTCAP
                float cap0, dc0, cap1, dc1;
                _softcap_fwd_deriv(f2.x, cap0, dc0);
                _softcap_fwd_deriv(f2.y, cap1, dc1);
                float d0 = cap0 - lse;
                float d1 = cap1 - lse;
                float p0 = __expf(d0);
                float p1 = __expf(d1);
                float m0 = base_p_mult + conf_b * (d0 + H);
                float m1 = base_p_mult + conf_b * (d1 + H);
                float g0 = (scale * p0 * m0 - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f)) * dc0;
                float g1 = (scale * p1 * m1 - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f)) * dc1;
#else
                float d0 = f2.x - lse;
                float d1 = f2.y - lse;
                float p0 = __expf(d0);
                float p1 = __expf(d1);
                float m0 = base_p_mult + conf_b * (d0 + H);
                float m1 = base_p_mult + conf_b * (d1 + H);
                float g0 = scale * p0 * m0 - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = scale * p1 * m1 - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
#endif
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


def get_dense_bf16_ce_kernel(vocab_size: int, use_softcap: bool = False):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE kernel (+ optional softcap)."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    sc_flag = 1 if bool(use_softcap) else 0
    key = (dev_idx, vocab_size, sc_flag)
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
            f"#define USE_SOFTCAP {sc_flag}\n"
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
        world: int = 1, alloc_wgrad: bool = True, surf_rows=None,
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
        self.conf_beta_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_loss_c_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_ones = torch.ones((chunk,), dtype=torch.float32, device=device)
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`.

    Overlaps `lm_head` FP32 `reduce_scatter_tensor` (58.7 MB ring traffic vs 117.4 MB `all_reduce`) 100%
    with the entire 12-layer GAU trunk backward! Also supports `compute_wgrad=False` for detached-head TF-MTP.
    """

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        ls_eps: float = 0.0, ls_all_tokens: bool = False,
        conf_beta: float = 0.0, z_loss_c: float = 0.0, conf_mask=None,
        use_softcap: bool = False, head_bias_bf16=None, g_hb_fp32=None,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        use_sc = bool(use_softcap)
        kern_info = get_dense_bf16_ce_kernel(V, use_softcap=use_sc) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        conf_b_val = max(0.0, float(conf_beta))
        ws.conf_beta_buf.fill_(conf_b_val)
        z_c_val = max(0.0, float(z_loss_c))
        ws.z_loss_c_buf.fill_(z_c_val)
        ls_val = max(0.0, min(0.5, float(ls_eps)))

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        if compute_wgrad and g_hb_fp32 is not None:
            g_hb_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        if ls_val > 0.0 and N > 0:
            w_bar = W_bf16.float().mean(dim=0)
            ah_sum = torch.zeros((D,), device=h.device, dtype=torch.float32) if compute_wgrad else None
        else:
            w_bar = None
            ah_sum = None

        W_t = W_bf16.t()
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]
            cm_c = conf_mask[i:i + m] if (conf_b_val > 0.0 and conf_mask is not None) else ws.dummy_ones[:m]

            torch.mm(hc, W_t, out=buf_c)
            if head_bias_bf16 is not None:
                buf_c.add_(head_bias_bf16.unsqueeze(0))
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
                        cm_c,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.conf_beta_buf,
                        ws.z_loss_c_buf,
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
                lf_raw = buf_c.float()
                if use_sc:
                    s_sc = torch.sigmoid(((lf_raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
                    lf = 23.0 * s_sc
                    dc_sc = (23.0 / 7.5) * s_sc * (1.0 - s_sc)
                else:
                    lf = lf_raw
                    dc_sc = None
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse.unsqueeze(1)
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                if conf_b_val > 0.0 or z_c_val > 0.0:
                    if conf_b_val > 0.0:
                        cb_vec = conf_b_val * cm_c
                        H_f = -(p_f * logp).sum(dim=-1)
                        mult = (1.0 + 2.0 * z_c_val * lse).unsqueeze(1) + cb_vec.unsqueeze(1) * (logp + H_f.unsqueeze(1))
                    else:
                        cb_vec = None
                        H_f = None
                        mult = (1.0 + 2.0 * z_c_val * lse).unsqueeze(1)
                    g_f = p_f * mult
                else:
                    cb_vec = None
                    H_f = None
                    g_f = p_f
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
                row_loss = nll_eff
                if H_f is not None:
                    row_loss = row_loss - cb_vec * H_f
                if z_c_val > 0.0:
                    row_loss = row_loss + z_c_val * (lse * lse)
                loss = loss + (row_loss * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                g_f.mul_((wc * inv_w)[:, None])
                if dc_sc is not None:
                    g_f.mul_(dc_sc)
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if g_hb_fp32 is not None:
                    g_hb_fp32.add_(buf_c.float().sum(dim=0))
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

            # Exact O(ND) zero-sync uniform label smoothing (on a_mask > 0, or all weighted tokens if ls_all_tokens):
            # L_LS = L_base + eps * (<q_t, z_t> - z_bar_t), exact for both value and (dL/dh, dL/dW).
            if ls_val > 0.0:
                tc_ls = tgt[i:i + m]
                ls_mask = (w[i:i + m] > 0.0) if ls_all_tokens else (a_mask[i:i + m] > 0.0)
                alpha_raw = w[i:i + m] * ls_mask.to(torch.float32) * ls_val
                alpha = alpha_raw * inv_w
                hc_f = hc.float()
                qW = W_bf16.index_select(0, tc_ls).float()
                if b_conj_val > 0.0 and conj_tgt is not None:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc_ls)
                    b_t = torch.where(has_c, b_conj_val, 0.0)
                    cs = ct_c.clamp(min=0, max=V - 1)
                    qW = (1.0 - b_t).unsqueeze(1) * qW + b_t.unsqueeze(1) * W_bf16.index_select(0, cs).float()
                else:
                    b_t = None
                    cs = None
                qW_diff = qW - w_bar.unsqueeze(0)
                loss = loss + (alpha_raw * (hc_f * qW_diff).sum(dim=-1)).sum()
                gh[i:i + m].add_((alpha.unsqueeze(1) * qW_diff).to(gh.dtype))
                if compute_wgrad:
                    if b_t is not None:
                        ws.gW_fp32.index_add_(0, tc_ls, hc_f * (alpha * (1.0 - b_t)).unsqueeze(1))
                        ws.gW_fp32.index_add_(0, cs, hc_f * (alpha * b_t).unsqueeze(1))
                    else:
                        ws.gW_fp32.index_add_(0, tc_ls, hc_f * alpha.unsqueeze(1))
                    ah_sum.add_(alpha @ hc_f)

        if compute_wgrad:
            if ah_sum is not None:
                ws.gW_fp32.sub_(ah_sum.unsqueeze(0) * (1.0 / float(V)))
            if ws.surf_rows is not None:
                LEX.scatter_surface_grad_(ws.gW_fp32, ws.surf_rows, ws.surf_tmp)
            if ws.vocab_pad > V:
                ws.gW_fp32_pad[V:].zero_()

            if head_works_list is not None and ws.world > 1 and dist.is_initialized() and dist.get_world_size() > 1:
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
            None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device, use_softcap: bool = False) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE (+ softcap + head_bias)."""
    use_sc = bool(use_softcap)
    if get_dense_bf16_ce_kernel(vocab, use_softcap=use_sc) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    hb = torch.randn((vocab,), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    tgt = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj = torch.randint(0, vocab, (N,), generator=gen, device=device, dtype=torch.long)
    conj[::3] = -1
    conj[1::7] = tgt[1::7]
    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    cmask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.35).float()
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for beta_conj, ls_eps, conf_beta, z_loss_c, use_cmask, use_hb in (
        (0.0, 0.0, 0.0, 0.0, False, False),
        (0.0, 0.0, 0.0, 0.0, False, True),
        (0.10, 0.0, 0.0, 0.0, False, True),
        (0.10, 0.0, 0.12, 1e-4, True, True),
    ):
        h1 = h.detach().clone().requires_grad_(True)
        g_hb1 = torch.zeros((vocab,), device=device, dtype=torch.float32) if use_hb else None
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True, ls_eps, False, conf_beta, z_loss_c,
            cmask if use_cmask else None, use_sc, hb if use_hb else None, g_hb1,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        hb2 = hb.detach().float().clone().requires_grad_(True) if use_hb else None
        logits2_raw = h2 @ W2.t() + (hb2.unsqueeze(0) if hb2 is not None else 0.0)
        logits2 = 23.0 * torch.sigmoid(((logits2_raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0)) if use_sc else logits2_raw
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2.unsqueeze(1)
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        if ls_eps > 0.0:
            eps_vec = ls_eps * (a_mask > 0.0).float()
            nll2 = (1.0 - eps_vec) * nll2 + eps_vec * (-logp2.mean(dim=-1))
        if conf_beta > 0.0:
            H2 = -(logp2.exp() * logp2).sum(dim=-1)
            cb2 = conf_beta * (cmask if use_cmask else 1.0)
            nll2 = nll2 - cb2 * H2
        if z_loss_c > 0.0:
            nll2 = nll2 + z_loss_c * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        gb_rel = float((g_hb1 - hb2.grad).norm() / hb2.grad.norm().clamp(min=1e-8)) if use_hb else 0.0
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2 and gb_rel < 2e-2):
            return False
    return True
