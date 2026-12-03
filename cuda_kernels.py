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

#if USE_SOFTCAP == 1
__device__ __forceinline__ float _softcap_fwd(float raw) {
    return SOFTCAP_VAL * tanhf(raw * (1.0f / SOFTCAP_VAL));
}

__device__ __forceinline__ void _softcap_fwd_deriv(float raw, float &c, float &dc) {
    float t = tanhf(raw * (1.0f / SOFTCAP_VAL));
    c = SOFTCAP_VAL * t;
    dc = 1.0f - t * t;
}
#elif USE_SOFTCAP == 2
__device__ __forceinline__ float _softcap_fwd(float raw) {
    float arg = fminf(fmaxf(-(raw + 5.0f) * (1.0f / 7.5f), -80.0f), 80.0f);
    return 23.0f / (1.0f + __expf(arg));
}

__device__ __forceinline__ void _softcap_fwd_deriv(float raw, float &c, float &dc) {
    float arg = fminf(fmaxf(-(raw + 5.0f) * (1.0f / 7.5f), -80.0f), 80.0f);
    float s = 1.0f / (1.0f + __expf(arg));
    c = 23.0f * s;
    dc = (23.0f / 7.5f) * s * (1.0f - s);
}
#endif

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ logits_and_grad,
    const float* __restrict__ head_bias,
    const int64_t* __restrict__ targets,
    const int64_t* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ ta_mask,
    const float* __restrict__ inv_n_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ z_coeff_ptr,
    const float* __restrict__ ls_nonargs_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses,
    float* __restrict__ raw_nll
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
            raw_nll[row] = 0.0f;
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
#if USE_SOFTCAP > 0
            z_t_overflow = _softcap_fwd(z_t_overflow);
#endif
#if HAS_BIAS
            z_t_overflow += head_bias[tgt_i];
#endif
        }
        if (has_conj && conj_i >= SMEM_ELEMS) {
            z_c_overflow = __bfloat162float(row_ptr[conj_i]);
#if USE_SOFTCAP > 0
            z_c_overflow = _softcap_fwd(z_c_overflow);
#endif
#if HAS_BIAS
            z_c_overflow += head_bias[conj_i];
#endif
        }
    }

    extern __shared__ __nv_bfloat16 smem[];

    // Pass 1: 128-bit HBM -> SMEM + branchless 8-wide vector-max online softmax (8x SFU ILP) + z_sum
    float m = -1e30f;
    float d = 0.0f;
    float z_sum = 0.0f;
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
#if USE_SOFTCAP > 0
            f0.x = _softcap_fwd(f0.x); f0.y = _softcap_fwd(f0.y);
            f1.x = _softcap_fwd(f1.x); f1.y = _softcap_fwd(f1.y);
            f2.x = _softcap_fwd(f2.x); f2.y = _softcap_fwd(f2.y);
            f3.x = _softcap_fwd(f3.x); f3.y = _softcap_fwd(f3.y);
#endif
#if HAS_BIAS
            float4 hb0 = *reinterpret_cast<const float4*>(&head_bias[idx]);
            float4 hb1 = *reinterpret_cast<const float4*>(&head_bias[idx + 4]);
            f0.x += hb0.x; f0.y += hb0.y;
            f1.x += hb0.z; f1.y += hb0.w;
            f2.x += hb1.x; f2.y += hb1.y;
            f3.x += hb1.z; f3.y += hb1.w;
#endif
            z_sum += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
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
    __shared__ float warp_z[NUM_WARPS];

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_o = __shfl_down_sync(0xFFFFFFFF, m, offset);
        float d_o = __shfl_down_sync(0xFFFFFFFF, d, offset);
        float z_o = __shfl_down_sync(0xFFFFFFFF, z_sum, offset);
        float m_new = fmaxf(m, m_o);
        float s0 = (d == 0.0f) ? 0.0f : (d * __expf(m - m_new));
        float s1 = (d_o == 0.0f) ? 0.0f : (d_o * __expf(m_o - m_new));
        d = s0 + s1;
        m = m_new;
        z_sum += z_o;
    }
    if (lane_id == 0) {
        warp_m[warp_id] = m;
        warp_d[warp_id] = d;
        warp_z[warp_id] = z_sum;
    }
    __syncthreads();

    float block_m = warp_m[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        block_m = fmaxf(block_m, warp_m[w]);
    }
    float block_d = 0.0f;
    float block_z = 0.0f;
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; w++) {
        float dw = warp_d[w];
        if (dw > 0.0f) {
            block_d += dw * __expf(warp_m[w] - block_m);
        }
        block_z += warp_z[w];
    }
    const float lse = block_m + __logf(block_d);

    const float z_coeff = *z_coeff_ptr;
    const float ls_eff = (ta_i == 0.0f) ? (*ls_nonargs_ptr) : 0.0f;

    // Zero cold HBM read: fetch z_t (and optional z_c) straight from SMEM after __syncthreads()!
    if (threadIdx.x == 0) {
        float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
        if (tgt_i < SMEM_ELEMS) {
#if USE_SOFTCAP > 0
            z_t = _softcap_fwd(z_t);
#endif
#if HAS_BIAS
            z_t += head_bias[tgt_i];
#endif
        }
        float nll_t = lse - z_t;
        float nll_hard = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            if (conj_i < SMEM_ELEMS) {
#if USE_SOFTCAP > 0
                z_c = _softcap_fwd(z_c);
#endif
#if HAS_BIAS
                z_c += head_bias[conj_i];
#endif
            }
            nll_hard = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        float nll_eff = (ls_eff > 0.0f)
            ? ((1.0f - ls_eff) * nll_hard + ls_eff * (lse - block_z * (1.0f / (float)VOCAB_SIZE)))
            : nll_hard;
        float z_pen = (z_coeff > 0.0f) ? (z_coeff * lse * lse) : 0.0f;
        w_losses[row] = w_i * (nll_eff + z_pen);
        ta_losses[row] = ta_i * nll_t;
        raw_nll[row] = nll_t;
    }

    const float scale = w_i * (*inv_n_ptr);
    const float p_scale = (z_coeff > 0.0f) ? (scale * (1.0f + 2.0f * z_coeff * lse)) : scale;
    const float uni_sub = scale * (ls_eff * (1.0f / (float)VOCAB_SIZE));
    const float tgt_sub = scale * (1.0f - ls_eff) * (1.0f - b_eff);
    const float conj_sub = scale * (1.0f - ls_eff) * b_eff;
    #pragma unroll 8
    for (int i = 0; i < NUM_LOADS; i++) {
        int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
        if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
            U4BF16 u = (idx < SMEM_ELEMS)
                ? *reinterpret_cast<const U4BF16*>(&smem[idx])
                : *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#if HAS_BIAS
            float4 hb0 = *reinterpret_cast<const float4*>(&head_bias[idx]);
            float4 hb1 = *reinterpret_cast<const float4*>(&head_bias[idx + 4]);
            float hb_arr[8] = {hb0.x, hb0.y, hb0.z, hb0.w, hb1.x, hb1.y, hb1.z, hb1.w};
#endif
            U4BF16 out_u;
            __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 f2 = __bfloat1622float2(b2[k]);
                int c0 = idx + 2 * k;
#if USE_SOFTCAP > 0
                float cap0, dc0, cap1, dc1;
                _softcap_fwd_deriv(f2.x, cap0, dc0);
                _softcap_fwd_deriv(f2.y, cap1, dc1);
#if HAS_BIAS
                float z0 = cap0 + hb_arr[2 * k];
                float z1 = cap1 + hb_arr[2 * k + 1];
#else
                float z0 = cap0;
                float z1 = cap1;
#endif
                float g0 = (p_scale * __expf(z0 - lse) - uni_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f)) * dc0;
                float g1 = (p_scale * __expf(z1 - lse) - uni_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f)) * dc1;
#else
#if HAS_BIAS
                float z0 = f2.x + hb_arr[2 * k];
                float z1 = f2.y + hb_arr[2 * k + 1];
#else
                float z0 = f2.x;
                float z1 = f2.y;
#endif
                float g0 = p_scale * __expf(z0 - lse) - uni_sub - ((c0 == tgt_i) ? tgt_sub : 0.0f) - ((c0 == conj_i) ? conj_sub : 0.0f);
                float g1 = p_scale * __expf(z1 - lse) - uni_sub - (((c0 + 1) == tgt_i) ? tgt_sub : 0.0f) - (((c0 + 1) == conj_i) ? conj_sub : 0.0f);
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


def parse_softcap_mode(mode: str):
    m = str(mode or "none").lower().strip()
    if m == "pre_tanh30":
        return 1, 30.0
    if m == "pre_tanh20":
        return 1, 20.0
    if m == "post_asym23":
        return 2, 23.0
    return 0, 30.0


def apply_logit_softcap(raw_w: torch.Tensor, head_bias=None, softcap_mode: str = "none") -> torch.Tensor:
    """Exact reference FP32 logit softcap + optional head_bias matching SM90 FusedDenseBF16CE."""
    sc_flag, cap_val = parse_softcap_mode(softcap_mode)
    x = raw_w.float()
    hb = head_bias.float() if head_bias is not None else None
    if sc_flag == 1:
        z = cap_val * torch.tanh(x * (1.0 / cap_val))
        return (z + hb) if hb is not None else z
    if sc_flag == 2:
        raw = (x + hb) if hb is not None else x
        return 23.0 * torch.sigmoid(((raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
    return (x + hb) if hb is not None else x


def get_dense_bf16_ce_kernel(vocab_size: int, softcap_mode: str = "none", has_bias: bool = False):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj-CE (+ Softcap + LS) kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    sc_flag, cap_val = parse_softcap_mode(softcap_mode)
    bias_flag = 1 if bool(has_bias) else 0
    key = (dev_idx, vocab_size, sc_flag, cap_val, bias_flag)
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
            f"#define SOFTCAP_VAL {cap_val:.1f}f\n"
            f"#define HAS_BIAS {bias_flag}\n"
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


def compose_surface_matrix(W_raw: torch.Tensor, owners_4v: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """Composes 4-channel morphological DualSurface matrix [V, D] from raw owner table [V, D].

    Channel splits: [0:D/2] private, [D/2:3D/4] stem, [3D/4:7D/8] prefix3, [7D/8:D] suffix3.
    """
    V, D = W_raw.shape
    assert D % 8 == 0, f"DualSurface requires D % 8 == 0, got D={D}"
    d0 = D // 2
    d1 = D // 4
    d2 = D // 8
    c1 = d0 + d1
    c2 = c1 + d2
    if out is None:
        out = torch.empty_like(W_raw)
    out[:, :d0].copy_(W_raw[:, :d0])
    out[:, d0:c1].copy_(W_raw[owners_4v[1], d0:c1])
    out[:, c1:c2].copy_(W_raw[owners_4v[2], c1:c2])
    out[:, c2:D].copy_(W_raw[owners_4v[3], c2:D])
    return out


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
        self.raw_nll = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.z_coeff_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.ls_nonargs_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_bias_fp32 = torch.zeros((1,), dtype=torch.float32, device=device)
        if alloc_wgrad:
            self.gW_fp32_pad = torch.zeros((self.vocab_pad, hidden), dtype=torch.float32, device=device)
            self.gW_fp32 = self.gW_fp32_pad[:self.vocab]
            self.gW_surf_tmp = None
        else:
            self.gW_fp32_pad = None
            self.gW_fp32 = None
            self.gW_surf_tmp = None
        self.W_surf_buf = None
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
        z_loss_coeff: float = 0.0, tok_nll_out=None, surf_owners=None,
        grad_scale: float = 1.0, accum_wgrad: bool = False, launch_rs: bool = True,
        bias_bf16=None, gb_fp32=None, ls_nonargs: float = 0.0,
        softcap_mode: str = "none", bias_fp32=None,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        sc_flag, cap_val = parse_softcap_mode(softcap_mode)
        hb_f32 = bias_fp32 if bias_fp32 is not None else (bias_bf16.float().contiguous() if (sc_flag == 1 and bias_bf16 is not None) else None)
        use_kernel_bias = (sc_flag == 1) and (hb_f32 is not None)
        can_use_kern = (h.is_cuda and h.dtype == torch.bfloat16) and not (sc_flag == 1 and gb_fp32 is not None)
        kern_info = (
            get_dense_bf16_ce_kernel(V, softcap_mode=softcap_mode, has_bias=use_kernel_bias)
            if can_use_kern
            else None
        )
        kern_bias_arg = hb_f32 if use_kernel_bias else ws.dummy_bias_fp32

        if w_work is not None:
            w_work.wait()
        inv_w = float(grad_scale) / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)
        z_c_val = float(z_loss_coeff) if float(z_loss_coeff) > 0.0 else 0.0
        ws.z_coeff_buf.fill_(z_c_val)
        ls_val = max(0.0, min(0.5, float(ls_nonargs)))
        ws.ls_nonargs_buf.fill_(ls_val)

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and (not accum_wgrad) and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        if surf_owners is not None:
            if ws.W_surf_buf is None or ws.W_surf_buf.shape != (V, D) or ws.W_surf_buf.dtype != W_bf16.dtype:
                ws.W_surf_buf = torch.empty((V, D), dtype=W_bf16.dtype, device=W_bf16.device)
            if not accum_wgrad:
                compose_surface_matrix(W_bf16, surf_owners, out=ws.W_surf_buf)
            W_use = ws.W_surf_buf
        else:
            W_use = W_bf16
        W_t = W_use.t()
        for i in range(0, N, chunk):
            m = min(chunk, N - i)
            hc = h[i:i + m]
            buf_c = ws.buf_bf16[:m]
            wl_c = ws.w_losses[:m]
            tl_c = ws.ta_losses[:m]
            rn_c = ws.raw_nll[:m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]

            if bias_bf16 is not None and sc_flag != 1:
                torch.addmm(bias_bf16, hc, W_t, out=buf_c)
            else:
                torch.mm(hc, W_t, out=buf_c)
            if kern_info is not None:
                kern, smem_elems = kern_info
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        kern_bias_arg,
                        tgt[i:i + m],
                        ct_c,
                        w[i:i + m],
                        a_mask[i:i + m],
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.z_coeff_buf,
                        ws.ls_nonargs_buf,
                        wl_c,
                        tl_c,
                        rn_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                if tok_nll_out is not None:
                    tok_nll_out[i:i + m].copy_(rn_c)
                if gb_fp32 is not None:
                    gb_fp32.add_(buf_c.float().sum(dim=0))
            else:
                tc = tgt[i:i + m]
                wc = w[i:i + m]
                ac = a_mask[i:i + m]
                raw_f = buf_c.float()
                if sc_flag == 1:
                    t_c = torch.tanh(raw_f * (1.0 / cap_val))
                    lf = cap_val * t_c
                    if hb_f32 is not None:
                        lf = lf + hb_f32
                    dc_f = 1.0 - t_c * t_c
                elif sc_flag == 2:
                    s_c = torch.sigmoid(((raw_f + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
                    lf = 23.0 * s_c
                    dc_f = (23.0 / 7.5) * s_c * (1.0 - s_c)
                else:
                    lf = raw_f
                    dc_f = None
                lse = torch.logsumexp(lf, dim=-1)
                logp = lf - lse[:, None]
                nll_t = F.nll_loss(logp, tc, reduction="none")
                p_f = logp.exp()
                if z_c_val > 0.0:
                    g_f = p_f * (1.0 + 2.0 * z_c_val * lse)[:, None]
                else:
                    g_f = p_f
                ls_row = torch.where(ac == 0.0, torch.full_like(ac, ls_val), torch.zeros_like(ac)) if ls_val > 0.0 else None
                if ls_row is not None:
                    g_f = g_f - (ls_row / float(V))[:, None]
                    one_m_ls = (1.0 - ls_row)[:, None]
                else:
                    one_m_ls = None
                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_hard = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    tgt_sub = torch.where(has_c, -(1.0 - b_conj_val), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -b_conj_val, 0.0).unsqueeze(1)
                    if one_m_ls is not None:
                        tgt_sub = tgt_sub * one_m_ls
                        conj_sub = conj_sub * one_m_ls
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                    g_f.scatter_add_(1, ct_safe[:, None], conj_sub)
                else:
                    nll_hard = nll_t
                    tgt_sub = -one_m_ls if one_m_ls is not None else torch.full((m, 1), -1.0, device=lf.device, dtype=torch.float32)
                    g_f.scatter_add_(1, tc[:, None], tgt_sub)
                if ls_row is not None:
                    nll_eff = (1.0 - ls_row) * nll_hard + ls_row * (-logp.mean(dim=-1))
                else:
                    nll_eff = nll_hard
                if z_c_val > 0.0:
                    nll_eff = nll_eff + z_c_val * (lse * lse)
                loss = loss + (nll_eff * wc).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                if tok_nll_out is not None:
                    tok_nll_out[i:i + m].copy_(nll_t.detach())
                g_f.mul_((wc * inv_w)[:, None])
                if gb_fp32 is not None and sc_flag == 1:
                    gb_fp32.add_(g_f.sum(dim=0))
                if dc_f is not None:
                    g_f.mul_(dc_f)
                buf_c.copy_(g_f.to(buf_c.dtype))
                if gb_fp32 is not None and sc_flag != 1:
                    gb_fp32.add_(buf_c.float().sum(dim=0))

            torch.mm(buf_c, W_use, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0 and (not accum_wgrad):
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad and launch_rs:
            if surf_owners is not None:
                d0 = D // 2
                d1 = D // 4
                d2 = D // 8
                c1 = d0 + d1
                c2 = c1 + d2
                if ws.gW_surf_tmp is None or ws.gW_surf_tmp.shape != (V, D - d0):
                    ws.gW_surf_tmp = torch.empty((V, D - d0), dtype=torch.float32, device=h.device)
                ws.gW_surf_tmp.zero_()
                ws.gW_surf_tmp[:, :d1].index_add_(0, surf_owners[1], ws.gW_fp32[:, d0:c1])
                ws.gW_surf_tmp[:, d1:d1 + d2].index_add_(0, surf_owners[2], ws.gW_fp32[:, c1:c2])
                ws.gW_surf_tmp[:, d1 + d2:].index_add_(0, surf_owners[3], ws.gW_fp32[:, c2:D])
                ws.gW_fp32[:, d0:D].copy_(ws.gW_surf_tmp)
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
            None, None, None, None, None, None,
            None, None, None, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device, softcap_mode: str = "none") -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj-CE + Softcap + Non-Args LS."""
    sc_flag, _ = parse_softcap_mode(softcap_mode)
    if get_dense_bf16_ce_kernel(vocab, softcap_mode=softcap_mode, has_bias=(sc_flag == 1)) is None:
        return False
    gen = torch.Generator(device=device).manual_seed(12345)
    N = 1024
    h = torch.randn((N, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.5
    W = torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    hb_f32 = (torch.randn((vocab,), generator=gen, device=device, dtype=torch.float32) * 2.5 - 8.0).contiguous()
    hb_bf16 = hb_f32.to(torch.bfloat16).contiguous()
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

    for beta_conj, z_coeff, ls_nonargs in ((0.0, 0.0, 0.0), (0.10, 0.0, 0.0), (0.0, 0.0, 0.25), (0.10, 0.0, 0.25)):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        raw_out = torch.zeros((N,), device=device, dtype=torch.float32)
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
            z_coeff, raw_out, None, 1.0, False, True, hb_bf16, None, ls_nonargs,
            softcap_mode, hb_f32,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = apply_logit_softcap(h2 @ W2.t(), hb_f32, softcap_mode=softcap_mode)
        lse2 = torch.logsumexp(logits2, dim=-1)
        logp2 = logits2 - lse2[:, None]
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll_hard2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll_hard2 = nll_t2
        if ls_nonargs > 0.0:
            ls_r2 = torch.where(a_mask == 0.0, torch.full_like(a_mask, ls_nonargs), torch.zeros_like(a_mask))
            nll2 = (1.0 - ls_r2) * nll_hard2 + ls_r2 * (-logp2.mean(dim=-1))
        else:
            nll2 = nll_hard2
        if z_coeff > 0.0:
            nll2 = nll2 + z_coeff * (lse2 * lse2)
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
            return False
    return True
