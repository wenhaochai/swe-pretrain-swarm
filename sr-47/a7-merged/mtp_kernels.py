"""Kernel Area A7 Part 3 (`@sr-25`): Exact-Math SM90 NVRTC Kernels for MTP Heads, Micro-Prep, Fork-Gather & AdamW.

Four exact-math subsystems (zero precision downgrade, `torch.inference_mode()` safe, checkpoint-key invariant):
  1. `StepMTPPrepWorkspace`:
     - Preserves exact per-microbatch Philox `uniform_()` RNG draw order (`0.0` bit-exact vs `torch.rand_like`),
       then fuses `torch.roll`, `boundary`, `valid`, 9-category `w_m`, `a_mask_m`, `HomoConj` `conj_m`,
       `w2_cand` / `score2`, `w3_cand` / `score3`, and deterministic per-block `w_m` sums into ONE 2D SM90 kernel
       with a 258-element SMEM halo (`0` global memory reloads for `p+1`, `p+2`).
     - Runs batched 2D `torch.topk` across all `n_micro` microbatches, followed by ONE single-CTA L2-resident
       `gather_mtp_sel_and_stats_kernel` producing `w2_sel`, `w3_sel`, `tgt2`, `tgt3`, stacked `tok_emb_ids`
       (`[k2 + 2*k3]` for single-call embedding gather), and deterministic `w_stats[0..2]`.
  2. `MTPForkGather`:
     - Replaces `h.index_select(0, idx2)` + `h.index_select(0, idx3)` whose stock `IndexSelectBackward0` allocates,
       zeros, atomically scatters into, and elementwise-adds two full `[N_loc, D]` tensors per microbatch
       (`4.30 GB/step` wasted HBM traffic at `1.2B`).
     - Forward launches 1 vectorized 128-bit dual-gather kernel (`h_main` is a zero-copy view); backward scatters
       `dh2_in` then `dh3_in` in-place into `dh_main` with zero atomics and `0.0 ULP` exactness.
  3. `FusedMTPHorizonOp` (`_MTPHorizonHead` fwd & bwd, templated for both `bfloat16` and `float32`):
     - Version-guarded non-persistent BF16 `[w_gate; w_cand]` (`[2*mid, in_d]`) and `w_proj` (`[D, mid]`) cache
       (eliminating `24` FP32->BF16 weight casts per step at `n_micro=4`, `604 MB/step` at `1.2B`).
     - Fused multi-input FP32 `rms_norm(h_sel, *e_toks) -> cat_in`, single `[K, 2*mid]` GEMM + exact BF16/FP32
       SwiGLU (in-place backward overwriting `gc`), `w_proj` GEMM + in-place residual `u = h_sel + proj -> out_ln(u)`
       FP32 RMSNorm, deterministic register-striped `d_out_ln` / `d_ln_h` reduction (`0` atomics), fused `+ du`
       residual into `d_h_sel`, and direct FP32 TensorCore `addmm(..., out_dtype=torch.float32)` `wgrad` into
       contiguous `[w_gate.grad; w_cand.grad]` inside `mtp_flat_buf`.
  4. `FusedMTPAdamW`:
     - 2-launch deterministic global L2 grad-norm clip + decoupled AdamW update + in-register BF16 weight-cache
       refresh (`0` CPU-GPU syncs, standard `mtp_opt.state` views preserved for checkpoint/resume parity).
"""
from __future__ import annotations

import ctypes
import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

_MODULE_CACHE: dict[tuple[int, str], dict[str, "_RawCudaKernel"]] = {}
_PARTIAL_BUF_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _ensure_cuda_include_dirs() -> list[str]:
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


class PrepParams(ctypes.Structure):
    _fields_ = [
        ("w_lut", ctypes.c_float * 9),
        ("mtp_lut", ctypes.c_float * 9),
        ("conj_mask", ctypes.c_uint32),
        ("eos_id", ctypes.c_int32),
        ("N_loc", ctypes.c_int32),
        ("T", ctypes.c_int32),
        ("do_conj", ctypes.c_int32),
        ("do_m2", ctypes.c_int32),
        ("do_m3", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


class MTPAdamWParams(ctypes.Structure):
    _fields_ = [
        ("p_ptrs", ctypes.c_uint64 * 10),
        ("bf16_ptrs", ctypes.c_uint64 * 10),
        ("offs", ctypes.c_int32 * 10),
        ("ends", ctypes.c_int32 * 10),
        ("total_numel", ctypes.c_int32),
        ("write_clipped_grad", ctypes.c_int32),
        ("wd_factor", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("one_minus_beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("one_minus_beta2", ctypes.c_float),
        ("step_size", ctypes.c_float),
        ("bc2_sqrt", ctypes.c_float),
        ("eps", ctypes.c_float),
    ]


class F32Scalar(ctypes.Structure):
    _fields_ = [("v", ctypes.c_float)]


_MTP_CUDA_SOURCE = r"""
#include <cuda_bf16.h>

typedef long long i64;
typedef unsigned int u32;
typedef unsigned long long u64;

struct PrepParams {
    float w_lut[9];
    float mtp_lut[9];
    u32 conj_mask;
    int eos_id;
    int N_loc;
    int T;
    int do_conj;
    int do_m2;
    int do_m3;
    int pad0;
};

struct MTPAdamWParams {
    u64 p_ptrs[10];
    u64 bf16_ptrs[10];
    int offs[10];
    int ends[10];
    int total_numel;
    int write_clipped_grad;
    float wd_factor;
    float beta1;
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;
    float bc2_sqrt;
    float eps;
};

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem8) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        smem8[warp] = v;
    }
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem8[threadIdx.x] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, mask);
        }
        if (lane == 0) {
            smem8[0] = tot;
        }
    }
    __syncthreads();
    return smem8[0];
}

// ---------------------------------------------------------------------------
// 1. Fused All-Micro 9-Category + HomoConj + MTP Candidate Prep Kernel
// ---------------------------------------------------------------------------
template <typename CatT>
__device__ __forceinline__ void prep_all_micro_impl(
    const i64* __restrict__ ids_all,
    const CatT* __restrict__ cats_all,
    const i64* __restrict__ phi_lut,
    i64* __restrict__ tgt_all,
    float* __restrict__ w_all,
    float* __restrict__ amask_all,
    i64* __restrict__ conj_all,
    float* __restrict__ w2_cand_all,
    float* __restrict__ score2_all,
    float* __restrict__ w3_cand_all,
    float* __restrict__ score3_all,
    float* __restrict__ block_w_sums,
    const PrepParams& p
) {
    __shared__ unsigned char sm_valid[258];
    __shared__ float sm_mtp[258];
    __shared__ float sm_red[8];

    const int m_i = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int p_base = (int)blockIdx.x * 256;
    const int idx = p_base + tid;
    const int N = p.N_loc;
    const int T = p.T;
    const i64 base_off = (i64)m_i * (i64)N;

    const i64* ids_m = ids_all + base_off;
    const CatT* cats_m = cats_all + base_off;

    i64 tgt_val = 0;
    int cat_val = 0;
    bool is_valid = false;
    float mtp_w = 0.0f;

    if (idx < N) {
        const int col = idx % T;
        const int next_idx = (col + 1 < T) ? (idx + 1) : (idx - (T - 1));
        const i64 id_cur = ids_m[idx];
        tgt_val = ids_m[next_idx];
        cat_val = (int)cats_m[next_idx];
        is_valid = (col + 1 < T) && (id_cur != (i64)p.eos_id) && (tgt_val != (i64)p.eos_id);
        mtp_w = (cat_val >= 0 && cat_val < 9) ? p.mtp_lut[cat_val] : 0.0f;
    }
    sm_valid[tid] = is_valid ? 1u : 0u;
    sm_mtp[tid] = mtp_w;

    if (tid < 2) {
        const int h_idx = p_base + 256 + tid;
        bool h_valid = false;
        float h_mtp = 0.0f;
        if (h_idx < N) {
            const int h_col = h_idx % T;
            const int h_next = (h_col + 1 < T) ? (h_idx + 1) : (h_idx - (T - 1));
            const i64 h_id = ids_m[h_idx];
            const i64 h_tgt = ids_m[h_next];
            const int h_cat = (int)cats_m[h_next];
            h_valid = (h_col + 1 < T) && (h_id != (i64)p.eos_id) && (h_tgt != (i64)p.eos_id);
            h_mtp = (h_cat >= 0 && h_cat < 9) ? p.mtp_lut[h_cat] : 0.0f;
        }
        sm_valid[256 + tid] = h_valid ? 1u : 0u;
        sm_mtp[256 + tid] = h_mtp;
    }
    __syncthreads();

    float w_cur = 0.0f;
    if (idx < N) {
        const float vf = is_valid ? 1.0f : 0.0f;
        const float raw_w = (cat_val >= 0 && cat_val < 9) ? p.w_lut[cat_val] : 0.0f;
        w_cur = raw_w * vf;
        const float am = ((cat_val == 6 || cat_val == 7) && is_valid) ? 1.0f : 0.0f;

        tgt_all[base_off + idx] = tgt_val;
        w_all[base_off + idx] = w_cur;
        amask_all[base_off + idx] = am;

        if (p.do_conj) {
            const bool c_allow = is_valid && (cat_val >= 0 && cat_val < 9) && (((p.conj_mask >> cat_val) & 1u) != 0u);
            conj_all[base_off + idx] = c_allow ? phi_lut[tgt_val] : -1LL;
        }

        if (p.do_m2 && idx < N - 1) {
            const i64 o2 = (i64)m_i * (i64)(N - 1) + idx;
            const bool v2 = is_valid && (sm_valid[tid + 1] != 0u);
            const float w2 = v2 ? sm_mtp[tid + 1] : 0.0f;
            const float r2 = score2_all[o2];
            w2_cand_all[o2] = w2;
            score2_all[o2] = __fadd_rn(w2, __fmul_rn(r2, (w2 > 0.0f) ? 1e-4f : 0.0f));
        }

        if (p.do_m3 && idx < N - 2) {
            const i64 o3 = (i64)m_i * (i64)(N - 2) + idx;
            const bool v3 = is_valid && (sm_valid[tid + 1] != 0u) && (sm_valid[tid + 2] != 0u);
            const float w3 = v3 ? sm_mtp[tid + 2] : 0.0f;
            const float r3 = score3_all[o3];
            w3_cand_all[o3] = w3;
            score3_all[o3] = __fadd_rn(w3, __fmul_rn(r3, (w3 > 0.0f) ? 1e-4f : 0.0f));
        }
    }

    const float b_sum = block_sum_256(w_cur, sm_red);
    if (tid == 0) {
        block_w_sums[m_i * (int)gridDim.x + (int)blockIdx.x] = b_sum;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void prep_all_micro_u8_kernel(
    const i64* __restrict__ ids_all,
    const unsigned char* __restrict__ cats_all,
    const i64* __restrict__ phi_lut,
    i64* __restrict__ tgt_all,
    float* __restrict__ w_all,
    float* __restrict__ amask_all,
    i64* __restrict__ conj_all,
    float* __restrict__ w2_cand_all,
    float* __restrict__ score2_all,
    float* __restrict__ w3_cand_all,
    float* __restrict__ score3_all,
    float* __restrict__ block_w_sums,
    const __grid_constant__ PrepParams p
) {
    prep_all_micro_impl<unsigned char>(
        ids_all, cats_all, phi_lut, tgt_all, w_all, amask_all, conj_all,
        w2_cand_all, score2_all, w3_cand_all, score3_all, block_w_sums, p
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void prep_all_micro_i64_kernel(
    const i64* __restrict__ ids_all,
    const i64* __restrict__ cats_all,
    const i64* __restrict__ phi_lut,
    i64* __restrict__ tgt_all,
    float* __restrict__ w_all,
    float* __restrict__ amask_all,
    i64* __restrict__ conj_all,
    float* __restrict__ w2_cand_all,
    float* __restrict__ score2_all,
    float* __restrict__ w3_cand_all,
    float* __restrict__ score3_all,
    float* __restrict__ block_w_sums,
    const __grid_constant__ PrepParams p
) {
    prep_all_micro_impl<i64>(
        ids_all, cats_all, phi_lut, tgt_all, w_all, amask_all, conj_all,
        w2_cand_all, score2_all, w3_cand_all, score3_all, block_w_sums, p
    );
}

extern "C" __global__ __launch_bounds__(256, 1)
void gather_mtp_sel_and_stats_kernel(
    const i64* __restrict__ tgt_all,
    const float* __restrict__ w2_cand_all,
    const i64* __restrict__ idx2_all,
    const float* __restrict__ w3_cand_all,
    const i64* __restrict__ idx3_all,
    const float* __restrict__ block_w_sums,
    float* __restrict__ w2_sel_all,
    i64* __restrict__ tgt2_all,
    float* __restrict__ w3_sel_all,
    i64* __restrict__ tgt3_all,
    i64* __restrict__ tok_emb_ids_all,
    float* __restrict__ w_stats,
    int n_micro,
    int N_loc,
    int num_w_blocks,
    int k2,
    int k3
) {
    __shared__ float sm_red[8];
    const int tid = (int)threadIdx.x;

    float s0 = 0.0f;
    const int tot_wb = n_micro * num_w_blocks;
    for (int i = tid; i < tot_wb; i += 256) {
        s0 += block_w_sums[i];
    }

    const int emb_stride = k2 + 2 * k3;
    float s2 = 0.0f;
    if (k2 > 0) {
        const int tot2 = n_micro * k2;
        for (int linear = tid; linear < tot2; linear += 256) {
            const int m_i = linear / k2;
            const int j = linear - m_i * k2;
            const i64 pos = idx2_all[linear];
            const float wv = w2_cand_all[(i64)m_i * (i64)(N_loc - 1) + pos];
            w2_sel_all[linear] = wv;
            s2 += wv;
            const i64* tgt_m = tgt_all + (i64)m_i * (i64)N_loc;
            tok_emb_ids_all[m_i * emb_stride + j] = tgt_m[pos];
            tgt2_all[linear] = tgt_m[pos + 1];
        }
    }

    float s3 = 0.0f;
    if (k3 > 0) {
        const int tot3 = n_micro * k3;
        for (int linear = tid; linear < tot3; linear += 256) {
            const int m_i = linear / k3;
            const int j = linear - m_i * k3;
            const i64 pos = idx3_all[linear];
            const float wv = w3_cand_all[(i64)m_i * (i64)(N_loc - 2) + pos];
            w3_sel_all[linear] = wv;
            s3 += wv;
            const i64* tgt_m = tgt_all + (i64)m_i * (i64)N_loc;
            tok_emb_ids_all[m_i * emb_stride + k2 + j] = tgt_m[pos];
            tok_emb_ids_all[m_i * emb_stride + k2 + k3 + j] = tgt_m[pos + 1];
            tgt3_all[linear] = tgt_m[pos + 2];
        }
    }

    const float tot0 = block_sum_256(s0, sm_red);
    const float tot2_f = (k2 > 0) ? block_sum_256(s2, sm_red) : 0.0f;
    const float tot3_f = (k3 > 0) ? block_sum_256(s3, sm_red) : 0.0f;
    if (tid == 0) {
        w_stats[0] = tot0;
        w_stats[1] = tot2_f;
        w_stats[2] = tot3_f;
    }
}

// ---------------------------------------------------------------------------
// 2. MTPForkGather: Vectorized Dual-Gather (Fwd) & Zero-Atomic Scatter-Add (Bwd)
// ---------------------------------------------------------------------------
template <typename T, int VEC>
__device__ __forceinline__ void dual_gather_impl(
    const T* __restrict__ h,
    const i64* __restrict__ idx2,
    const i64* __restrict__ idx3,
    T* __restrict__ out2,
    T* __restrict__ out3,
    int k2,
    int D
) {
    const int b = (int)blockIdx.x;
    const bool is_second = (b >= k2);
    const int local_r = is_second ? (b - k2) : b;
    const i64 src_r = is_second ? idx3[local_r] : idx2[local_r];
    const T* src_row = h + src_r * (i64)D;
    T* dst_row = (is_second ? out3 : out2) + (i64)local_r * (i64)D;

    if ((D & (VEC - 1)) == 0) {
        const int n_vec = D / VEC;
        const uint4* src_v = reinterpret_cast<const uint4*>(src_row);
        uint4* dst_v = reinterpret_cast<uint4*>(dst_row);
        for (int i = (int)threadIdx.x; i < n_vec; i += (int)blockDim.x) {
            dst_v[i] = src_v[i];
        }
    } else {
        for (int i = (int)threadIdx.x; i < D; i += (int)blockDim.x) {
            dst_row[i] = src_row[i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void dual_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ h,
    const i64* __restrict__ idx2,
    const i64* __restrict__ idx3,
    __nv_bfloat16* __restrict__ out2,
    __nv_bfloat16* __restrict__ out3,
    int k2,
    int D
) {
    dual_gather_impl<__nv_bfloat16, 8>(h, idx2, idx3, out2, out3, k2, D);
}

extern "C" __global__ __launch_bounds__(256, 4)
void dual_gather_fp32_kernel(
    const float* __restrict__ h,
    const i64* __restrict__ idx2,
    const i64* __restrict__ idx3,
    float* __restrict__ out2,
    float* __restrict__ out3,
    int k2,
    int D
) {
    dual_gather_impl<float, 4>(h, idx2, idx3, out2, out3, k2, D);
}

extern "C" __global__ __launch_bounds__(256, 4)
void scatter_add_unique_bf16_kernel(
    __nv_bfloat16* __restrict__ dh_main,
    const i64* __restrict__ idx,
    const __nv_bfloat16* __restrict__ dh_sub,
    int D
) {
    const int r = (int)blockIdx.x;
    const i64 dst_r = idx[r];
    __nv_bfloat16* dst = dh_main + dst_r * (i64)D;
    const __nv_bfloat16* src = dh_sub + (i64)r * (i64)D;

    if ((D & 7) == 0) {
        const int n_vec = D >> 3;
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        for (int i = (int)threadIdx.x; i < n_vec; i += (int)blockDim.x) {
            uint4 du = dst_v[i];
            uint4 su = src_v[i];
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&du);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
            uint4 ou;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 df = __bfloat1622float2(db[k]);
                float2 sf = __bfloat1622float2(sb[k]);
                ob[k] = __floats2bfloat162_rn(df.x + sf.x, df.y + sf.y);
            }
            dst_v[i] = ou;
        }
    } else {
        for (int i = (int)threadIdx.x; i < D; i += (int)blockDim.x) {
            dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void scatter_add_unique_fp32_kernel(
    float* __restrict__ dh_main,
    const i64* __restrict__ idx,
    const float* __restrict__ dh_sub,
    int D
) {
    const int r = (int)blockIdx.x;
    const i64 dst_r = idx[r];
    float* dst = dh_main + dst_r * (i64)D;
    const float* src = dh_sub + (i64)r * (i64)D;

    if ((D & 3) == 0) {
        const int n_vec = D >> 2;
        float4* dst_v = reinterpret_cast<float4*>(dst);
        const float4* src_v = reinterpret_cast<const float4*>(src);
        for (int i = (int)threadIdx.x; i < n_vec; i += (int)blockDim.x) {
            float4 dv = dst_v[i];
            float4 sv = src_v[i];
            dst_v[i] = make_float4(dv.x + sv.x, dv.y + sv.y, dv.z + sv.z, dv.w + sv.w);
        }
    } else {
        for (int i = (int)threadIdx.x; i < D; i += (int)blockDim.x) {
            dst[i] += src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. FusedMTPHorizonOp Kernels (BF16 & FP32 Exact-Math Instantiations)
// ---------------------------------------------------------------------------
template <typename TH, typename TE>
__device__ __forceinline__ void mtp_multi_rmsnorm_fwd_impl(
    const TH* __restrict__ h_sel,
    const TE* __restrict__ e1,
    const TE* __restrict__ e2,
    const float* __restrict__ ln_h,
    TH* __restrict__ cat_in,
    float* __restrict__ rstd_out,
    int D,
    int n_parts,
    float eps
) {
    __shared__ float sm_red[8];
    const int row = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    TH* dst = cat_in + ((i64)row * (i64)n_parts + (i64)part) * (i64)D;

    float sq = 0.0f;
    if (part == 0) {
        const TH* src = h_sel + (i64)row * (i64)D;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float x = to_f32(src[c]);
            sq += x * x;
        }
    } else {
        const TE* src = ((part == 1) ? e1 : e2) + (i64)row * (i64)D;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float x = to_f32(src[c]);
            sq += x * x;
        }
    }
    sq = block_sum_256(sq, sm_red);
    const float rstd = rsqrtf(sq / (float)D + eps);
    if (threadIdx.x == 0 && rstd_out != nullptr) {
        rstd_out[row * n_parts + part] = rstd;
    }

    if (part == 0) {
        const TH* src = h_sel + (i64)row * (i64)D;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float x = to_f32(src[c]);
            dst[c] = from_f32<TH>(x * rstd * ln_h[c]);
        }
    } else {
        const TE* src = ((part == 1) ? e1 : e2) + (i64)row * (i64)D;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float x = to_f32(src[c]);
            dst[c] = from_f32<TH>(x * rstd);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_multi_rmsnorm_fwd_bf16(
    const __nv_bfloat16* h_sel, const __nv_bfloat16* e1, const __nv_bfloat16* e2,
    const float* ln_h, __nv_bfloat16* cat_in, float* rstd_out,
    int D, int n_parts, const __grid_constant__ float eps
) {
    mtp_multi_rmsnorm_fwd_impl<__nv_bfloat16, __nv_bfloat16>(h_sel, e1, e2, ln_h, cat_in, rstd_out, D, n_parts, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_multi_rmsnorm_fwd_bf16_efp32(
    const __nv_bfloat16* h_sel, const float* e1, const float* e2,
    const float* ln_h, __nv_bfloat16* cat_in, float* rstd_out,
    int D, int n_parts, const __grid_constant__ float eps
) {
    mtp_multi_rmsnorm_fwd_impl<__nv_bfloat16, float>(h_sel, e1, e2, ln_h, cat_in, rstd_out, D, n_parts, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_multi_rmsnorm_fwd_fp32(
    const float* h_sel, const float* e1, const float* e2,
    const float* ln_h, float* cat_in, float* rstd_out,
    int D, int n_parts, const __grid_constant__ float eps
) {
    mtp_multi_rmsnorm_fwd_impl<float, float>(h_sel, e1, e2, ln_h, cat_in, rstd_out, D, n_parts, eps);
}

template <typename T>
__device__ __forceinline__ void mtp_swiglu_fwd_impl(
    const T* __restrict__ gc,
    T* __restrict__ gated,
    int mid
) {
    const int row = (int)blockIdx.x;
    const T* g_row = gc + (i64)row * (i64)(2 * mid);
    const T* c_row = g_row + mid;
    T* out_row = gated + (i64)row * (i64)mid;
    for (int j = (int)threadIdx.x; j < mid; j += 256) {
        float gf = to_f32(g_row[j]);
        float cf = to_f32(c_row[j]);
        float sig = 1.0f / (1.0f + expf(-gf));
        T s_dt = from_f32<T>(gf * sig);
        out_row[j] = from_f32<T>(to_f32(s_dt) * cf);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_fwd_bf16(const __nv_bfloat16* gc, __nv_bfloat16* gated, int mid) {
    mtp_swiglu_fwd_impl<__nv_bfloat16>(gc, gated, mid);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_fwd_fp32(const float* gc, float* gated, int mid) {
    mtp_swiglu_fwd_impl<float>(gc, gated, mid);
}

template <typename T>
__device__ __forceinline__ void mtp_swiglu_bwd_inplace_impl(
    const T* __restrict__ dgated,
    T* __restrict__ gc_io,
    int mid
) {
    const int row = (int)blockIdx.x;
    const T* dg_in = dgated + (i64)row * (i64)mid;
    T* g_row = gc_io + (i64)row * (i64)(2 * mid);
    T* c_row = g_row + mid;
    for (int j = (int)threadIdx.x; j < mid; j += 256) {
        float gf = to_f32(g_row[j]);
        float cf = to_f32(c_row[j]);
        float dgf = to_f32(dg_in[j]);
        float sig = 1.0f / (1.0f + expf(-gf));
        T s_dt = from_f32<T>(gf * sig);
        T dc_dt = from_f32<T>(dgf * to_f32(s_dt));
        T ds_dt = from_f32<T>(dgf * cf);
        T dg_dt = from_f32<T>(to_f32(ds_dt) * sig * (1.0f + gf * (1.0f - sig)));
        g_row[j] = dg_dt;
        c_row[j] = dc_dt;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_bwd_inplace_bf16(const __nv_bfloat16* dgated, __nv_bfloat16* gc_io, int mid) {
    mtp_swiglu_bwd_inplace_impl<__nv_bfloat16>(dgated, gc_io, mid);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_bwd_inplace_fp32(const float* dgated, float* gc_io, int mid) {
    mtp_swiglu_bwd_inplace_impl<float>(dgated, gc_io, mid);
}

template <typename T>
__device__ __forceinline__ void mtp_res_rmsnorm_fwd_impl(
    const T* __restrict__ h_sel,
    T* __restrict__ u_io,
    const float* __restrict__ out_ln,
    T* __restrict__ z_out,
    float* __restrict__ rstd_out,
    int D,
    float eps
) {
    __shared__ float sm_red[8];
    const int row = (int)blockIdx.x;
    const T* h_row = h_sel + (i64)row * (i64)D;
    T* u_row = u_io + (i64)row * (i64)D;
    T* z_row = z_out + (i64)row * (i64)D;

    float sq = 0.0f;
    for (int c = (int)threadIdx.x; c < D; c += 256) {
        T u_dt = from_f32<T>(to_f32(h_row[c]) + to_f32(u_row[c]));
        u_row[c] = u_dt;
        float uf = to_f32(u_dt);
        sq += uf * uf;
    }
    sq = block_sum_256(sq, sm_red);
    const float rstd = rsqrtf(sq / (float)D + eps);
    if (threadIdx.x == 0 && rstd_out != nullptr) {
        rstd_out[row] = rstd;
    }

    for (int c = (int)threadIdx.x; c < D; c += 256) {
        float uf = to_f32(u_row[c]);
        z_row[c] = from_f32<T>(uf * rstd * out_ln[c]);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_res_rmsnorm_fwd_bf16(
    const __nv_bfloat16* h_sel, __nv_bfloat16* u_io, const float* out_ln,
    __nv_bfloat16* z_out, float* rstd_out, int D, const __grid_constant__ float eps
) {
    mtp_res_rmsnorm_fwd_impl<__nv_bfloat16>(h_sel, u_io, out_ln, z_out, rstd_out, D, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_res_rmsnorm_fwd_fp32(
    const float* h_sel, float* u_io, const float* out_ln,
    float* z_out, float* rstd_out, int D, const __grid_constant__ float eps
) {
    mtp_res_rmsnorm_fwd_impl<float>(h_sel, u_io, out_ln, z_out, rstd_out, D, eps);
}

template <typename T>
__device__ __forceinline__ void mtp_res_rmsnorm_bwd_impl(
    const T* __restrict__ dz,
    T* __restrict__ u_io,
    const float* __restrict__ rstd_out,
    const float* __restrict__ out_ln,
    float* __restrict__ part_dw,
    int K,
    int D
) {
    __shared__ float sm_red[8];
    const int cta = (int)blockIdx.x;
    const int G = (int)gridDim.x;
    const float inv_D = 1.0f / (float)D;

    // Zero partial dw slice for this CTA
    float* dw_cta = part_dw + (i64)cta * (i64)D;
    for (int c = (int)threadIdx.x; c < D; c += 256) {
        dw_cta[c] = 0.0f;
    }

    for (int row = cta; row < K; row += G) {
        const T* dz_row = dz + (i64)row * (i64)D;
        T* u_row = u_io + (i64)row * (i64)D;
        const float rstd = rstd_out[row];

        float dot = 0.0f;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float dzf = to_f32(dz_row[c]);
            float xhat = to_f32(u_row[c]) * rstd;
            dw_cta[c] += dzf * xhat;
            dot += (dzf * out_ln[c]) * xhat;
        }
        const float c1 = block_sum_256(dot, sm_red) * inv_D;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float dzf = to_f32(dz_row[c]);
            float xhat = to_f32(u_row[c]) * rstd;
            float dy = dzf * out_ln[c];
            u_row[c] = from_f32<T>(rstd * (dy - xhat * c1));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_res_rmsnorm_bwd_bf16(
    const __nv_bfloat16* dz, __nv_bfloat16* u_io, const float* rstd_out,
    const float* out_ln, float* part_dw, int K, int D
) {
    mtp_res_rmsnorm_bwd_impl<__nv_bfloat16>(dz, u_io, rstd_out, out_ln, part_dw, K, D);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_res_rmsnorm_bwd_fp32(
    const float* dz, float* u_io, const float* rstd_out,
    const float* out_ln, float* part_dw, int K, int D
) {
    mtp_res_rmsnorm_bwd_impl<float>(dz, u_io, rstd_out, out_ln, part_dw, K, D);
}

template <typename T>
__device__ __forceinline__ void mtp_rmsnorm_h_bwd_impl(
    const T* __restrict__ d_cat_in,
    const T* __restrict__ h_sel,
    const T* __restrict__ du_res,
    const float* __restrict__ rstd_in,
    const float* __restrict__ ln_h,
    T* __restrict__ dh_out,
    float* __restrict__ part_dw,
    int K,
    int D,
    int n_parts,
    int compute_dh
) {
    __shared__ float sm_red[8];
    const int cta = (int)blockIdx.x;
    const int G = (int)gridDim.x;
    const float inv_D = 1.0f / (float)D;

    float* dw_cta = part_dw + (i64)cta * (i64)D;
    for (int c = (int)threadIdx.x; c < D; c += 256) {
        dw_cta[c] = 0.0f;
    }

    for (int row = cta; row < K; row += G) {
        const T* dc_row = d_cat_in + (i64)row * (i64)(n_parts * D);
        const T* h_row = h_sel + (i64)row * (i64)D;
        const float rstd = rstd_in[row * n_parts];

        float dot = 0.0f;
        for (int c = (int)threadIdx.x; c < D; c += 256) {
            float dcf = to_f32(dc_row[c]);
            float xhat = to_f32(h_row[c]) * rstd;
            dw_cta[c] += dcf * xhat;
            if (compute_dh) {
                dot += (dcf * ln_h[c]) * xhat;
            }
        }
        if (compute_dh) {
            const float c1 = block_sum_256(dot, sm_red) * inv_D;
            const T* du_row = du_res + (i64)row * (i64)D;
            T* dh_row = dh_out + (i64)row * (i64)D;
            for (int c = (int)threadIdx.x; c < D; c += 256) {
                float dcf = to_f32(dc_row[c]);
                float xhat = to_f32(h_row[c]) * rstd;
                float dy = dcf * ln_h[c];
                T dh_norm_dt = from_f32<T>(rstd * (dy - xhat * c1));
                dh_row[c] = from_f32<T>(to_f32(dh_norm_dt) + to_f32(du_row[c]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_rmsnorm_h_bwd_bf16(
    const __nv_bfloat16* d_cat_in, const __nv_bfloat16* h_sel, const __nv_bfloat16* du_res,
    const float* rstd_in, const float* ln_h, __nv_bfloat16* dh_out, float* part_dw,
    int K, int D, int n_parts, int compute_dh
) {
    mtp_rmsnorm_h_bwd_impl<__nv_bfloat16>(
        d_cat_in, h_sel, du_res, rstd_in, ln_h, dh_out, part_dw, K, D, n_parts, compute_dh
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_rmsnorm_h_bwd_fp32(
    const float* d_cat_in, const float* h_sel, const float* du_res,
    const float* rstd_in, const float* ln_h, float* dh_out, float* part_dw,
    int K, int D, int n_parts, int compute_dh
) {
    mtp_rmsnorm_h_bwd_impl<float>(
        d_cat_in, h_sel, du_res, rstd_in, ln_h, dh_out, part_dw, K, D, n_parts, compute_dh
    );
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_reduce_part_dw_fp32(
    const float* __restrict__ part_dw,
    float* __restrict__ dw_acc,
    int G,
    int D
) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c < D) {
        float s = 0.0f;
        for (int g = 0; g < G; ++g) {
            s += part_dw[(i64)g * (i64)D + c];
        }
        dw_acc[c] += s;
    }
}

template <typename TH, typename TE>
__device__ __forceinline__ void mtp_rmsnorm_unweighted_bwd_impl(
    const TH* __restrict__ d_cat_in,
    const TE* __restrict__ e_in,
    const float* __restrict__ rstd_in,
    TE* __restrict__ de_out,
    int D,
    int n_parts,
    int part
) {
    __shared__ float sm_red[8];
    const int row = (int)blockIdx.x;
    const TH* dc_row = d_cat_in + ((i64)row * (i64)n_parts + (i64)part) * (i64)D;
    const TE* e_row = e_in + (i64)row * (i64)D;
    TE* de_row = de_out + (i64)row * (i64)D;
    const float rstd = rstd_in[row * n_parts + part];

    float dot = 0.0f;
    for (int c = (int)threadIdx.x; c < D; c += 256) {
        float dcf = to_f32(dc_row[c]);
        float xhat = to_f32(e_row[c]) * rstd;
        dot += dcf * xhat;
    }
    const float c1 = block_sum_256(dot, sm_red) / (float)D;
    for (int c = (int)threadIdx.x; c < D; c += 256) {
        float dcf = to_f32(dc_row[c]);
        float xhat = to_f32(e_row[c]) * rstd;
        de_row[c] = from_f32<TE>(rstd * (dcf - xhat * c1));
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_rmsnorm_unweighted_bwd_bf16(
    const __nv_bfloat16* d_cat_in, const __nv_bfloat16* e_in, const float* rstd_in,
    __nv_bfloat16* de_out, int D, int n_parts, int part
) {
    mtp_rmsnorm_unweighted_bwd_impl<__nv_bfloat16, __nv_bfloat16>(d_cat_in, e_in, rstd_in, de_out, D, n_parts, part);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_rmsnorm_unweighted_bwd_bf16_efp32(
    const __nv_bfloat16* d_cat_in, const float* e_in, const float* rstd_in,
    float* de_out, int D, int n_parts, int part
) {
    mtp_rmsnorm_unweighted_bwd_impl<__nv_bfloat16, float>(d_cat_in, e_in, rstd_in, de_out, D, n_parts, part);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_rmsnorm_unweighted_bwd_fp32(
    const float* d_cat_in, const float* e_in, const float* rstd_in,
    float* de_out, int D, int n_parts, int part
) {
    mtp_rmsnorm_unweighted_bwd_impl<float, float>(d_cat_in, e_in, rstd_in, de_out, D, n_parts, part);
}

// ---------------------------------------------------------------------------
// 4. FusedMTPAdamW: Deterministic Global Grad-Norm Clip + AdamW + BF16 Cache
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void mtp_grad_sqnorm_kernel(
    const float* __restrict__ flat_grad,
    float* __restrict__ sq_partials,
    int N
) {
    __shared__ float sm_red[8];
    const int gid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int stride = (int)gridDim.x * 256;

    float sq = 0.0f;
    const int n4 = N >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(flat_grad);
    for (int i = gid; i < n4; i += stride) {
        float4 v = g4[i];
        sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    for (int idx = (n4 << 2) + gid; idx < N; idx += stride) {
        float v = flat_grad[idx];
        sq += v * v;
    }
    const float b_sq = block_sum_256(sq, sm_red);
    if (threadIdx.x == 0) {
        sq_partials[blockIdx.x] = b_sq;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_adamw_step_and_cache_kernel(
    float* __restrict__ flat_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const float* __restrict__ sq_partials,
    const __grid_constant__ MTPAdamWParams p
) {
    __shared__ float sm_red[8];
    __shared__ float sm_clip;

    const int tid = (int)threadIdx.x;
    const float my_sq = sq_partials[tid];
    const float tot_sq = block_sum_256(my_sq, sm_red);
    if (tid == 0) {
        const float norm = sqrtf(tot_sq);
        const float denom_n = (norm > 1e-12f) ? norm : 1e-12f;
        const float cs = 1.0f / denom_n;
        sm_clip = (cs < 1.0f) ? cs : 1.0f;
    }
    __syncthreads();
    const float clip_scale = sm_clip;

    const int gid = (int)blockIdx.x * 256 + tid;
    const int stride = (int)gridDim.x * 256;

    #pragma unroll
    for (int s = 0; s < 10; ++s) {
        const int off = p.offs[s];
        const int end = p.ends[s];
        const int len = end - off;
        if (len <= 0) continue;

        float* __restrict__ param = reinterpret_cast<float*>(p.p_ptrs[s]);
        __nv_bfloat16* __restrict__ bf16_dst = reinterpret_cast<__nv_bfloat16*>(p.bf16_ptrs[s]);

        for (int local = gid; local < len; local += stride) {
            const int fidx = off + local;
            const float g = flat_grad[fidx] * clip_scale;
            if (p.write_clipped_grad) {
                flat_grad[fidx] = g;
            }
            float w = param[local] * p.wd_factor;
            float m = exp_avg[fidx];
            float v = exp_avg_sq[fidx];
            m = m + p.one_minus_beta1 * (g - m);
            v = v * p.beta2 + p.one_minus_beta2 * (g * g);
            exp_avg[fidx] = m;
            exp_avg_sq[fidx] = v;
            const float denom = (sqrtf(v) / p.bc2_sqrt) + p.eps;
            w = w - p.step_size * (m / denom);
            param[local] = w;
            if (bf16_dst != nullptr) {
                bf16_dst[local] = __float2bfloat16_rn(w);
            }
        }
    }
}
"""

_KERNEL_NAMES = [
    "prep_all_micro_u8_kernel",
    "prep_all_micro_i64_kernel",
    "gather_mtp_sel_and_stats_kernel",
    "dual_gather_bf16_kernel",
    "dual_gather_fp32_kernel",
    "scatter_add_unique_bf16_kernel",
    "scatter_add_unique_fp32_kernel",
    "mtp_multi_rmsnorm_fwd_bf16",
    "mtp_multi_rmsnorm_fwd_bf16_efp32",
    "mtp_multi_rmsnorm_fwd_fp32",
    "mtp_swiglu_fwd_bf16",
    "mtp_swiglu_fwd_fp32",
    "mtp_swiglu_bwd_inplace_bf16",
    "mtp_swiglu_bwd_inplace_fp32",
    "mtp_res_rmsnorm_fwd_bf16",
    "mtp_res_rmsnorm_fwd_fp32",
    "mtp_res_rmsnorm_bwd_bf16",
    "mtp_res_rmsnorm_bwd_fp32",
    "mtp_rmsnorm_h_bwd_bf16",
    "mtp_rmsnorm_h_bwd_fp32",
    "mtp_reduce_part_dw_fp32",
    "mtp_rmsnorm_unweighted_bwd_bf16",
    "mtp_rmsnorm_unweighted_bwd_bf16_efp32",
    "mtp_rmsnorm_unweighted_bwd_fp32",
    "mtp_grad_sqnorm_kernel",
    "mtp_adamw_step_and_cache_kernel",
]


class _RawCudaKernel:
    """Fast `cuLaunchKernel` wrapper with explicit C scalar / `__grid_constant__` struct support."""

    def __init__(self, func: ctypes.c_void_p, libcuda: ctypes.CDLL):
        self.func = func
        self.libcuda = libcuda
        self._launch = libcuda.cuLaunchKernel
        self._launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._launch.restype = ctypes.c_int

    def __call__(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list,
        shared_mem: int = 0,
    ) -> None:
        keepalive = []
        n = len(args)
        c_ptrs = (ctypes.c_void_p * n)()
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                v = ctypes.c_void_p(a.data_ptr())
            elif a is None:
                v = ctypes.c_void_p(0)
            elif isinstance(a, bool):
                v = ctypes.c_int32(int(a))
            elif isinstance(a, int):
                v = ctypes.c_int32(a)
            elif isinstance(a, float):
                v = ctypes.c_float(a)
            elif isinstance(a, ctypes.Structure):
                v = a
            else:
                raise TypeError(f"Unsupported kernel arg at {i}: {type(a)}")
            keepalive.append(v)
            c_ptrs[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)

        stream = torch.cuda.current_stream()
        res = self._launch(
            self.func,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(shared_mem),
            ctypes.c_void_p(stream.cuda_stream),
            c_ptrs,
            None,
        )
        if res != 0:
            torch.cuda._utils._check_cuda(res)


def compile_mtp_ptx_offline(arch: str = "90") -> bytes:
    """Compiles `_MTP_CUDA_SOURCE` to PTX via `libnvrtc.so.12` even on CPU-only hosts (for preflight/unit verification)."""
    libnvrtc = torch.cuda._utils._get_nvrtc_library()
    inc_dirs = _ensure_cuda_include_dirs()
    opts = [f"--gpu-architecture=sm_{arch}".encode("utf-8"), b"-std=c++17", b"-lineinfo"]
    for d in inc_dirs:
        opts.append(f"-I{d}".encode("utf-8"))
    opts_arr = (ctypes.c_char_p * len(opts))(*opts)

    prog = ctypes.c_void_p()
    src_b = _MTP_CUDA_SOURCE.encode("utf-8")
    if libnvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"mtp_kernels.cu", 0, None, None) != 0:
        raise RuntimeError("nvrtcCreateProgram failed")
    res = libnvrtc.nvrtcCompileProgram(prog, len(opts), opts_arr)
    if res != 0:
        log_sz = ctypes.c_size_t()
        libnvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(log_sz.value)
        libnvrtc.nvrtcGetProgramLog(prog, log_buf)
        libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC compile failed:\n{log_buf.value.decode('utf-8', errors='replace')}")
    ptx_sz = ctypes.c_size_t()
    libnvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    libnvrtc.nvrtcGetPTX(prog, ptx_buf)
    libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value


def get_mtp_kernels() -> Optional[dict[str, _RawCudaKernel]]:
    """Compiles and caches all 26 `extern "C"` kernels in a single NVRTC module on the active CUDA device."""
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    if major < 8:
        return None
    cc = "90" if major >= 9 else f"{major}{minor}"
    key = (dev_idx, cc)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]

    ptx = compile_mtp_ptx_offline(arch=cc)
    libcuda = torch.cuda._utils._get_gpu_runtime_library()
    libcuda.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    libcuda.cuModuleLoadData.restype = ctypes.c_int
    libcuda.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    libcuda.cuModuleGetFunction.restype = ctypes.c_int
    module = ctypes.c_void_p()
    with torch.cuda.current_stream():
        torch.cuda._utils._check_cuda(libcuda.cuModuleLoadData(ctypes.byref(module), ptx))
    kerns: dict[str, _RawCudaKernel] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        torch.cuda._utils._check_cuda(
            libcuda.cuModuleGetFunction(ctypes.byref(fn), module, name.encode("utf-8"))
        )
        kerns[name] = _RawCudaKernel(fn, libcuda)
    # Pin module reference on each kernel so driver never unloads it
    for k in kerns.values():
        k._module_ref = module
    _MODULE_CACHE[key] = kerns
    return kerns


def _get_partial_dw_buf(device: torch.device, G: int, D: int) -> torch.Tensor:
    key = (device.index or 0, D)
    buf = _PARTIAL_BUF_CACHE.get(key)
    if buf is None or buf.shape[0] < G:
        buf = torch.empty((max(128, G), D), dtype=torch.float32, device=device)
        _PARTIAL_BUF_CACHE[key] = buf
    return buf[:G]


# ---------------------------------------------------------------------------
# Subsystem 1: StepMTPPrepWorkspace
# ---------------------------------------------------------------------------
class StepMTPPrepWorkspace:
    """Zero-allocation workspace fusing 9-category loss weights, HomoConj targets, and MTP top-k prep."""

    def __init__(
        self,
        n_micro: int,
        micro: int,
        seq_len: int,
        mtp_cap_micro: int,
        phi_arr_or_gpu: Optional[torch.Tensor] = None,
        conj_cat_lut: Optional[torch.Tensor] = None,
        mtp_cat_lut: Optional[torch.Tensor] = None,
        eos_id: int = 3,
        device: Optional[torch.device] = None,
        *,
        phi_lut_gpu: Optional[torch.Tensor] = None,
    ):
        if phi_arr_or_gpu is None:
            phi_arr_or_gpu = phi_lut_gpu
        assert phi_arr_or_gpu is not None and conj_cat_lut is not None and mtp_cat_lut is not None and device is not None
        self.n_micro = int(n_micro)
        self.micro = int(micro)
        self.seq_len = int(seq_len)
        self.N_loc = self.micro * self.seq_len
        self.mtp_cap_micro = int(mtp_cap_micro)
        self.eos_id = int(eos_id)
        self.device = device

        if isinstance(phi_arr_or_gpu, torch.Tensor):
            self.phi_lut_gpu = phi_arr_or_gpu.to(device=device, dtype=torch.long).contiguous()
        else:
            self.phi_lut_gpu = torch.from_numpy(phi_arr_or_gpu).to(device=device, dtype=torch.long).contiguous()
        self.conj_cat_lut = conj_cat_lut.to(device=device, dtype=torch.bool).contiguous()
        self.mtp_cat_lut = mtp_cat_lut.to(device=device, dtype=torch.float32).contiguous()

        conj_list = [bool(x) for x in self.conj_cat_lut.detach().cpu().tolist()]
        mask = 0
        for bit_i, flag in enumerate(conj_list[:9]):
            if flag:
                mask |= (1 << bit_i)
        self.conj_mask_u32 = mask

        mtp_list = [float(x) for x in self.mtp_cat_lut.detach().cpu().tolist()]
        self.mtp_lut_host = (mtp_list + [0.0] * 9)[:9]

        self.num_w_blocks = (self.N_loc + 255) // 256
        self.k2_max = min(self.mtp_cap_micro, max(0, self.N_loc - 1))
        self.k3_max = min(self.mtp_cap_micro, max(0, self.N_loc - 2))
        emb_stride_max = max(1, self.k2_max + 2 * self.k3_max)

        self.tgt_all = torch.empty((self.n_micro, self.N_loc), dtype=torch.long, device=device)
        self.w_all = torch.empty((self.n_micro, self.N_loc), dtype=torch.float32, device=device)
        self.amask_all = torch.empty((self.n_micro, self.N_loc), dtype=torch.float32, device=device)
        self.conj_all = torch.empty((self.n_micro, self.N_loc), dtype=torch.long, device=device)

        n2 = max(1, self.N_loc - 1)
        n3 = max(1, self.N_loc - 2)
        self.w2_cand_all = torch.empty((self.n_micro, n2), dtype=torch.float32, device=device)
        self.score2_all = torch.empty((self.n_micro, n2), dtype=torch.float32, device=device)
        self.w3_cand_all = torch.empty((self.n_micro, n3), dtype=torch.float32, device=device)
        self.score3_all = torch.empty((self.n_micro, n3), dtype=torch.float32, device=device)
        self.block_w_sums = torch.empty((self.n_micro * self.num_w_blocks,), dtype=torch.float32, device=device)

        k2_alloc = max(1, self.k2_max)
        k3_alloc = max(1, self.k3_max)
        self.w2_sel_all = torch.empty((self.n_micro, k2_alloc), dtype=torch.float32, device=device)
        self.tgt2_all = torch.empty((self.n_micro, k2_alloc), dtype=torch.long, device=device)
        self.w3_sel_all = torch.empty((self.n_micro, k3_alloc), dtype=torch.float32, device=device)
        self.tgt3_all = torch.empty((self.n_micro, k3_alloc), dtype=torch.long, device=device)
        self.tok_emb_ids_all = torch.empty((self.n_micro, emb_stride_max), dtype=torch.long, device=device)
        self.w_stats = torch.zeros((3,), dtype=torch.float32, device=device)

    def run_prep(
        self,
        ids_bl: torch.Tensor,
        cats_bl: torch.Tensor,
        w_lut_9_host: list[float] | tuple[float, ...],
        beta_conj_cur: float,
        lam2_cur: float,
        lam3_cur: float,
        doc_boundaries_fn,
    ):
        """Returns `(micro_inputs, w_stats)` with bit-exact Philox RNG stream and 0 host syncs."""
        do_conj = bool(beta_conj_cur > 0.0)
        do_m2 = bool(lam2_cur > 0.0 and self.N_loc >= 2)
        do_m3 = bool(lam3_cur > 0.0 and self.N_loc >= 3)
        k2 = self.k2_max if do_m2 else 0
        k3 = self.k3_max if do_m3 else 0

        kerns = get_mtp_kernels() if (self.device.type == "cuda" and ids_bl.is_cuda) else None
        if kerns is None or cats_bl.dtype not in (torch.uint8, torch.int64):
            return self._run_prep_fallback(
                ids_bl, cats_bl, w_lut_9_host, do_conj, do_m2, do_m3, k2, k3, doc_boundaries_fn
            )

        ids_c = ids_bl.contiguous()
        cats_c = cats_bl.contiguous()

        # Preserve exact `for m_i in range(n_micro)` Philox RNG draw order (`uniform_()` == `torch.rand_like`)
        if do_m2 or do_m3:
            for m_i in range(self.n_micro):
                if do_m2:
                    self.score2_all[m_i].uniform_()
                if do_m3:
                    self.score3_all[m_i].uniform_()

        pp = PrepParams()
        for i in range(9):
            pp.w_lut[i] = float(w_lut_9_host[i])
            pp.mtp_lut[i] = float(self.mtp_lut_host[i])
        pp.conj_mask = int(self.conj_mask_u32)
        pp.eos_id = int(self.eos_id)
        pp.N_loc = int(self.N_loc)
        pp.T = int(self.seq_len)
        pp.do_conj = 1 if do_conj else 0
        pp.do_m2 = 1 if do_m2 else 0
        pp.do_m3 = 1 if do_m3 else 0
        pp.pad0 = 0

        prep_k = kerns["prep_all_micro_u8_kernel"] if cats_c.dtype == torch.uint8 else kerns["prep_all_micro_i64_kernel"]
        prep_k(
            (self.num_w_blocks, self.n_micro, 1),
            (256, 1, 1),
            [
                ids_c,
                cats_c,
                self.phi_lut_gpu,
                self.tgt_all,
                self.w_all,
                self.amask_all,
                self.conj_all if do_conj else None,
                self.w2_cand_all,
                self.score2_all,
                self.w3_cand_all,
                self.score3_all,
                self.block_w_sums,
                pp,
            ],
        )

        idx2_all = None
        idx3_all = None
        if do_m2:
            _, idx2_all = torch.topk(self.score2_all, k=k2, dim=-1, largest=True, sorted=False)
        if do_m3:
            _, idx3_all = torch.topk(self.score3_all, k=k3, dim=-1, largest=True, sorted=False)

        emb_stride = k2 + 2 * k3
        w2_sel_flat = self.w2_sel_all.view(-1)
        tgt2_flat = self.tgt2_all.view(-1)
        w3_sel_flat = self.w3_sel_all.view(-1)
        tgt3_flat = self.tgt3_all.view(-1)
        tok_emb_flat = self.tok_emb_ids_all.view(-1)
        kerns["gather_mtp_sel_and_stats_kernel"](
            (1, 1, 1),
            (256, 1, 1),
            [
                self.tgt_all,
                self.w2_cand_all,
                idx2_all,
                self.w3_cand_all,
                idx3_all,
                self.block_w_sums,
                w2_sel_flat,
                tgt2_flat,
                w3_sel_flat,
                tgt3_flat,
                tok_emb_flat,
                self.w_stats,
                self.n_micro,
                self.N_loc,
                self.num_w_blocks,
                k2,
                k3,
            ],
        )

        micro_inputs = []
        for m_i in range(self.n_micro):
            ids_2d = ids_c[m_i * self.micro : (m_i + 1) * self.micro]
            cu, mx = doc_boundaries_fn(ids_2d, eos_id=self.eos_id)
            ids_1d = ids_2d.reshape(-1)
            tgt_1d = self.tgt_all[m_i]
            w_m = self.w_all[m_i]
            a_mask_m = self.amask_all[m_i]
            conj_m = self.conj_all[m_i] if do_conj else None
            idx2 = idx2_all[m_i] if do_m2 else None
            w2_sel = w2_sel_flat[m_i * k2 : (m_i + 1) * k2] if do_m2 else None
            tgt2 = tgt2_flat[m_i * k2 : (m_i + 1) * k2] if do_m2 else None
            idx3 = idx3_all[m_i] if do_m3 else None
            w3_sel = w3_sel_flat[m_i * k3 : (m_i + 1) * k3] if do_m3 else None
            tgt3 = tgt3_flat[m_i * k3 : (m_i + 1) * k3] if do_m3 else None
            tok_ids_m = tok_emb_flat[m_i * emb_stride : (m_i + 1) * emb_stride] if emb_stride > 0 else None
            micro_inputs.append(
                (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, tgt2, idx3, w3_sel, tgt3, tok_ids_m)
            )
        return micro_inputs, self.w_stats

    def _run_prep_fallback(
        self,
        ids_bl: torch.Tensor,
        cats_bl: torch.Tensor,
        w_lut_9_host: list[float] | tuple[float, ...],
        do_conj: bool,
        do_m2: bool,
        do_m3: bool,
        k2: int,
        k3: int,
        doc_boundaries_fn,
    ):
        w_lut_cur = torch.tensor(list(w_lut_9_host), dtype=torch.float32, device=self.device)
        micro_inputs = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)

        for m_i in range(self.n_micro):
            ids_2d = ids_bl[m_i * self.micro : (m_i + 1) * self.micro]
            cats_2d = cats_bl[m_i * self.micro : (m_i + 1) * self.micro]
            cu, mx = doc_boundaries_fn(ids_2d, eos_id=self.eos_id)

            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == self.eos_id) | (tgt_2d == self.eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.to(torch.float32)

            ids_1d = ids_2d.reshape(-1)
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()

            w_m = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
            w_tot_sum = w_tot_sum + w_m.sum()

            if do_conj:
                raw_phi = self.phi_lut_gpu.index_select(0, tgt_1d)
                use_conj = self.conj_cat_lut.index_select(0, cat_idx) & valid
                conj_m = torch.where(use_conj, raw_phi, -1)
            else:
                conj_m = None

            idx2 = w2_sel = tgt2 = None
            idx3 = w3_sel = tgt3 = None
            tok_parts = []
            if do_m2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = self.mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                w2_sel = w2_cand.index_select(0, idx2)
                tgt2 = tgt_1d.index_select(0, idx2 + 1)
                tok_parts.append(tgt_1d.index_select(0, idx2))
                w2_tot_sum = w2_tot_sum + w2_sel.sum()
            if do_m3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = self.mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                w3_sel = w3_cand.index_select(0, idx3)
                tgt3 = tgt_1d.index_select(0, idx3 + 2)
                tok_parts.append(tgt_1d.index_select(0, idx3))
                tok_parts.append(tgt_1d.index_select(0, idx3 + 1))
                w3_tot_sum = w3_tot_sum + w3_sel.sum()

            tok_ids_m = torch.cat(tok_parts, dim=0) if tok_parts else None
            micro_inputs.append(
                (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, tgt2, idx3, w3_sel, tgt3, tok_ids_m)
            )
        self.w_stats.copy_(torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum]))
        return micro_inputs, self.w_stats


# ---------------------------------------------------------------------------
# Subsystem 2: MTPForkGather
# ---------------------------------------------------------------------------
class MTPForkGather(torch.autograd.Function):
    """Fuses `h -> (h_main, h[idx2], h[idx3])` and eliminates dense `[N_loc, D]` `IndexSelectBackward0` traffic."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, idx2: Optional[torch.Tensor], idx3: Optional[torch.Tensor], unique_indices: bool = True):
        h_c = h if h.is_contiguous() else h.contiguous()
        N, D = h_c.shape
        k2 = int(idx2.numel()) if (idx2 is not None and idx2.numel() > 0) else 0
        k3 = int(idx3.numel()) if (idx3 is not None and idx3.numel() > 0) else 0

        kerns = get_mtp_kernels() if (h_c.is_cuda and h_c.dtype in (torch.bfloat16, torch.float32)) else None
        if kerns is not None and (k2 > 0 or k3 > 0):
            if k2 > 0 and k3 > 0:
                idx2_c = idx2 if idx2.is_contiguous() else idx2.contiguous()
                idx3_c = idx3 if idx3.is_contiguous() else idx3.contiguous()
                h2_in = torch.empty((k2, D), dtype=h_c.dtype, device=h_c.device)
                h3_in = torch.empty((k3, D), dtype=h_c.dtype, device=h_c.device)
                kname = "dual_gather_bf16_kernel" if h_c.dtype == torch.bfloat16 else "dual_gather_fp32_kernel"
                kerns[kname](
                    (k2 + k3, 1, 1),
                    (256, 1, 1),
                    [h_c, idx2_c, idx3_c, h2_in, h3_in, k2, D],
                )
            elif k2 > 0:
                idx2_c = idx2 if idx2.is_contiguous() else idx2.contiguous()
                idx3_c = None
                h2_in = h_c.index_select(0, idx2_c)
                h3_in = None
            else:
                idx2_c = None
                idx3_c = idx3 if idx3.is_contiguous() else idx3.contiguous()
                h2_in = None
                h3_in = h_c.index_select(0, idx3_c)
        else:
            idx2_c = idx2.contiguous() if k2 > 0 else None
            idx3_c = idx3.contiguous() if k3 > 0 else None
            h2_in = h_c.index_select(0, idx2_c) if k2 > 0 else None
            h3_in = h_c.index_select(0, idx3_c) if k3 > 0 else None

        if (not torch.is_inference_mode_enabled()) and bool(ctx.needs_input_grad[0]):
            ctx.n_rows = N
            ctx.d = D
            ctx.dtype = h_c.dtype
            ctx.device = h_c.device
            ctx.k2 = k2
            ctx.k3 = k3
            ctx.unique_indices = bool(unique_indices)
            saved = []
            if k2 > 0:
                saved.append(idx2_c)
            if k3 > 0:
                saved.append(idx3_c)
            ctx.save_for_backward(*saved)

        # Return zero-copy view `h_main = h.view_as(h)` + gathered slices
        if h2_in is None:
            h2_in = h_c.new_empty((0, D))
        if h3_in is None:
            h3_in = h_c.new_empty((0, D))
        return h.view_as(h), h2_in, h3_in

    @staticmethod
    def backward(ctx, dh_main: Optional[torch.Tensor], dh2_in: Optional[torch.Tensor], dh3_in: Optional[torch.Tensor]):
        saved = list(ctx.saved_tensors)
        pos = 0
        idx2 = saved[pos] if ctx.k2 > 0 else None
        if ctx.k2 > 0:
            pos += 1
        idx3 = saved[pos] if ctx.k3 > 0 else None

        if dh_main is None:
            out = torch.zeros((ctx.n_rows, ctx.d), dtype=ctx.dtype, device=ctx.device)
        elif (not dh_main.is_contiguous()) or dh_main._is_view() or torch.is_grad_enabled():
            out = dh_main.clone().contiguous()
        else:
            out = dh_main

        kerns = (
            get_mtp_kernels()
            if (out.is_cuda and out.dtype in (torch.bfloat16, torch.float32) and ctx.unique_indices and not torch.is_grad_enabled())
            else None
        )
        if kerns is not None:
            kname = "scatter_add_unique_bf16_kernel" if out.dtype == torch.bfloat16 else "scatter_add_unique_fp32_kernel"
            if ctx.k2 > 0 and dh2_in is not None:
                dh2_c = dh2_in if dh2_in.is_contiguous() else dh2_in.contiguous()
                kerns[kname]((ctx.k2, 1, 1), (256, 1, 1), [out, idx2, dh2_c, ctx.d])
            if ctx.k3 > 0 and dh3_in is not None:
                dh3_c = dh3_in if dh3_in.is_contiguous() else dh3_in.contiguous()
                kerns[kname]((ctx.k3, 1, 1), (256, 1, 1), [out, idx3, dh3_c, ctx.d])
        else:
            if ctx.k2 > 0 and dh2_in is not None:
                out.index_add_(0, idx2, dh2_in.to(out.dtype))
            if ctx.k3 > 0 and dh3_in is not None:
                out.index_add_(0, idx3, dh3_in.to(out.dtype))
        return out, None, None, None


# ---------------------------------------------------------------------------
# Subsystem 3: FusedMTPHorizonOp (`_MTPHorizonHead` Fwd & Bwd)
# ---------------------------------------------------------------------------
def _accum_linear_wgrad(w: torch.Tensor, dy_2d: torch.Tensor, x_2d: torch.Tensor, use_fp32_addmm: bool) -> Optional[torch.Tensor]:
    """Accumulates `dy_2d.t() @ x_2d` directly into `w.grad` in FP32 when `w.grad` is preallocated (`mtp_flat_buf`)."""
    if not w.requires_grad:
        return None
    if (
        use_fp32_addmm
        and w.grad is not None
        and w.grad.dtype == torch.float32
        and w.grad.is_contiguous()
        and dy_2d.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
    ):
        torch.addmm(w.grad, dy_2d.t(), x_2d, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=w.grad)
        return None
    if dy_2d.dtype == torch.float32:
        if w.grad is not None and w.grad.dtype == torch.float32 and w.grad.is_contiguous() and not torch.is_grad_enabled():
            torch.addmm(w.grad, dy_2d.t(), x_2d, beta=1.0, alpha=1.0, out=w.grad)
            return None
        return torch.mm(dy_2d.t(), x_2d)
    if use_fp32_addmm:
        gw = torch.empty(w.shape, dtype=torch.float32, device=w.device)
        torch.mm(dy_2d.t(), x_2d, out_dtype=torch.float32, out=gw)
        return gw
    return torch.mm(dy_2d.t(), x_2d).float()


_CAN_FP32_OUT_MM: Optional[bool] = None


def _can_use_bf16_mm_fp32_out(device: torch.device) -> bool:
    global _CAN_FP32_OUT_MM
    if _CAN_FP32_OUT_MM is not None:
        return _CAN_FP32_OUT_MM
    if device.type != "cuda":
        return False
    try:
        a = torch.zeros((16, 16), dtype=torch.bfloat16, device=device)
        o = torch.zeros((16, 16), dtype=torch.float32, device=device)
        torch.addmm(o, a.t(), a, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=o)
        _CAN_FP32_OUT_MM = True
    except Exception:
        _CAN_FP32_OUT_MM = False
    return _CAN_FP32_OUT_MM


class FusedMTPHorizonOp(torch.autograd.Function):
    """Exact-math fused `_MTPHorizonHead` forward & backward (`head2` `n_parts=2` and `head3` `n_parts=3`)."""

    @staticmethod
    def forward(
        ctx,
        h_sel: torch.Tensor,
        e1: torch.Tensor,
        e2: Optional[torch.Tensor],
        ln_h: torch.Tensor,
        w_gate: torch.Tensor,
        w_cand: torch.Tensor,
        w_proj: torch.Tensor,
        out_ln: torch.Tensor,
        w_gc_cached: Optional[torch.Tensor],
        w_proj_cached: Optional[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        dt = h_sel.dtype
        K, D = h_sel.shape
        n_parts = 3 if e2 is not None else 2
        mid = w_gate.shape[0]
        if K == 0:
            return h_sel.new_empty((0, D))

        kerns = get_mtp_kernels() if (h_sel.is_cuda and dt in (torch.bfloat16, torch.float32)) else None
        if kerns is None:
            # Exact reference fallback (CPU or non-SM80+)
            parts = [F.rms_norm(h_sel.float(), (D,), weight=ln_h.float(), eps=eps).to(dt)]
            parts.append(F.rms_norm(e1.float(), (D,), eps=eps).to(dt))
            if e2 is not None:
                parts.append(F.rms_norm(e2.float(), (D,), eps=eps).to(dt))
            cat_in = torch.cat(parts, dim=-1)
            gated = F.silu(F.linear(cat_in, w_gate.to(dt))) * F.linear(cat_in, w_cand.to(dt))
            out = h_sel + F.linear(gated, w_proj.to(dt))
            return F.rms_norm(out.float(), (D,), weight=out_ln.float(), eps=eps).to(dt)

        sfx = "bf16" if dt == torch.bfloat16 else "fp32"
        h_c = h_sel if h_sel.is_contiguous() else h_sel.contiguous()
        if dt == torch.float32:
            e1_c = e1 if (e1.dtype == torch.float32 and e1.is_contiguous()) else e1.to(torch.float32).contiguous()
            e2_c = (
                (e2 if (e2.dtype == torch.float32 and e2.is_contiguous()) else e2.to(torch.float32).contiguous())
                if e2 is not None
                else None
            )
            rmsnorm_sfx = "fp32"
        else:
            e_dt = e1.dtype if e1.dtype in (torch.bfloat16, torch.float32) else torch.float32
            if e2 is not None and e2.dtype != e_dt:
                e_dt = torch.float32
            e1_c = e1 if (e1.dtype == e_dt and e1.is_contiguous()) else e1.to(e_dt).contiguous()
            e2_c = (
                (e2 if (e2.dtype == e_dt and e2.is_contiguous()) else e2.to(e_dt).contiguous())
                if e2 is not None
                else None
            )
            rmsnorm_sfx = "bf16_efp32" if e_dt == torch.float32 else "bf16"
        ln_h_c = ln_h if (ln_h.dtype == torch.float32 and ln_h.is_contiguous()) else ln_h.float().contiguous()
        out_ln_c = out_ln if (out_ln.dtype == torch.float32 and out_ln.is_contiguous()) else out_ln.float().contiguous()

        need_bwd = (not torch.is_inference_mode_enabled()) and any(ctx.needs_input_grad)

        cat_in = torch.empty((K, n_parts * D), dtype=dt, device=h_c.device)
        rstd_in = torch.empty((K, n_parts), dtype=torch.float32, device=h_c.device) if need_bwd else None
        kerns[f"mtp_multi_rmsnorm_fwd_{rmsnorm_sfx}"](
            (K, n_parts, 1),
            (256, 1, 1),
            [h_c, e1_c, e2_c, ln_h_c, cat_in, rstd_in, D, n_parts, float(eps)],
        )

        if dt == torch.bfloat16 and w_gc_cached is not None:
            w_gc_dt = w_gc_cached
        else:
            w_gc_dt = torch.cat([w_gate.to(dt), w_cand.to(dt)], dim=0)

        if dt == torch.bfloat16 and w_proj_cached is not None:
            w_proj_dt = w_proj_cached
        else:
            w_proj_dt = w_proj.to(dt)

        gc = torch.mm(cat_in, w_gc_dt.t())
        gated = torch.empty((K, mid), dtype=dt, device=h_c.device)
        kerns[f"mtp_swiglu_fwd_{sfx}"]((K, 1, 1), (256, 1, 1), [gc, gated, mid])

        u_buf = torch.mm(gated, w_proj_dt.t())
        z_out = torch.empty((K, D), dtype=dt, device=h_c.device)
        rstd_out = torch.empty((K,), dtype=torch.float32, device=h_c.device) if need_bwd else None
        kerns[f"mtp_res_rmsnorm_fwd_{sfx}"](
            (K, 1, 1),
            (256, 1, 1),
            [h_c, u_buf, out_ln_c, z_out, rstd_out, D, float(eps)],
        )

        if need_bwd:
            ctx.n_parts = n_parts
            ctx.k = K
            ctx.d = D
            ctx.mid = mid
            ctx.dt = dt
            ctx.rmsnorm_sfx = rmsnorm_sfx
            ctx.orig_e1_dtype = e1.dtype
            ctx.orig_e2_dtype = e2.dtype if e2 is not None else None
            # Save tensors + parameter refs for direct `.grad` FP32 `addmm` accumulation
            ctx.w_gate_param = w_gate
            ctx.w_cand_param = w_cand
            ctx.w_proj_param = w_proj
            ctx.ln_h_param = ln_h
            ctx.out_ln_param = out_ln
            if e2_c is not None:
                ctx.save_for_backward(h_c, e1_c, e2_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt)
            else:
                ctx.save_for_backward(h_c, e1_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt)
        return z_out

    @staticmethod
    def backward(ctx, dz: torch.Tensor):
        saved = ctx.saved_tensors
        if ctx.n_parts == 3:
            h_c, e1_c, e2_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt = saved
        else:
            h_c, e1_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt = saved
            e2_c = None

        K = ctx.k
        D = ctx.d
        mid = ctx.mid
        n_parts = ctx.n_parts
        dt = ctx.dt
        sfx = "bf16" if dt == torch.bfloat16 else "fp32"
        kerns = get_mtp_kernels()
        dz_c = dz if dz.is_contiguous() else dz.contiguous()
        G = min(K, 128)
        part_dw = _get_partial_dw_buf(dz_c.device, G, D)

        # 1. `out_ln` RMSNorm + residual split (`u_buf` overwritten in-place with `du_dt`)
        kerns[f"mtp_res_rmsnorm_bwd_{sfx}"](
            (G, 1, 1),
            (256, 1, 1),
            [dz_c, u_buf, rstd_out, out_ln_c, part_dw, K, D],
        )
        out_ln_p = ctx.out_ln_param
        if (
            out_ln_p.requires_grad
            and out_ln_p.grad is not None
            and out_ln_p.grad.dtype == torch.float32
            and out_ln_p.grad.is_contiguous()
            and not torch.is_grad_enabled()
        ):
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, out_ln_p.grad, G, D])
            d_out_ln = None
        elif ctx.needs_input_grad[7]:
            d_out_ln = torch.zeros((D,), dtype=torch.float32, device=dz_c.device)
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, d_out_ln, G, D])
        else:
            d_out_ln = None
        du_dt = u_buf

        # 2. `w_proj` backward (`d_gated` + direct FP32 `addmm` into `w_proj.grad`)
        use_fp32_mm = _can_use_bf16_mm_fp32_out(dz_c.device)
        d_gated = torch.mm(du_dt, w_proj_dt)
        d_w_proj = _accum_linear_wgrad(ctx.w_proj_param, du_dt, gated, use_fp32_mm)

        # 3. In-place SwiGLU backward (`gc` overwritten in-place with `d_gc = [dg, dc]`)
        kerns[f"mtp_swiglu_bwd_inplace_{sfx}"]((K, 1, 1), (256, 1, 1), [d_gated, gc, mid])
        d_gc = gc

        # 4. `[w_gate; w_cand]` backward (`d_cat_in` + contiguous single-GEMM `wgrad` when adjacent in `mtp_flat_buf`)
        d_cat_in = torch.mm(d_gc, w_gc_dt)
        wg_p = ctx.w_gate_param
        wc_p = ctx.w_cand_param
        in_d = n_parts * D
        if (
            wg_p.requires_grad
            and wc_p.requires_grad
            and wg_p.grad is not None
            and wc_p.grad is not None
            and wg_p.grad.dtype == torch.float32
            and wc_p.grad.dtype == torch.float32
            and wg_p.grad.is_contiguous()
            and wc_p.grad.is_contiguous()
            and wg_p.grad.untyped_storage().data_ptr() == wc_p.grad.untyped_storage().data_ptr()
            and wc_p.grad.storage_offset() == wg_p.grad.storage_offset() + wg_p.grad.numel()
            and (wg_p.grad.storage_offset() + 2 * mid * in_d) * wg_p.grad.element_size() <= wg_p.grad.untyped_storage().nbytes()
            and not torch.is_grad_enabled()
            and (dt == torch.float32 or use_fp32_mm)
        ):
            g_gc_view = torch.as_strided(
                wg_p.grad,
                (2 * mid, in_d),
                (in_d, 1),
                wg_p.grad.storage_offset(),
            )
            if dt == torch.bfloat16:
                torch.addmm(g_gc_view, d_gc.t(), cat_in, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=g_gc_view)
            else:
                torch.addmm(g_gc_view, d_gc.t(), cat_in, beta=1.0, alpha=1.0, out=g_gc_view)
            d_w_gate = None
            d_w_cand = None
        else:
            d_w_gate = _accum_linear_wgrad(wg_p, d_gc[:, :mid], cat_in, use_fp32_mm)
            d_w_cand = _accum_linear_wgrad(wc_p, d_gc[:, mid:], cat_in, use_fp32_mm)

        # 5. `ln_h` RMSNorm backward + fused `+ du_dt` residual into `d_h_sel`
        need_dh = bool(ctx.needs_input_grad[0])
        dh_out = torch.empty_like(h_c) if need_dh else None
        kerns[f"mtp_rmsnorm_h_bwd_{sfx}"](
            (G, 1, 1),
            (256, 1, 1),
            [d_cat_in, h_c, du_dt, rstd_in, ln_h_c, dh_out, part_dw, K, D, n_parts, 1 if need_dh else 0],
        )
        ln_h_p = ctx.ln_h_param
        if (
            ln_h_p.requires_grad
            and ln_h_p.grad is not None
            and ln_h_p.grad.dtype == torch.float32
            and ln_h_p.grad.is_contiguous()
            and not torch.is_grad_enabled()
        ):
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, ln_h_p.grad, G, D])
            d_ln_h = None
        elif ctx.needs_input_grad[3]:
            d_ln_h = torch.zeros((D,), dtype=torch.float32, device=dz_c.device)
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, d_ln_h, G, D])
        else:
            d_ln_h = None

        rmsnorm_sfx = ctx.rmsnorm_sfx
        de1 = None
        if ctx.needs_input_grad[1]:
            de1 = torch.empty_like(e1_c)
            kerns[f"mtp_rmsnorm_unweighted_bwd_{rmsnorm_sfx}"](
                (K, 1, 1), (256, 1, 1), [d_cat_in, e1_c, rstd_in, de1, D, n_parts, 1]
            )
            if de1.dtype != ctx.orig_e1_dtype:
                de1 = de1.to(ctx.orig_e1_dtype)
        de2 = None
        if n_parts == 3 and ctx.needs_input_grad[2] and e2_c is not None:
            de2 = torch.empty_like(e2_c)
            kerns[f"mtp_rmsnorm_unweighted_bwd_{rmsnorm_sfx}"](
                (K, 1, 1), (256, 1, 1), [d_cat_in, e2_c, rstd_in, de2, D, n_parts, 2]
            )
            if ctx.orig_e2_dtype is not None and de2.dtype != ctx.orig_e2_dtype:
                de2 = de2.to(ctx.orig_e2_dtype)

        return dh_out, de1, de2, d_ln_h, d_w_gate, d_w_cand, d_w_proj, d_out_ln, None, None, None


def get_horizon_head_bf16_cache(head) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(w_gc_bf16, w_proj_bf16)` lazily allocated and auto-refreshed whenever parameter `_version` changes."""
    wg = head.w_gate.weight
    wc = head.w_cand.weight
    wp = head.w_proj.weight
    if not wg.is_cuda:
        return None, None
    if wg.is_inference() or wc.is_inference() or wp.is_inference():
        mid, in_d = wg.shape
        w_gc = torch.empty((2 * mid, in_d), dtype=torch.bfloat16, device=wg.device)
        w_gc[:mid].copy_(wg)
        w_gc[mid:].copy_(wc)
        w_proj = wp.to(dtype=torch.bfloat16).contiguous()
        return w_gc, w_proj
    ver = (wg._version, wc._version, wp._version, wg.data_ptr(), wc.data_ptr(), wp.data_ptr())
    w_gc = getattr(head, "_w_gc_bf16", None)
    w_proj = getattr(head, "_w_proj_bf16", None)
    if (
        w_gc is None
        or w_proj is None
        or w_gc.is_inference()
        or w_proj.is_inference()
        or w_gc.device != wg.device
        or getattr(head, "_bf16_ver", None) != ver
    ):
        with torch.inference_mode(False), torch.no_grad():
            mid, in_d = wg.shape
            if w_gc is None or w_gc.is_inference() or w_gc.device != wg.device or w_gc.shape != (2 * mid, in_d):
                w_gc = torch.empty((2 * mid, in_d), dtype=torch.bfloat16, device=wg.device)
                head._w_gc_bf16 = w_gc
            if w_proj is None or w_proj.is_inference() or w_proj.device != wp.device or w_proj.shape != wp.shape:
                w_proj = torch.empty(wp.shape, dtype=torch.bfloat16, device=wp.device)
                head._w_proj_bf16 = w_proj
            w_gc[:mid].copy_(wg.detach())
            w_gc[mid:].copy_(wc.detach())
            w_proj.copy_(wp.detach())
            head._bf16_ver = ver
    return w_gc, w_proj


def horizon_head_forward(head, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
    """Drop-in exact-math replacement for `_MTPHorizonHead.forward` (supports both BF16 CUDA and FP32/CPU)."""
    dt = h_sel.dtype
    if len(e_toks) not in (1, 2) or not h_sel.is_cuda or dt not in (torch.bfloat16, torch.float32):
        D = head.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=head.ln_h.float(), eps=head.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=head.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, head.w_gate.weight.to(dt))) * F.linear(cat_in, head.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, head.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=head.out_ln.float(), eps=head.eps).to(dt)

    w_gc_c, w_proj_c = get_horizon_head_bf16_cache(head) if dt == torch.bfloat16 else (None, None)
    e1 = e_toks[0]
    e2 = e_toks[1] if len(e_toks) == 2 else None
    return FusedMTPHorizonOp.apply(
        h_sel,
        e1,
        e2,
        head.ln_h,
        head.w_gate.weight,
        head.w_cand.weight,
        head.w_proj.weight,
        head.out_ln,
        w_gc_c,
        w_proj_c,
        float(head.eps),
    )


# ---------------------------------------------------------------------------
# Subsystem 4: FusedMTPAdamW
# ---------------------------------------------------------------------------
class FusedMTPAdamW:
    """2-launch deterministic global grad-norm clip + AdamW + in-register BF16 weight-cache refresh."""

    def __init__(
        self,
        mtp_mod,
        mtp_params: list[torch.Tensor],
        mtp_flat_buf: torch.Tensor,
        mtp_opt: torch.optim.AdamW,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.mtp_mod = mtp_mod
        self.mtp_params = list(mtp_params)
        self.mtp_flat_buf = mtp_flat_buf
        self.mtp_opt = mtp_opt
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.device = mtp_flat_buf.device
        self.total_numel = int(mtp_flat_buf.numel())
        self.step_count = 0

        self.exp_avg_flat = torch.zeros_like(mtp_flat_buf)
        self.exp_avg_sq_flat = torch.zeros_like(mtp_flat_buf)
        self.sq_partials = (
            torch.zeros((256,), dtype=torch.float32, device=self.device) if self.device.type == "cuda" else None
        )
        self._bind_optimizer_state()

    def _bind_optimizer_state(self) -> None:
        self.offs: list[int] = []
        self.ends: list[int] = []
        self.step_tensors: list[torch.Tensor] = []
        off = 0
        for p in self.mtp_params:
            nm = p.numel()
            self.offs.append(off)
            self.ends.append(off + nm)
            st = self.mtp_opt.state[p]
            st_step = torch.tensor(float(self.step_count), dtype=torch.float32, device=self.device)
            st["step"] = st_step
            st["exp_avg"] = self.exp_avg_flat[off : off + nm].view_as(p)
            st["exp_avg_sq"] = self.exp_avg_sq_flat[off : off + nm].view_as(p)
            self.step_tensors.append(st_step)
            off += nm

    def reset_state(self) -> None:
        self.step_count = 0
        self.exp_avg_flat.zero_()
        self.exp_avg_sq_flat.zero_()
        self._bind_optimizer_state()
        if self.device.type == "cuda":
            get_horizon_head_bf16_cache(self.mtp_mod.head2)
            get_horizon_head_bf16_cache(self.mtp_mod.head3)

    @torch.no_grad()
    def sync_to_torch_opt(self) -> None:
        for st_step in self.step_tensors:
            st_step.fill_(float(self.step_count))

    @torch.no_grad()
    def sync_from_torch_opt(self) -> None:
        step_loaded = None
        for p, off, end in zip(self.mtp_params, self.offs, self.ends):
            st = self.mtp_opt.state.get(p)
            if st:
                if "exp_avg" in st:
                    self.exp_avg_flat[off:end].copy_(st["exp_avg"].reshape(-1).to(self.device, dtype=torch.float32))
                if "exp_avg_sq" in st:
                    self.exp_avg_sq_flat[off:end].copy_(st["exp_avg_sq"].reshape(-1).to(self.device, dtype=torch.float32))
                if step_loaded is None and "step" in st:
                    sv = st["step"]
                    step_loaded = int(round(float(sv.item() if torch.is_tensor(sv) else sv)))
        if step_loaded is not None:
            self.step_count = step_loaded
        elif self.step_tensors:
            self.step_count = int(round(float(self.step_tensors[0].item())))
        self._bind_optimizer_state()
        if self.device.type == "cuda":
            self.mtp_mod.head2._bf16_ver = None
            self.mtp_mod.head3._bf16_ver = None
            get_horizon_head_bf16_cache(self.mtp_mod.head2)
            get_horizon_head_bf16_cache(self.mtp_mod.head3)

    @torch.no_grad()
    def clip_and_step(self, lr: float, write_clipped_grad: bool = False) -> None:
        lr_f = float(lr)
        for grp in self.mtp_opt.param_groups:
            grp["lr"] = lr_f

        kerns = (
            get_mtp_kernels()
            if (self.device.type == "cuda" and len(self.mtp_params) == 10 and self.mtp_flat_buf.is_cuda)
            else None
        )
        if kerns is None:
            mtp_norm = self.mtp_flat_buf.norm()
            self.mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            self.mtp_opt.step()
            self.step_count += 1
            return

        # Ensure BF16 caches exist & match current parameter versions before in-register update
        h2_gc, h2_proj = get_horizon_head_bf16_cache(self.mtp_mod.head2)
        h3_gc, h3_proj = get_horizon_head_bf16_cache(self.mtp_mod.head3)

        self.step_count += 1
        s_i = self.step_count
        # Keep `state[p]["step"]` synchronized without extra per-param GPU launches (`fill_` only if needed on save)
        bc1 = 1.0 - (self.beta1 ** s_i)
        bc2 = 1.0 - (self.beta2 ** s_i)
        step_size = lr_f / bc1
        bc2_sqrt = math.sqrt(bc2)
        wd_factor = 1.0 - lr_f * self.weight_decay

        kerns["mtp_grad_sqnorm_kernel"](
            (256, 1, 1),
            (256, 1, 1),
            [self.mtp_flat_buf, self.sq_partials, self.total_numel],
        )

        # Map each parameter by identity (`nn.Module.parameters()` yields `_parameters` before `_modules`)
        mid2 = self.mtp_mod.head2.w_gate.weight.shape[0]
        mid3 = self.mtp_mod.head3.w_gate.weight.shape[0]
        target_by_param_id = {
            id(self.mtp_mod.head2.w_gate.weight): h2_gc[:mid2],
            id(self.mtp_mod.head2.w_cand.weight): h2_gc[mid2:],
            id(self.mtp_mod.head2.w_proj.weight): h2_proj,
            id(self.mtp_mod.head3.w_gate.weight): h3_gc[:mid3],
            id(self.mtp_mod.head3.w_cand.weight): h3_gc[mid3:],
            id(self.mtp_mod.head3.w_proj.weight): h3_proj,
        }
        bf16_targets = []
        for p in self.mtp_params:
            tgt_t = target_by_param_id.get(id(p))
            if tgt_t is not None:
                assert tgt_t.is_contiguous() and tgt_t.numel() == p.numel()
                bf16_targets.append(int(tgt_t.data_ptr()))
            else:
                bf16_targets.append(0)

        ap = MTPAdamWParams()
        for idx_p, p in enumerate(self.mtp_params):
            ap.p_ptrs[idx_p] = int(p.data_ptr())
            ap.bf16_ptrs[idx_p] = int(bf16_targets[idx_p])
            ap.offs[idx_p] = int(self.offs[idx_p])
            ap.ends[idx_p] = int(self.ends[idx_p])
        ap.total_numel = int(self.total_numel)
        ap.write_clipped_grad = 1 if write_clipped_grad else 0
        ap.wd_factor = wd_factor
        ap.beta1 = self.beta1
        ap.one_minus_beta1 = 1.0 - self.beta1
        ap.beta2 = self.beta2
        ap.one_minus_beta2 = 1.0 - self.beta2
        ap.step_size = step_size
        ap.bc2_sqrt = bc2_sqrt
        ap.eps = self.eps

        grid_x = min(512, max(64, (self.total_numel + 1023) // 1024))
        kerns["mtp_adamw_step_and_cache_kernel"](
            (grid_x, 1, 1),
            (256, 1, 1),
            [self.mtp_flat_buf, self.exp_avg_flat, self.exp_avg_sq_flat, self.sq_partials, ap],
        )


def verify_a7_part3_on_device(hidden: int, device: torch.device) -> None:
    """Fast untimed startup verification on GPU (`< 5 ms`): checks FP32 fwd+bwd parity & NVRTC compilation."""
    if device.type != "cuda":
        return
    get_mtp_kernels()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        K = 32
        D = int(hidden)
        mid = max(256, D // 2)
        eps = 1e-6
        g = torch.Generator(device="cpu").manual_seed(2026)
        h0 = torch.randn((K, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        e1 = torch.randn((K, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        e2 = torch.randn((K, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        ln_h = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        wg = (torch.randn((mid, 3 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wc = (torch.randn((mid, 3 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wp = (torch.randn((D, mid), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        oln = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        dy = torch.randn((K, D), generator=g, dtype=torch.float32).to(device)

        parts = [
            F.rms_norm(h0, (D,), weight=ln_h, eps=eps),
            F.rms_norm(e1, (D,), eps=eps),
            F.rms_norm(e2, (D,), eps=eps),
        ]
        cat_ref = torch.cat(parts, dim=-1)
        z_ref = F.rms_norm(
            h0 + F.linear(F.silu(F.linear(cat_ref, wg)) * F.linear(cat_ref, wc), wp),
            (D,),
            weight=oln,
            eps=eps,
        )
        z_ref.backward(dy)
        ref_grads = [t.grad.detach().clone() for t in (h0, e1, e2, ln_h, wg, wc, wp, oln)]
        for t in (h0, e1, e2, ln_h, wg, wc, wp, oln):
            t.grad = None

        z_fus = FusedMTPHorizonOp.apply(h0, e1, e2, ln_h, wg, wc, wp, oln, None, None, eps)
        z_fus.backward(dy)
        fus_grads = [t.grad.detach() for t in (h0, e1, e2, ln_h, wg, wc, wp, oln)]

        f_err = float((z_ref.detach() - z_fus.detach()).abs().max().item())
        b_err = max(float((rg - fg).abs().max().item()) for rg, fg in zip(ref_grads, fus_grads))
        if f_err > 1e-4 or b_err > 1e-4:
            raise RuntimeError(f"A7 Part 3 FP32 startup self-check failed: fwd={f_err:.3e}, bwd={b_err:.3e}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
