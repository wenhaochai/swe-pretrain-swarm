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


class _StrictCStruct(ctypes.Structure):
    __slots__ = ()


class PrepParams(_StrictCStruct):
    __slots__ = ()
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


class MTPAdamWParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("p_ptrs", ctypes.c_uint64 * 10),
        ("bf16_ptrs", ctypes.c_uint64 * 10),
        ("offs", ctypes.c_int32 * 10),
        ("ends", ctypes.c_int32 * 10),
        ("total_numel", ctypes.c_int32),
        ("write_clipped_grad", ctypes.c_int32),
        ("zero_grad", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("wd_factor", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("one_minus_beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("one_minus_beta2", ctypes.c_float),
        ("step_size", ctypes.c_float),
        ("bc2_sqrt", ctypes.c_float),
        ("eps", ctypes.c_float),
    ]


class F32Scalar(_StrictCStruct):
    __slots__ = ()
    _fields_ = [("v", ctypes.c_float)]


class TopkRadixParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("score2", ctypes.c_uint64),
        ("score3", ctypes.c_uint64),
        ("idx2", ctypes.c_uint64),
        ("idx3", ctypes.c_uint64),
        ("n_micro", ctypes.c_int32),
        ("stride2", ctypes.c_int32),
        ("stride3", ctypes.c_int32),
        ("S2", ctypes.c_int32),
        ("S3", ctypes.c_int32),
        ("k2", ctypes.c_int32),
        ("k3", ctypes.c_int32),
        ("do_m2", ctypes.c_int32),
    ]


class DualMultiNormFwdParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("h2", ctypes.c_uint64),
        ("e2_1", ctypes.c_uint64),
        ("h3", ctypes.c_uint64),
        ("e3_1", ctypes.c_uint64),
        ("e3_2", ctypes.c_uint64),
        ("ln_h2", ctypes.c_uint64),
        ("ln_h3", ctypes.c_uint64),
        ("cat2", ctypes.c_uint64),
        ("cat3", ctypes.c_uint64),
        ("rstd2", ctypes.c_uint64),
        ("rstd3", ctypes.c_uint64),
        ("K2", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("rstd_stride2", ctypes.c_int32),
        ("rstd_stride3", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("pad0", ctypes.c_int32),
    ]


class DualResNormBwdParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("dz2", ctypes.c_uint64),
        ("dz3", ctypes.c_uint64),
        ("u_both", ctypes.c_uint64),
        ("rstd_out_both", ctypes.c_uint64),
        ("out_ln2", ctypes.c_uint64),
        ("out_ln3", ctypes.c_uint64),
        ("part_dw_both", ctypes.c_uint64),
        ("dw_acc2", ctypes.c_uint64),
        ("dw_acc3", ctypes.c_uint64),
        ("retire_cnt", ctypes.c_uint64),
        ("K2", ctypes.c_int32),
        ("K3", ctypes.c_int32),
        ("G2", ctypes.c_int32),
        ("G3", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


class DualHorizonBwdParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("d_cat2", ctypes.c_uint64),
        ("d_cat3", ctypes.c_uint64),
        ("h2", ctypes.c_uint64),
        ("h3", ctypes.c_uint64),
        ("du_both", ctypes.c_uint64),
        ("rstd2", ctypes.c_uint64),
        ("rstd3", ctypes.c_uint64),
        ("ln_h2", ctypes.c_uint64),
        ("ln_h3", ctypes.c_uint64),
        ("dh2_out", ctypes.c_uint64),
        ("dh3_out", ctypes.c_uint64),
        ("part_dw_both", ctypes.c_uint64),
        ("dw_acc2", ctypes.c_uint64),
        ("dw_acc3", ctypes.c_uint64),
        ("retire_cnt", ctypes.c_uint64),
        ("K2", ctypes.c_int32),
        ("K3", ctypes.c_int32),
        ("G2", ctypes.c_int32),
        ("G3", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("rstd_stride2", ctypes.c_int32),
        ("rstd_stride3", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


class DualUnweightedBwdParams(_StrictCStruct):
    __slots__ = ()
    _fields_ = [
        ("d_cat2", ctypes.c_uint64),
        ("d_cat3", ctypes.c_uint64),
        ("e2_1", ctypes.c_uint64),
        ("e3_1", ctypes.c_uint64),
        ("e3_2", ctypes.c_uint64),
        ("rstd2", ctypes.c_uint64),
        ("rstd3", ctypes.c_uint64),
        ("de2_1", ctypes.c_uint64),
        ("de3_1", ctypes.c_uint64),
        ("de3_2", ctypes.c_uint64),
        ("n0", ctypes.c_int32),
        ("n1", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("rstd_stride2", ctypes.c_int32),
        ("rstd_stride3", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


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

struct TopkRadixParams {
    u64 score2;
    u64 score3;
    u64 idx2;
    u64 idx3;
    int n_micro;
    int stride2;
    int stride3;
    int S2;
    int S3;
    int k2;
    int k3;
    int do_m2;
};

struct MTPAdamWParams {
    u64 p_ptrs[10];
    u64 bf16_ptrs[10];
    int offs[10];
    int ends[10];
    int total_numel;
    int write_clipped_grad;
    int zero_grad;
    int pad0;
    float wd_factor;
    float beta1;
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;
    float bc2_sqrt;
    float eps;
};

struct DualMultiNormFwdParams {
    u64 h2;
    u64 e2_1;
    u64 h3;
    u64 e3_1;
    u64 e3_2;
    u64 ln_h2;
    u64 ln_h3;
    u64 cat2;
    u64 cat3;
    u64 rstd2;
    u64 rstd3;
    int K2;
    int D;
    int rstd_stride2;
    int rstd_stride3;
    float eps;
    int pad0;
};

struct DualResNormBwdParams {
    u64 dz2;
    u64 dz3;
    u64 u_both;
    u64 rstd_out_both;
    u64 out_ln2;
    u64 out_ln3;
    u64 part_dw_both;
    u64 dw_acc2;
    u64 dw_acc3;
    u64 retire_cnt;
    int K2;
    int K3;
    int G2;
    int G3;
    int D;
    int pad0;
};

struct DualHorizonBwdParams {
    u64 d_cat2;
    u64 d_cat3;
    u64 h2;
    u64 h3;
    u64 du_both;
    u64 rstd2;
    u64 rstd3;
    u64 ln_h2;
    u64 ln_h3;
    u64 dh2_out;
    u64 dh3_out;
    u64 part_dw_both;
    u64 dw_acc2;
    u64 dw_acc3;
    u64 retire_cnt;
    int K2;
    int K3;
    int G2;
    int G3;
    int D;
    int rstd_stride2;
    int rstd_stride3;
    int pad0;
};

struct DualUnweightedBwdParams {
    u64 d_cat2;
    u64 d_cat3;
    u64 e2_1;
    u64 e3_1;
    u64 e3_2;
    u64 rstd2;
    u64 rstd3;
    u64 de2_1;
    u64 de3_1;
    u64 de3_2;
    int n0;
    int n1;
    int D;
    int rstd_stride2;
    int rstd_stride3;
    int pad0;
};

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ void stcg_f32(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ u32 float_to_ord_u32(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7fffffffu) == 0u) return 0x80000000u;
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ u32 warp_min_u32(u32 v) {
#if __CUDA_ARCH__ >= 800
    u32 r;
    asm("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        u32 o = __shfl_xor_sync(0xffffffffu, v, m);
        if (o < v) v = o;
    }
    return v;
#endif
}

__device__ __forceinline__ u32 warp_max_u32(u32 v) {
#if __CUDA_ARCH__ >= 800
    u32 r;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
#else
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        u32 o = __shfl_xor_sync(0xffffffffu, v, m);
        if (o > v) v = o;
    }
    return v;
#endif
}

__device__ __forceinline__ u32 match_any_u32(u32 key) {
#if __CUDA_ARCH__ >= 700
    u32 peers;
    asm("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(key));
    return peers;
#else
    return __match_any_sync(0xffffffffu, key);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem9) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        smem9[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem9[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            tot += __shfl_xor_sync(0xffffffffu, tot, mask);
        }
        if (lane == 0) {
            smem9[8] = tot;
        }
    }
    __syncthreads();
    return smem9[8];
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
    __shared__ float sm_red[9];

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

        if (p.do_m3 && idx < N - 1) {
            const i64 o3_sc = (i64)m_i * (i64)(N - 1) + idx;
            if (idx < N - 2) {
                const i64 o3 = (i64)m_i * (i64)(N - 2) + idx;
                const bool v3 = is_valid && (sm_valid[tid + 1] != 0u) && (sm_valid[tid + 2] != 0u);
                const float w3 = v3 ? sm_mtp[tid + 2] : 0.0f;
                const float r3 = score3_all[o3_sc];
                w3_cand_all[o3] = w3;
                score3_all[o3_sc] = __fadd_rn(w3, __fmul_rn(r3, (w3 > 0.0f) ? 1e-4f : 0.0f));
            } else {
                score3_all[o3_sc] = -1.0f;
            }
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
    __shared__ float sm_red[9];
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

extern "C" __global__ __launch_bounds__(256, 4)
void doc_boundaries_all_micro_kernel(
    const i64* __restrict__ ids_all,
    int* __restrict__ cu_all,
    int* __restrict__ doc_meta,
    int N_loc,
    int T,
    int eos_id
) {
    __shared__ int sm_warp_cnt[8];
    __shared__ int sm_warp_exc[8];
    __shared__ int sm_tile_sum;

    const int m_i = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const u32 lane_mask_lt = (1u << lane) - 1u;

    int* cu_m = cu_all + (i64)m_i * (i64)(N_loc + 1);
    if (N_loc <= 0 || T <= 0) {
        if (tid == 0) {
            cu_m[0] = 0;
            doc_meta[m_i * 2 + 0] = 0;
            doc_meta[m_i * 2 + 1] = 0;
        }
        return;
    }

    const i64* ids_m = ids_all + (i64)m_i * (i64)N_loc;
    int total_docs = 0;
    for (int base = 0; base < N_loc; base += 256) {
        const int idx = base + tid;
        bool is_start = false;
        if (idx < N_loc) {
            const int col = idx % T;
            is_start = (col == 0) || (ids_m[idx - 1] == (i64)eos_id);
        }
        const u32 mask = __ballot_sync(0xffffffffu, is_start);
        const int w_cnt = __popc(mask);
        const int w_off = __popc(mask & lane_mask_lt);
        if (lane == 0) {
            sm_warp_cnt[warp] = w_cnt;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sm_warp_exc[w] = acc;
                acc += sm_warp_cnt[w];
            }
            sm_tile_sum = acc;
        }
        __syncthreads();
        if (is_start) {
            cu_m[total_docs + sm_warp_exc[warp] + w_off] = idx;
        }
        total_docs += sm_tile_sum;
        __syncthreads();
    }

    if (tid == 0) {
        cu_m[total_docs] = N_loc;
    }
    __syncthreads();

    int local_max = 0;
    for (int d = tid; d < total_docs; d += 256) {
        const int len = cu_m[d + 1] - cu_m[d];
        if (len > local_max) local_max = len;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, local_max, mask);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) {
        sm_warp_cnt[warp] = local_max;
    }
    __syncthreads();
    if (tid == 0) {
        int mx = sm_warp_cnt[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_warp_cnt[w] > mx) mx = sm_warp_cnt[w];
        }
        doc_meta[m_i * 2 + 0] = total_docs;
        doc_meta[m_i * 2 + 1] = mx;
    }
}

extern "C" __global__ __launch_bounds__(512, 2)
void mtp_topk_radix_idx_kernel(const __grid_constant__ TopkRadixParams p) {
    __shared__ u32 sm_hist[256];
    __shared__ u32 sm_min_u;
    __shared__ u32 sm_max_u;
    __shared__ u32 sm_prefix;
    __shared__ int sm_k_rem;
    __shared__ int sm_done;
    __shared__ u32 sm_piv_u;
    __shared__ u32 sm_warp_scan[16];
    __shared__ u32 sm_tile_tot;

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool is_m2 = (p.do_m2 != 0) && (bid < p.n_micro);
    const int m_i = is_m2 ? bid : (bid - ((p.do_m2 != 0) ? p.n_micro : 0));
    const float* row_ptr = reinterpret_cast<const float*>(is_m2 ? p.score2 : p.score3)
        + (i64)m_i * (i64)(is_m2 ? p.stride2 : p.stride3);
    i64* dst_idx = reinterpret_cast<i64*>(is_m2 ? p.idx2 : p.idx3)
        + (i64)m_i * (i64)(is_m2 ? p.k2 : p.k3);
    const int S = is_m2 ? p.S2 : p.S3;
    const int k = is_m2 ? p.k2 : p.k3;

    if (k <= 0 || S <= 0) return;
    if (k >= S) {
        for (int i = tid; i < k; i += 512) {
            dst_idx[i] = (i64)((i < S) ? i : 0);
        }
        return;
    }

    if (tid == 0) {
        sm_prefix = 0u;
        sm_k_rem = k;
        sm_done = 0;
        sm_piv_u = 0u;
    }
    __syncthreads();

    const int shift_back = (int)(((u64)row_ptr >> 2) & 3ULL);

    for (int p_idx = 0; p_idx < 4; ++p_idx) {
        if (tid < 256) {
            sm_hist[tid] = 0u;
        }
        if (tid == 0) {
            sm_min_u = 0xffffffffu;
            sm_max_u = 0u;
        }
        __syncthreads();

        const int shift = 24 - 8 * p_idx;
        const u32 mask = (p_idx == 0) ? 0u : (0xffffffffu << (32 - 8 * p_idx));
        const u32 prefix = sm_prefix;

        u32 local_min = 0xffffffffu;
        u32 local_max = 0u;

        for (int tile_start = -shift_back; tile_start < S; tile_start += 2048) {
            const int idx0 = tile_start + tid * 4;
            u32 u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            bool m0 = false, m1 = false, m2 = false, m3 = false;

            if (idx0 >= 0 && idx0 + 4 <= S) {
                const float4 f4 = *reinterpret_cast<const float4*>(row_ptr + idx0);
                u0 = float_to_ord_u32(f4.x);
                u1 = float_to_ord_u32(f4.y);
                u2 = float_to_ord_u32(f4.z);
                u3 = float_to_ord_u32(f4.w);
                m0 = ((u0 & mask) == prefix);
                m1 = ((u1 & mask) == prefix);
                m2 = ((u2 & mask) == prefix);
                m3 = ((u3 & mask) == prefix);
            } else {
                if (idx0 + 0 >= 0 && idx0 + 0 < S) { u0 = float_to_ord_u32(row_ptr[idx0 + 0]); m0 = ((u0 & mask) == prefix); }
                if (idx0 + 1 >= 0 && idx0 + 1 < S) { u1 = float_to_ord_u32(row_ptr[idx0 + 1]); m1 = ((u1 & mask) == prefix); }
                if (idx0 + 2 >= 0 && idx0 + 2 < S) { u2 = float_to_ord_u32(row_ptr[idx0 + 2]); m2 = ((u2 & mask) == prefix); }
                if (idx0 + 3 >= 0 && idx0 + 3 < S) { u3 = float_to_ord_u32(row_ptr[idx0 + 3]); m3 = ((u3 & mask) == prefix); }
            }

            if (m0) { if (u0 < local_min) local_min = u0; if (u0 > local_max) local_max = u0; }
            if (m1) { if (u1 < local_min) local_min = u1; if (u1 > local_max) local_max = u1; }
            if (m2) { if (u2 < local_min) local_min = u2; if (u2 > local_max) local_max = u2; }
            if (m3) { if (u3 < local_min) local_min = u3; if (u3 > local_max) local_max = u3; }

            const u32 b0 = (u0 >> shift) & 0xffu;
            const u32 b1 = (u1 >> shift) & 0xffu;
            const u32 b2 = (u2 >> shift) & 0xffu;
            const u32 b3 = (u3 >> shift) & 0xffu;
            const u32 b_lane0 = __shfl_sync(0xffffffffu, b0, 0);
            const bool same_b4 = m0 && m1 && m2 && m3 && (b0 == b1) && (b0 == b2) && (b0 == b3);
            if (__all_sync(0xffffffffu, same_b4 && (b0 == b_lane0))) {
                if (lane == 0) {
                    atomicAdd(&sm_hist[b_lane0], 128u);
                }
            } else {
                const u32 p0 = match_any_u32(m0 ? b0 : 0xffffffffu);
                if (m0 && lane == (__ffs(p0) - 1)) atomicAdd(&sm_hist[b0], (u32)__popc(p0));
                const u32 p1 = match_any_u32(m1 ? b1 : 0xffffffffu);
                if (m1 && lane == (__ffs(p1) - 1)) atomicAdd(&sm_hist[b1], (u32)__popc(p1));
                const u32 p2 = match_any_u32(m2 ? b2 : 0xffffffffu);
                if (m2 && lane == (__ffs(p2) - 1)) atomicAdd(&sm_hist[b2], (u32)__popc(p2));
                const u32 p3 = match_any_u32(m3 ? b3 : 0xffffffffu);
                if (m3 && lane == (__ffs(p3) - 1)) atomicAdd(&sm_hist[b3], (u32)__popc(p3));
            }
        }

        const u32 w_min = warp_min_u32(local_min);
        const u32 w_max = warp_max_u32(local_max);
        if (lane == 0 && w_min <= w_max) {
            atomicMin(&sm_min_u, w_min);
            atomicMax(&sm_max_u, w_max);
        }
        __syncthreads();

        if (tid == 0) {
            if (sm_min_u == sm_max_u) {
                sm_piv_u = sm_min_u;
                sm_done = 1;
            } else {
                int rem = sm_k_rem;
                u32 chosen_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    const int c = (int)sm_hist[b];
                    if (c >= rem) {
                        chosen_b = (u32)b;
                        break;
                    }
                    rem -= c;
                }
                sm_k_rem = rem;
                if (p_idx == 3) {
                    sm_piv_u = sm_prefix | chosen_b;
                    sm_done = 1;
                } else {
                    sm_prefix |= (chosen_b << shift);
                }
            }
        }
        __syncthreads();
        if (sm_done) break;
    }

    const u32 piv_u = sm_piv_u;
    const u32 need_eq = (u32)sm_k_rem;
    const u32 cnt_gt = (u32)k - need_eq;
    u32 gt_written = 0u;
    u32 eq_written = 0u;

    for (int tile_start = -shift_back; tile_start < S; tile_start += 2048) {
        const int idx0 = tile_start + tid * 4;
        const bool want_eq = (eq_written < need_eq);
        u32 u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
        bool v0 = false, v1 = false, v2 = false, v3 = false;

        if (idx0 >= 0 && idx0 + 4 <= S) {
            const float4 f4 = *reinterpret_cast<const float4*>(row_ptr + idx0);
            u0 = float_to_ord_u32(f4.x); v0 = true;
            u1 = float_to_ord_u32(f4.y); v1 = true;
            u2 = float_to_ord_u32(f4.z); v2 = true;
            u3 = float_to_ord_u32(f4.w); v3 = true;
        } else {
            if (idx0 + 0 >= 0 && idx0 + 0 < S) { u0 = float_to_ord_u32(row_ptr[idx0 + 0]); v0 = true; }
            if (idx0 + 1 >= 0 && idx0 + 1 < S) { u1 = float_to_ord_u32(row_ptr[idx0 + 1]); v1 = true; }
            if (idx0 + 2 >= 0 && idx0 + 2 < S) { u2 = float_to_ord_u32(row_ptr[idx0 + 2]); v2 = true; }
            if (idx0 + 3 >= 0 && idx0 + 3 < S) { u3 = float_to_ord_u32(row_ptr[idx0 + 3]); v3 = true; }
        }

        const u32 gt_c = (u32)(v0 && u0 > piv_u) + (u32)(v1 && u1 > piv_u)
                       + (u32)(v2 && u2 > piv_u) + (u32)(v3 && u3 > piv_u);
        const u32 eq_c = want_eq
            ? ((u32)(v0 && u0 == piv_u) + (u32)(v1 && u1 == piv_u)
             + (u32)(v2 && u2 == piv_u) + (u32)(v3 && u3 == piv_u))
            : 0u;
        const u32 packed = gt_c | (eq_c << 16);

        u32 w_scan = packed;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const u32 n = __shfl_up_sync(0xffffffffu, w_scan, off);
            if (lane >= off) w_scan += n;
        }
        if (lane == 31) {
            sm_warp_scan[warp] = w_scan;
        }
        __syncthreads();

        if (warp == 0) {
            u32 wv = (lane < 16) ? sm_warp_scan[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const u32 n = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += n;
            }
            if (lane < 16) {
                sm_warp_scan[lane] = wv;
            }
            if (lane == 15) {
                sm_tile_tot = wv;
            }
        }
        __syncthreads();

        const u32 exc = ((warp > 0) ? sm_warp_scan[warp - 1] : 0u) + w_scan - packed;
        u32 gt_pos = gt_written + (exc & 0xffffu);
        u32 eq_pos = eq_written + (exc >> 16);

        if (v0) {
            if (u0 > piv_u) dst_idx[gt_pos++] = (i64)(idx0 + 0);
            else if (want_eq && u0 == piv_u && eq_pos < need_eq) dst_idx[cnt_gt + (eq_pos++)] = (i64)(idx0 + 0);
        }
        if (v1) {
            if (u1 > piv_u) dst_idx[gt_pos++] = (i64)(idx0 + 1);
            else if (want_eq && u1 == piv_u && eq_pos < need_eq) dst_idx[cnt_gt + (eq_pos++)] = (i64)(idx0 + 1);
        }
        if (v2) {
            if (u2 > piv_u) dst_idx[gt_pos++] = (i64)(idx0 + 2);
            else if (want_eq && u2 == piv_u && eq_pos < need_eq) dst_idx[cnt_gt + (eq_pos++)] = (i64)(idx0 + 2);
        }
        if (v3) {
            if (u3 > piv_u) dst_idx[gt_pos++] = (i64)(idx0 + 3);
            else if (want_eq && u3 == piv_u && eq_pos < need_eq) dst_idx[cnt_gt + (eq_pos++)] = (i64)(idx0 + 3);
        }

        const u32 tile_tot = sm_tile_tot;
        gt_written += (tile_tot & 0xffffu);
        const u32 next_eq = eq_written + (tile_tot >> 16);
        eq_written = (next_eq < need_eq) ? next_eq : need_eq;
        if (gt_written >= cnt_gt && eq_written >= need_eq) break;
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void gather_mtp_sel_parallel_kernel(
    const i64* __restrict__ tgt_all,
    const float* __restrict__ w2_cand_all,
    const i64* __restrict__ idx2_all,
    const float* __restrict__ w3_cand_all,
    const i64* __restrict__ idx3_all,
    float* __restrict__ w2_sel_all,
    i64* __restrict__ tgt2_all,
    float* __restrict__ w3_sel_all,
    i64* __restrict__ tgt3_all,
    i64* __restrict__ tok_emb_ids_all,
    float* __restrict__ part_s23,
    const float* __restrict__ block_w_sums,
    float* __restrict__ w_stats,
    u32* __restrict__ retire_cnt,
    int n_micro,
    int N_loc,
    int k2,
    int k3,
    int tot_wb
) {
    __shared__ float sm_red0[9];
    __shared__ float sm_red2[9];
    __shared__ float sm_red3[9];
    __shared__ int sm_is_last;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int gid = (int)blockIdx.x * 256 + tid;
    const int G_gather = (int)gridDim.x;
    const int stride = G_gather * 256;
    const int tot2 = n_micro * k2;
    const int tot3 = n_micro * k3;
    const int tot_items = tot2 + tot3;
    const int emb_stride = k2 + 2 * k3;

    float s2 = 0.0f;
    float s3 = 0.0f;
    for (int item = gid; item < tot_items; item += stride) {
        if (item < tot2) {
            const int linear = item;
            const int m_i = linear / k2;
            const int j = linear - m_i * k2;
            const i64 pos = idx2_all[linear];
            const float wv = w2_cand_all[(i64)m_i * (i64)(N_loc - 1) + pos];
            w2_sel_all[linear] = wv;
            s2 += wv;
            const i64* tgt_m = tgt_all + (i64)m_i * (i64)N_loc;
            tok_emb_ids_all[m_i * emb_stride + j] = tgt_m[pos];
            tgt2_all[linear] = tgt_m[pos + 1];
        } else {
            const int linear = item - tot2;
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

    const float cta_s2 = block_sum_256(s2, sm_red2);
    const float cta_s3 = block_sum_256(s3, sm_red3);

    if (w_stats == nullptr) {
        if (tid == 0) {
            part_s23[(int)blockIdx.x * 2 + 0] = cta_s2;
            part_s23[(int)blockIdx.x * 2 + 1] = cta_s3;
        }
        return;
    }

    if (G_gather == 1) {
        float s0 = 0.0f;
        for (int i = tid; i < tot_wb; i += 256) {
            s0 += block_w_sums[i];
        }
        const float tot0 = block_sum_256(s0, sm_red0);
        if (tid == 0) {
            part_s23[0] = cta_s2;
            part_s23[1] = cta_s3;
            w_stats[0] = tot0;
            w_stats[1] = cta_s2;
            w_stats[2] = cta_s3;
        }
        return;
    }

    if (tid == 0) {
        asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                     :: "l"(part_s23 + (int)blockIdx.x * 2), "f"(cta_s2), "f"(cta_s3) : "memory");
        __threadfence();
        const u32 prev = atomicAdd(retire_cnt, 1u);
        const int last = ((prev + 1u) == (u32)G_gather) ? 1 : 0;
        sm_is_last = last;
        if (last) {
            *(volatile u32*)retire_cnt = 0u;
            __threadfence();
        }
    }
    __syncthreads();

    if (sm_is_last) {
        float s0 = 0.0f;
        for (int i = tid; i < tot_wb; i += 256) {
            s0 += block_w_sums[i];
        }
        const float tot0 = block_sum_256(s0, sm_red0);
        if (warp == 0) {
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (tid < G_gather) {
                asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
                             : "=f"(v2), "=f"(v3) : "l"(part_s23 + tid * 2));
            }
            v2 = warp_sum(v2);
            v3 = warp_sum(v3);
            if (tid == 0) {
                w_stats[0] = tot0;
                w_stats[1] = v2;
                w_stats[2] = v3;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1)
void reduce_mtp_w_stats_kernel(
    const float* __restrict__ block_w_sums,
    const float* __restrict__ part_s23,
    float* __restrict__ w_stats,
    int tot_wb,
    int G_gather
) {
    __shared__ float sm_red[9];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;

    float s0 = 0.0f;
    for (int i = tid; i < tot_wb; i += 256) {
        s0 += block_w_sums[i];
    }
    const float tot0 = block_sum_256(s0, sm_red);

    if (warp == 0) {
        float v2 = (tid < G_gather) ? part_s23[tid * 2 + 0] : 0.0f;
        float v3 = (tid < G_gather) ? part_s23[tid * 2 + 1] : 0.0f;
        v2 = warp_sum(v2);
        v3 = warp_sum(v3);
        if (tid == 0) {
            w_stats[0] = tot0;
            w_stats[1] = v2;
            w_stats[2] = v3;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void doc_boundaries_scan_tiles_kernel(
    const i64* __restrict__ ids_all,
    int* __restrict__ tile_starts_all,
    int* __restrict__ tile_cnts_all,
    int N_loc,
    int T,
    int eos_id,
    int num_tiles
) {
    __shared__ int sm_warp_cnt[8];
    __shared__ int sm_warp_exc[8];
    __shared__ int sm_chunk_sum;

    const int tile_id = (int)blockIdx.x;
    const int m_i = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const u32 lane_mask_lt = (1u << lane) - 1u;

    if (N_loc <= 0 || T <= 0) {
        if (tid == 0) {
            tile_cnts_all[m_i * num_tiles + tile_id] = 0;
        }
        return;
    }

    const i64* ids_m = ids_all + (i64)m_i * (i64)N_loc;
    const int tile_base = tile_id * 1024;
    const int tile_end = (tile_base + 1024 < N_loc) ? (tile_base + 1024) : N_loc;
    int* dst_tile = tile_starts_all + (i64)m_i * (i64)N_loc + tile_base;

    int tile_docs = 0;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int idx = tile_base + sub * 256 + tid;
        bool is_start = false;
        if (idx < tile_end) {
            const int col = idx % T;
            is_start = (col == 0) || (ids_m[idx - 1] == (i64)eos_id);
        }
        const u32 mask = __ballot_sync(0xffffffffu, is_start);
        const int w_cnt = __popc(mask);
        const int w_off = __popc(mask & lane_mask_lt);
        if (lane == 0) {
            sm_warp_cnt[warp] = w_cnt;
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sm_warp_exc[w] = acc;
                acc += sm_warp_cnt[w];
            }
            sm_chunk_sum = acc;
        }
        __syncthreads();
        if (is_start) {
            dst_tile[tile_docs + sm_warp_exc[warp] + w_off] = idx;
        }
        tile_docs += sm_chunk_sum;
        __syncthreads();
    }
    if (tid == 0) {
        tile_cnts_all[m_i * num_tiles + tile_id] = tile_docs;
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void doc_boundaries_compact_kernel(
    const int* __restrict__ tile_starts_all,
    const int* __restrict__ tile_cnts_all,
    int* __restrict__ cu_all,
    int* __restrict__ doc_meta,
    int N_loc,
    int T,
    int num_tiles
) {
    __shared__ int sm_warp_cnt[8];
    __shared__ int sm_exc[257];

    const int m_i = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int* cu_m = cu_all + (i64)m_i * (i64)(N_loc + 1);
    if (N_loc <= 0 || T <= 0) {
        if (tid == 0) {
            cu_m[0] = 0;
            doc_meta[m_i * 2 + 0] = 0;
            doc_meta[m_i * 2 + 1] = 0;
        }
        return;
    }

    const int* starts_m = tile_starts_all + (i64)m_i * (i64)N_loc;
    const int* cnts_m = tile_cnts_all + m_i * num_tiles;

    int total_docs = 0;
    for (int t_base = 0; t_base < num_tiles; t_base += 256) {
        const int t_idx = t_base + tid;
        const int cnt = (t_idx < num_tiles) ? cnts_m[t_idx] : 0;
        int inc = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) {
            sm_warp_cnt[warp] = inc;
        }
        __syncthreads();
        if (warp == 0) {
            int w_inc = (lane < 8) ? sm_warp_cnt[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, w_inc, off);
                if (lane >= off) w_inc += n;
            }
            if (lane < 8) {
                sm_warp_cnt[lane] = w_inc;
            }
        }
        __syncthreads();
        const int warp_base = (warp > 0) ? sm_warp_cnt[warp - 1] : 0;
        const int exc = warp_base + inc - cnt;
        const int chunk_sum = sm_warp_cnt[7];
        const int heavy = __syncthreads_or(cnt > 4);
        if (!heavy) {
            if (cnt > 0 && t_idx < num_tiles) {
                const int src_base = t_idx * 1024;
                const int dst_base = total_docs + exc;
                for (int k = 0; k < cnt; ++k) {
                    cu_m[dst_base + k] = starts_m[src_base + k];
                }
            }
        } else {
            sm_exc[tid] = exc;
            if (tid == 0) {
                sm_exc[256] = chunk_sum;
            }
            __syncthreads();
            const int n_t = (num_tiles - t_base < 256) ? (num_tiles - t_base) : 256;
            for (int out_k = tid; out_k < chunk_sum; out_k += 256) {
                int lo = 0;
                int hi = n_t;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (sm_exc[mid] <= out_k) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const int local_k = out_k - sm_exc[lo];
                cu_m[total_docs + out_k] = starts_m[(t_base + lo) * 1024 + local_k];
            }
        }
        total_docs += chunk_sum;
        __syncthreads();
    }

    if (tid == 0) {
        cu_m[total_docs] = N_loc;
    }
    __syncthreads();

    int local_max = 0;
    for (int d = tid; d < total_docs; d += 256) {
        const int len = cu_m[d + 1] - cu_m[d];
        if (len > local_max) local_max = len;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, local_max, mask);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) {
        sm_warp_cnt[warp] = local_max;
    }
    __syncthreads();
    if (tid == 0) {
        int mx = sm_warp_cnt[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_warp_cnt[w] > mx) mx = sm_warp_cnt[w];
        }
        doc_meta[m_i * 2 + 0] = total_docs;
        doc_meta[m_i * 2 + 1] = mx;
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
// 3. FusedMTPHorizonOp Kernels (BF16, BF16+EFP32, & FP32 Exact-Math Instantiations)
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
    __shared__ float sm_red[9];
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

__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(u32 u) {
    union { u32 u; __nv_bfloat162 b; } cvt;
    cvt.u = u;
    return cvt.b;
}

__device__ __forceinline__ u32 bf162_to_u32(__nv_bfloat162 b) {
    union { u32 u; __nv_bfloat162 b; } cvt;
    cvt.b = b;
    return cvt.u;
}

__device__ __forceinline__ u32 swiglu_fwd_bf162_u32(u32 gu, u32 cu) {
    const float2 gf = __bfloat1622float2(u32_to_bf162(gu));
    const float2 cf = __bfloat1622float2(u32_to_bf162(cu));
    const float sig0 = 1.0f / (1.0f + expf(-gf.x));
    const float sig1 = 1.0f / (1.0f + expf(-gf.y));
    const float s0 = __bfloat162float(__float2bfloat16_rn(gf.x * sig0));
    const float s1 = __bfloat162float(__float2bfloat16_rn(gf.y * sig1));
    return bf162_to_u32(__floats2bfloat162_rn(s0 * cf.x, s1 * cf.y));
}

__device__ __forceinline__ void swiglu_bwd_bf162_u32(u32 gu, u32 cu, u32 dgu, u32& dg_out, u32& dc_out) {
    const float2 gf = __bfloat1622float2(u32_to_bf162(gu));
    const float2 cf = __bfloat1622float2(u32_to_bf162(cu));
    const float2 dgf = __bfloat1622float2(u32_to_bf162(dgu));
    const float sig0 = 1.0f / (1.0f + expf(-gf.x));
    const float sig1 = 1.0f / (1.0f + expf(-gf.y));
    const float s0 = __bfloat162float(__float2bfloat16_rn(gf.x * sig0));
    const float s1 = __bfloat162float(__float2bfloat16_rn(gf.y * sig1));
    const float ds0 = __bfloat162float(__float2bfloat16_rn(dgf.x * cf.x));
    const float ds1 = __bfloat162float(__float2bfloat16_rn(dgf.y * cf.y));
    dg_out = bf162_to_u32(__floats2bfloat162_rn(
        ds0 * sig0 * (1.0f + gf.x * (1.0f - sig0)),
        ds1 * sig1 * (1.0f + gf.y * (1.0f - sig1))
    ));
    dc_out = bf162_to_u32(__floats2bfloat162_rn(dgf.x * s0, dgf.y * s1));
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_fwd_bf16(const __nv_bfloat16* gc, __nv_bfloat16* gated, int mid) {
    const int row = (int)blockIdx.x;
    const __nv_bfloat16* g_row = gc + (i64)row * (i64)(2 * mid);
    const __nv_bfloat16* c_row = g_row + mid;
    __nv_bfloat16* out_row = gated + (i64)row * (i64)mid;
    if (((mid & 7) == 0) && (((((u64)g_row) | ((u64)c_row) | ((u64)out_row)) & 15ULL) == 0ULL)) {
        const int mid8 = mid >> 3;
        const uint4* g8 = reinterpret_cast<const uint4*>(g_row);
        const uint4* c8 = reinterpret_cast<const uint4*>(c_row);
        uint4* o8 = reinterpret_cast<uint4*>(out_row);
        for (int j = (int)threadIdx.x; j < mid8; j += 256) {
            const uint4 gv = g8[j];
            const uint4 cv = c8[j];
            o8[j] = make_uint4(
                swiglu_fwd_bf162_u32(gv.x, cv.x),
                swiglu_fwd_bf162_u32(gv.y, cv.y),
                swiglu_fwd_bf162_u32(gv.z, cv.z),
                swiglu_fwd_bf162_u32(gv.w, cv.w)
            );
        }
    } else if (((mid & 1) == 0) && (((((u64)g_row) | ((u64)c_row) | ((u64)out_row)) & 3ULL) == 0ULL)) {
        const int mid2 = mid >> 1;
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(g_row);
        const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(c_row);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(out_row);
        for (int j = (int)threadIdx.x; j < mid2; j += 256) {
            const float2 gf = __bfloat1622float2(g2[j]);
            const float2 cf = __bfloat1622float2(c2[j]);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            const float s0 = __bfloat162float(__float2bfloat16_rn(gf.x * sig0));
            const float s1 = __bfloat162float(__float2bfloat16_rn(gf.y * sig1));
            o2[j] = __floats2bfloat162_rn(s0 * cf.x, s1 * cf.y);
        }
    } else {
        mtp_swiglu_fwd_impl<__nv_bfloat16>(gc, gated, mid);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_fwd_fp32(const float* gc, float* gated, int mid) {
    const int row = (int)blockIdx.x;
    const float* g_row = gc + (i64)row * (i64)(2 * mid);
    const float* c_row = g_row + mid;
    float* out_row = gated + (i64)row * (i64)mid;
    if (((mid & 3) == 0) && (((((u64)g_row) | ((u64)c_row) | ((u64)out_row)) & 15ULL) == 0ULL)) {
        const int mid4 = mid >> 2;
        const float4* g4 = reinterpret_cast<const float4*>(g_row);
        const float4* c4 = reinterpret_cast<const float4*>(c_row);
        float4* o4 = reinterpret_cast<float4*>(out_row);
        for (int j = (int)threadIdx.x; j < mid4; j += 256) {
            const float4 gf = g4[j];
            const float4 cf = c4[j];
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            const float sig2 = 1.0f / (1.0f + expf(-gf.z));
            const float sig3 = 1.0f / (1.0f + expf(-gf.w));
            o4[j] = make_float4((gf.x * sig0) * cf.x, (gf.y * sig1) * cf.y, (gf.z * sig2) * cf.z, (gf.w * sig3) * cf.w);
        }
    } else if (((mid & 1) == 0) && (((((u64)g_row) | ((u64)c_row) | ((u64)out_row)) & 7ULL) == 0ULL)) {
        const int mid2 = mid >> 1;
        const float2* g2 = reinterpret_cast<const float2*>(g_row);
        const float2* c2 = reinterpret_cast<const float2*>(c_row);
        float2* o2 = reinterpret_cast<float2*>(out_row);
        for (int j = (int)threadIdx.x; j < mid2; j += 256) {
            const float2 gf = g2[j];
            const float2 cf = c2[j];
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            o2[j] = make_float2((gf.x * sig0) * cf.x, (gf.y * sig1) * cf.y);
        }
    } else {
        mtp_swiglu_fwd_impl<float>(gc, gated, mid);
    }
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
    const int row = (int)blockIdx.x;
    const __nv_bfloat16* dg_in = dgated + (i64)row * (i64)mid;
    __nv_bfloat16* g_row = gc_io + (i64)row * (i64)(2 * mid);
    __nv_bfloat16* c_row = g_row + mid;
    if (((mid & 7) == 0) && (((((u64)dg_in) | ((u64)g_row) | ((u64)c_row)) & 15ULL) == 0ULL)) {
        const int mid8 = mid >> 3;
        const uint4* dg8 = reinterpret_cast<const uint4*>(dg_in);
        uint4* g8 = reinterpret_cast<uint4*>(g_row);
        uint4* c8 = reinterpret_cast<uint4*>(c_row);
        for (int j = (int)threadIdx.x; j < mid8; j += 256) {
            const uint4 gv = g8[j];
            const uint4 cv = c8[j];
            const uint4 dgv = dg8[j];
            u32 dg0, dc0, dg1, dc1, dg2, dc2, dg3, dc3;
            swiglu_bwd_bf162_u32(gv.x, cv.x, dgv.x, dg0, dc0);
            swiglu_bwd_bf162_u32(gv.y, cv.y, dgv.y, dg1, dc1);
            swiglu_bwd_bf162_u32(gv.z, cv.z, dgv.z, dg2, dc2);
            swiglu_bwd_bf162_u32(gv.w, cv.w, dgv.w, dg3, dc3);
            g8[j] = make_uint4(dg0, dg1, dg2, dg3);
            c8[j] = make_uint4(dc0, dc1, dc2, dc3);
        }
    } else if (((mid & 1) == 0) && (((((u64)dg_in) | ((u64)g_row) | ((u64)c_row)) & 3ULL) == 0ULL)) {
        const int mid2 = mid >> 1;
        const __nv_bfloat162* dg2 = reinterpret_cast<const __nv_bfloat162*>(dg_in);
        __nv_bfloat162* g2 = reinterpret_cast<__nv_bfloat162*>(g_row);
        __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(c_row);
        for (int j = (int)threadIdx.x; j < mid2; j += 256) {
            const float2 gf = __bfloat1622float2(g2[j]);
            const float2 cf = __bfloat1622float2(c2[j]);
            const float2 dgf = __bfloat1622float2(dg2[j]);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            const float s0 = __bfloat162float(__float2bfloat16_rn(gf.x * sig0));
            const float s1 = __bfloat162float(__float2bfloat16_rn(gf.y * sig1));
            const float ds0 = __bfloat162float(__float2bfloat16_rn(dgf.x * cf.x));
            const float ds1 = __bfloat162float(__float2bfloat16_rn(dgf.y * cf.y));
            g2[j] = __floats2bfloat162_rn(
                ds0 * sig0 * (1.0f + gf.x * (1.0f - sig0)),
                ds1 * sig1 * (1.0f + gf.y * (1.0f - sig1))
            );
            c2[j] = __floats2bfloat162_rn(dgf.x * s0, dgf.y * s1);
        }
    } else {
        mtp_swiglu_bwd_inplace_impl<__nv_bfloat16>(dgated, gc_io, mid);
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_swiglu_bwd_inplace_fp32(const float* dgated, float* gc_io, int mid) {
    const int row = (int)blockIdx.x;
    const float* dg_in = dgated + (i64)row * (i64)mid;
    float* g_row = gc_io + (i64)row * (i64)(2 * mid);
    float* c_row = g_row + mid;
    if (((mid & 3) == 0) && (((((u64)dg_in) | ((u64)g_row) | ((u64)c_row)) & 15ULL) == 0ULL)) {
        const int mid4 = mid >> 2;
        const float4* dg4 = reinterpret_cast<const float4*>(dg_in);
        float4* g4 = reinterpret_cast<float4*>(g_row);
        float4* c4 = reinterpret_cast<float4*>(c_row);
        for (int j = (int)threadIdx.x; j < mid4; j += 256) {
            const float4 gf = g4[j];
            const float4 cf = c4[j];
            const float4 dgf = dg4[j];
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            const float sig2 = 1.0f / (1.0f + expf(-gf.z));
            const float sig3 = 1.0f / (1.0f + expf(-gf.w));
            const float s0 = gf.x * sig0, s1 = gf.y * sig1, s2 = gf.z * sig2, s3 = gf.w * sig3;
            const float ds0 = dgf.x * cf.x, ds1 = dgf.y * cf.y, ds2 = dgf.z * cf.z, ds3 = dgf.w * cf.w;
            g4[j] = make_float4(
                ds0 * sig0 * (1.0f + gf.x * (1.0f - sig0)),
                ds1 * sig1 * (1.0f + gf.y * (1.0f - sig1)),
                ds2 * sig2 * (1.0f + gf.z * (1.0f - sig2)),
                ds3 * sig3 * (1.0f + gf.w * (1.0f - sig3))
            );
            c4[j] = make_float4(dgf.x * s0, dgf.y * s1, dgf.z * s2, dgf.w * s3);
        }
    } else if (((mid & 1) == 0) && (((((u64)dg_in) | ((u64)g_row) | ((u64)c_row)) & 7ULL) == 0ULL)) {
        const int mid2 = mid >> 1;
        const float2* dg2 = reinterpret_cast<const float2*>(dg_in);
        float2* g2 = reinterpret_cast<float2*>(g_row);
        float2* c2 = reinterpret_cast<float2*>(c_row);
        for (int j = (int)threadIdx.x; j < mid2; j += 256) {
            const float2 gf = g2[j];
            const float2 cf = c2[j];
            const float2 dgf = dg2[j];
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            const float s0 = gf.x * sig0;
            const float s1 = gf.y * sig1;
            const float ds0 = dgf.x * cf.x;
            const float ds1 = dgf.y * cf.y;
            g2[j] = make_float2(
                ds0 * sig0 * (1.0f + gf.x * (1.0f - sig0)),
                ds1 * sig1 * (1.0f + gf.y * (1.0f - sig1))
            );
            c2[j] = make_float2(dgf.x * s0, dgf.y * s1);
        }
    } else {
        mtp_swiglu_bwd_inplace_impl<float>(dgated, gc_io, mid);
    }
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
    __shared__ float sm_red[9];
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
    __shared__ float sm_red[9];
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
    __shared__ float sm_red[9];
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
    __shared__ float sm_red[9];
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
// 3b. FusedDualMTPHorizonOp Kernels (Joint Head-2 + Head-3 Single-Launch Ops)
// ---------------------------------------------------------------------------
template <typename TH, typename TE>
__device__ __forceinline__ void mtp_dual_multi_rmsnorm_fwd_impl(const DualMultiNormFwdParams& p) {
    __shared__ float sm_red[9];
    const int b = (int)blockIdx.x;
    const int D = p.D;
    const int split = 2 * p.K2;

    const TH* src_h = nullptr;
    const TE* src_e = nullptr;
    TH* dst = nullptr;
    const float* ln_w = nullptr;
    float* rstd_ptr = nullptr;

    if (b < split) {
        const int row = b >> 1;
        const int part = b & 1;
        if (part == 0) {
            src_h = reinterpret_cast<const TH*>(p.h2) + (i64)row * (i64)D;
            ln_w = reinterpret_cast<const float*>(p.ln_h2);
        } else {
            src_e = reinterpret_cast<const TE*>(p.e2_1) + (i64)row * (i64)D;
        }
        dst = reinterpret_cast<TH*>(p.cat2) + ((i64)row * 2LL + (i64)part) * (i64)D;
        if (p.rstd2 != 0ULL && part < p.rstd_stride2) {
            rstd_ptr = reinterpret_cast<float*>(p.rstd2) + row * p.rstd_stride2 + part;
        }
    } else {
        const int b3 = b - split;
        const int row = b3 / 3;
        const int part = b3 - row * 3;
        if (part == 0) {
            src_h = reinterpret_cast<const TH*>(p.h3) + (i64)row * (i64)D;
            ln_w = reinterpret_cast<const float*>(p.ln_h3);
        } else {
            const TE* e_base = reinterpret_cast<const TE*>((part == 1) ? p.e3_1 : p.e3_2);
            src_e = e_base + (i64)row * (i64)D;
        }
        dst = reinterpret_cast<TH*>(p.cat3) + ((i64)row * 3LL + (i64)part) * (i64)D;
        if (p.rstd3 != 0ULL && part < p.rstd_stride3) {
            rstd_ptr = reinterpret_cast<float*>(p.rstd3) + row * p.rstd_stride3 + part;
        }
    }

    const int tid = (int)threadIdx.x;
    if (D <= 2048) {
        float x_reg[8];
        float sq = 0.0f;
        if (src_h != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                float x = (c < D) ? to_f32(src_h[c]) : 0.0f;
                x_reg[k] = x;
                sq += x * x;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                float x = (c < D) ? to_f32(src_e[c]) : 0.0f;
                x_reg[k] = x;
                sq += x * x;
            }
        }
        sq = block_sum_256(sq, sm_red);
        const float rstd = rsqrtf(sq / (float)D + p.eps);
        if (tid == 0 && rstd_ptr != nullptr) {
            *rstd_ptr = rstd;
        }
        if (src_h != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    dst[c] = from_f32<TH>(x_reg[k] * rstd * ln_w[c]);
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    dst[c] = from_f32<TH>(x_reg[k] * rstd);
                }
            }
        }
    } else {
        float sq = 0.0f;
        if (src_h != nullptr) {
            for (int c = tid; c < D; c += 256) {
                float x = to_f32(src_h[c]);
                sq += x * x;
            }
        } else {
            for (int c = tid; c < D; c += 256) {
                float x = to_f32(src_e[c]);
                sq += x * x;
            }
        }
        sq = block_sum_256(sq, sm_red);
        const float rstd = rsqrtf(sq / (float)D + p.eps);
        if (tid == 0 && rstd_ptr != nullptr) {
            *rstd_ptr = rstd;
        }
        if (src_h != nullptr) {
            for (int c = tid; c < D; c += 256) {
                float x = to_f32(src_h[c]);
                dst[c] = from_f32<TH>(x * rstd * ln_w[c]);
            }
        } else {
            for (int c = tid; c < D; c += 256) {
                float x = to_f32(src_e[c]);
                dst[c] = from_f32<TH>(x * rstd);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_multi_rmsnorm_fwd_bf16(const __grid_constant__ DualMultiNormFwdParams p) {
    mtp_dual_multi_rmsnorm_fwd_impl<__nv_bfloat16, __nv_bfloat16>(p);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_multi_rmsnorm_fwd_bf16_efp32(const __grid_constant__ DualMultiNormFwdParams p) {
    mtp_dual_multi_rmsnorm_fwd_impl<__nv_bfloat16, float>(p);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_multi_rmsnorm_fwd_fp32(const __grid_constant__ DualMultiNormFwdParams p) {
    mtp_dual_multi_rmsnorm_fwd_impl<float, float>(p);
}

template <typename T>
__device__ __forceinline__ void mtp_dual_res_rmsnorm_fwd_impl(
    const T* __restrict__ h2,
    const T* __restrict__ h3,
    T* __restrict__ u_both,
    const float* __restrict__ out_ln2,
    const float* __restrict__ out_ln3,
    T* __restrict__ z_both,
    float* __restrict__ rstd_out_both,
    int K2,
    int D,
    float eps
) {
    __shared__ float sm_red[9];
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const bool is_h3 = (b >= K2);
    const T* h_row = is_h3 ? (h3 + (i64)(b - K2) * (i64)D) : (h2 + (i64)b * (i64)D);
    const float* out_ln = is_h3 ? out_ln3 : out_ln2;
    T* u_row = u_both + (i64)b * (i64)D;
    T* z_row = z_both + (i64)b * (i64)D;

    if (D <= 2048) {
        float u_reg[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            if (c < D) {
                T u_dt = from_f32<T>(to_f32(h_row[c]) + to_f32(u_row[c]));
                u_row[c] = u_dt;
                float uf = to_f32(u_dt);
                u_reg[k] = uf;
                sq += uf * uf;
            } else {
                u_reg[k] = 0.0f;
            }
        }
        sq = block_sum_256(sq, sm_red);
        const float rstd = rsqrtf(sq / (float)D + eps);
        if (tid == 0 && rstd_out_both != nullptr) {
            rstd_out_both[b] = rstd;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            if (c < D) {
                z_row[c] = from_f32<T>(u_reg[k] * rstd * out_ln[c]);
            }
        }
    } else {
        float sq = 0.0f;
        for (int c = tid; c < D; c += 256) {
            T u_dt = from_f32<T>(to_f32(h_row[c]) + to_f32(u_row[c]));
            u_row[c] = u_dt;
            float uf = to_f32(u_dt);
            sq += uf * uf;
        }
        sq = block_sum_256(sq, sm_red);
        const float rstd = rsqrtf(sq / (float)D + eps);
        if (tid == 0 && rstd_out_both != nullptr) {
            rstd_out_both[b] = rstd;
        }
        for (int c = tid; c < D; c += 256) {
            float uf = to_f32(u_row[c]);
            z_row[c] = from_f32<T>(uf * rstd * out_ln[c]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_res_rmsnorm_fwd_bf16(
    const __nv_bfloat16* h2, const __nv_bfloat16* h3, __nv_bfloat16* u_both,
    const float* out_ln2, const float* out_ln3, __nv_bfloat16* z_both,
    float* rstd_out_both, int K2, int D, const __grid_constant__ float eps
) {
    mtp_dual_res_rmsnorm_fwd_impl<__nv_bfloat16>(h2, h3, u_both, out_ln2, out_ln3, z_both, rstd_out_both, K2, D, eps);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_res_rmsnorm_fwd_fp32(
    const float* h2, const float* h3, float* u_both,
    const float* out_ln2, const float* out_ln3, float* z_both,
    float* rstd_out_both, int K2, int D, const __grid_constant__ float eps
) {
    mtp_dual_res_rmsnorm_fwd_impl<float>(h2, h3, u_both, out_ln2, out_ln3, z_both, rstd_out_both, K2, D, eps);
}

template <typename T>
__device__ __forceinline__ void mtp_dual_res_rmsnorm_bwd_impl(const DualResNormBwdParams& p) {
    __shared__ float sm_red[9];
    __shared__ int sm_is_last;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int D = p.D;
    const float inv_D = 1.0f / (float)D;
    const bool is_h3 = (b >= p.G2);

    const int cta = is_h3 ? (b - p.G2) : b;
    const int G = is_h3 ? p.G3 : p.G2;
    const int K = is_h3 ? p.K3 : p.K2;
    const T* dz = reinterpret_cast<const T*>(is_h3 ? p.dz3 : p.dz2);
    T* u_io = reinterpret_cast<T*>(p.u_both) + (is_h3 ? ((i64)p.K2 * (i64)D) : 0LL);
    const float* rstd_out = reinterpret_cast<const float*>(p.rstd_out_both) + (is_h3 ? p.K2 : 0);
    const float* out_ln = reinterpret_cast<const float*>(is_h3 ? p.out_ln3 : p.out_ln2);
    float* dw_cta = reinterpret_cast<float*>(p.part_dw_both) + (i64)b * (i64)D;
    float* dw_acc = reinterpret_cast<float*>(is_h3 ? p.dw_acc3 : p.dw_acc2);

    if (D <= 2048) {
        float dw_reg[8];
        float w_reg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            dw_reg[k] = 0.0f;
            w_reg[k] = (c < D) ? out_ln[c] : 0.0f;
        }

        for (int row = cta; row < K; row += G) {
            const T* dz_row = dz + (i64)row * (i64)D;
            T* u_row = u_io + (i64)row * (i64)D;
            const float rstd = rstd_out[row];

            float dz_reg[8];
            float xhat_reg[8];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    float dzf = to_f32(dz_row[c]);
                    float xhat = to_f32(u_row[c]) * rstd;
                    dz_reg[k] = dzf;
                    xhat_reg[k] = xhat;
                    dw_reg[k] += dzf * xhat;
                    dot += (dzf * w_reg[k]) * xhat;
                } else {
                    dz_reg[k] = 0.0f;
                    xhat_reg[k] = 0.0f;
                }
            }
            const float c1 = block_sum_256(dot, sm_red) * inv_D;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    float dy = dz_reg[k] * w_reg[k];
                    u_row[c] = from_f32<T>(rstd * (dy - xhat_reg[k] * c1));
                }
            }
        }

        if (p.retire_cnt != 0ULL) {
            if (dw_acc != nullptr) {
                if (G <= 1) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = tid + k * 256;
                        if (c < D) {
                            dw_acc[c] += dw_reg[k];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = tid + k * 256;
                        if (c < D) {
                            stcg_f32(&dw_cta[c], dw_reg[k]);
                        }
                    }
                    __threadfence();
                    __syncthreads();
                    if (tid == 0) {
                        u32* rc = reinterpret_cast<u32*>(p.retire_cnt) + (is_h3 ? 1 : 0);
                        u32 prev = atomicAdd(rc, 1u);
                        if (prev == (u32)(G - 1)) {
                            *rc = 0u;
                            sm_is_last = 1;
                        } else {
                            sm_is_last = 0;
                        }
                    }
                    __syncthreads();
                    if (sm_is_last) {
                        const float* head_part = reinterpret_cast<const float*>(p.part_dw_both)
                            + (is_h3 ? ((i64)p.G2 * (i64)D) : 0LL);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int c = tid + k * 256;
                            if (c < D) {
                                float s = 0.0f;
                                for (int g = 0; g < G; ++g) {
                                    s += ldcg_f32(&head_part[(i64)g * (i64)D + c]);
                                }
                                dw_acc[c] += s;
                            }
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    dw_cta[c] = dw_reg[k];
                }
            }
        }
    } else {
        for (int c = tid; c < D; c += 256) {
            dw_cta[c] = 0.0f;
        }
        for (int row = cta; row < K; row += G) {
            const T* dz_row = dz + (i64)row * (i64)D;
            T* u_row = u_io + (i64)row * (i64)D;
            const float rstd = rstd_out[row];

            float dot = 0.0f;
            for (int c = tid; c < D; c += 256) {
                float dzf = to_f32(dz_row[c]);
                float xhat = to_f32(u_row[c]) * rstd;
                dw_cta[c] += dzf * xhat;
                dot += (dzf * out_ln[c]) * xhat;
            }
            const float c1 = block_sum_256(dot, sm_red) * inv_D;
            for (int c = tid; c < D; c += 256) {
                float dzf = to_f32(dz_row[c]);
                float xhat = to_f32(u_row[c]) * rstd;
                float dy = dzf * out_ln[c];
                u_row[c] = from_f32<T>(rstd * (dy - xhat * c1));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void mtp_dual_res_rmsnorm_bwd_bf16(const __grid_constant__ DualResNormBwdParams p) {
    mtp_dual_res_rmsnorm_bwd_impl<__nv_bfloat16>(p);
}

extern "C" __global__ __launch_bounds__(256, 3)
void mtp_dual_res_rmsnorm_bwd_fp32(const __grid_constant__ DualResNormBwdParams p) {
    mtp_dual_res_rmsnorm_bwd_impl<float>(p);
}

template <typename T>
__device__ __forceinline__ void mtp_dual_rmsnorm_h_bwd_impl(const DualHorizonBwdParams& p) {
    __shared__ float sm_red[9];
    __shared__ int sm_is_last;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int D = p.D;
    const float inv_D = 1.0f / (float)D;
    const bool is_h3 = (b >= p.G2);

    const int cta = is_h3 ? (b - p.G2) : b;
    const int G = is_h3 ? p.G3 : p.G2;
    const int K = is_h3 ? p.K3 : p.K2;
    const int n_parts = is_h3 ? 3 : 2;
    const int rstd_stride = is_h3 ? p.rstd_stride3 : p.rstd_stride2;
    const T* d_cat = reinterpret_cast<const T*>(is_h3 ? p.d_cat3 : p.d_cat2);
    const T* h_sel = reinterpret_cast<const T*>(is_h3 ? p.h3 : p.h2);
    const T* du_res = reinterpret_cast<const T*>(p.du_both) + (is_h3 ? ((i64)p.K2 * (i64)D) : 0LL);
    const float* rstd_in = reinterpret_cast<const float*>(is_h3 ? p.rstd3 : p.rstd2);
    const float* ln_h = reinterpret_cast<const float*>(is_h3 ? p.ln_h3 : p.ln_h2);
    T* dh_out = reinterpret_cast<T*>(is_h3 ? p.dh3_out : p.dh2_out);
    float* dw_cta = reinterpret_cast<float*>(p.part_dw_both) + (i64)b * (i64)D;
    float* dw_acc = reinterpret_cast<float*>(is_h3 ? p.dw_acc3 : p.dw_acc2);
    const bool compute_dh = (dh_out != nullptr);

    if (D <= 2048) {
        float dw_reg[8];
        float w_reg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            dw_reg[k] = 0.0f;
            w_reg[k] = (compute_dh && c < D) ? ln_h[c] : 0.0f;
        }

        for (int row = cta; row < K; row += G) {
            const T* dc_row = d_cat + (i64)row * (i64)(n_parts * D);
            const T* h_row = h_sel + (i64)row * (i64)D;
            const float rstd = rstd_in[row * rstd_stride];

            float dc_reg[8];
            float xhat_reg[8];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    float dcf = to_f32(dc_row[c]);
                    float xhat = to_f32(h_row[c]) * rstd;
                    dc_reg[k] = dcf;
                    xhat_reg[k] = xhat;
                    dw_reg[k] += dcf * xhat;
                    if (compute_dh) {
                        dot += (dcf * w_reg[k]) * xhat;
                    }
                } else {
                    dc_reg[k] = 0.0f;
                    xhat_reg[k] = 0.0f;
                }
            }
            if (compute_dh) {
                const float c1 = block_sum_256(dot, sm_red) * inv_D;
                const T* du_row = du_res + (i64)row * (i64)D;
                T* dh_row = dh_out + (i64)row * (i64)D;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int c = tid + k * 256;
                    if (c < D) {
                        float dy = dc_reg[k] * w_reg[k];
                        T dh_norm_dt = from_f32<T>(rstd * (dy - xhat_reg[k] * c1));
                        dh_row[c] = from_f32<T>(to_f32(dh_norm_dt) + to_f32(du_row[c]));
                    }
                }
            }
        }

        if (p.retire_cnt != 0ULL) {
            if (dw_acc != nullptr) {
                if (G <= 1) {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = tid + k * 256;
                        if (c < D) {
                            dw_acc[c] += dw_reg[k];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int c = tid + k * 256;
                        if (c < D) {
                            stcg_f32(&dw_cta[c], dw_reg[k]);
                        }
                    }
                    __threadfence();
                    __syncthreads();
                    if (tid == 0) {
                        u32* rc = reinterpret_cast<u32*>(p.retire_cnt) + (is_h3 ? 1 : 0);
                        u32 prev = atomicAdd(rc, 1u);
                        if (prev == (u32)(G - 1)) {
                            *rc = 0u;
                            sm_is_last = 1;
                        } else {
                            sm_is_last = 0;
                        }
                    }
                    __syncthreads();
                    if (sm_is_last) {
                        const float* head_part = reinterpret_cast<const float*>(p.part_dw_both)
                            + (is_h3 ? ((i64)p.G2 * (i64)D) : 0LL);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int c = tid + k * 256;
                            if (c < D) {
                                float s = 0.0f;
                                for (int g = 0; g < G; ++g) {
                                    s += ldcg_f32(&head_part[(i64)g * (i64)D + c]);
                                }
                                dw_acc[c] += s;
                            }
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = tid + k * 256;
                if (c < D) {
                    dw_cta[c] = dw_reg[k];
                }
            }
        }
    } else {
        for (int c = tid; c < D; c += 256) {
            dw_cta[c] = 0.0f;
        }
        for (int row = cta; row < K; row += G) {
            const T* dc_row = d_cat + (i64)row * (i64)(n_parts * D);
            const T* h_row = h_sel + (i64)row * (i64)D;
            const float rstd = rstd_in[row * rstd_stride];

            float dot = 0.0f;
            for (int c = tid; c < D; c += 256) {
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
                for (int c = tid; c < D; c += 256) {
                    float dcf = to_f32(dc_row[c]);
                    float xhat = to_f32(h_row[c]) * rstd;
                    float dy = dcf * ln_h[c];
                    T dh_norm_dt = from_f32<T>(rstd * (dy - xhat * c1));
                    dh_row[c] = from_f32<T>(to_f32(dh_norm_dt) + to_f32(du_row[c]));
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void mtp_dual_rmsnorm_h_bwd_bf16(const __grid_constant__ DualHorizonBwdParams p) {
    mtp_dual_rmsnorm_h_bwd_impl<__nv_bfloat16>(p);
}

extern "C" __global__ __launch_bounds__(256, 3)
void mtp_dual_rmsnorm_h_bwd_fp32(const __grid_constant__ DualHorizonBwdParams p) {
    mtp_dual_rmsnorm_h_bwd_impl<float>(p);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_reduce_part_dw_fp32(
    const float* __restrict__ part_dw_both,
    float* __restrict__ dw_acc2,
    float* __restrict__ dw_acc3,
    int G2,
    int G3,
    int D
) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= D) return;
    if (blockIdx.y == 0) {
        if (dw_acc2 == nullptr) return;
        float s = 0.0f;
        for (int g = 0; g < G2; ++g) {
            s += part_dw_both[(i64)g * (i64)D + c];
        }
        dw_acc2[c] += s;
    } else {
        if (dw_acc3 == nullptr) return;
        const float* base3 = part_dw_both + (i64)G2 * (i64)D;
        float s = 0.0f;
        for (int g = 0; g < G3; ++g) {
            s += base3[(i64)g * (i64)D + c];
        }
        dw_acc3[c] += s;
    }
}

template <typename TH, typename TE>
__device__ __forceinline__ void mtp_dual_unweighted_bwd_impl(const DualUnweightedBwdParams& p) {
    __shared__ float sm_red[9];
    const int b = (int)blockIdx.x;
    const int D = p.D;

    const TH* dc_row = nullptr;
    const TE* e_row = nullptr;
    TE* de_row = nullptr;
    float rstd = 0.0f;

    if (b < p.n0) {
        const int row = b;
        dc_row = reinterpret_cast<const TH*>(p.d_cat2) + ((i64)row * 2LL + 1LL) * (i64)D;
        e_row = reinterpret_cast<const TE*>(p.e2_1) + (i64)row * (i64)D;
        de_row = reinterpret_cast<TE*>(p.de2_1) + (i64)row * (i64)D;
        rstd = reinterpret_cast<const float*>(p.rstd2)[row * p.rstd_stride2 + 1];
    } else if (b < p.n0 + p.n1) {
        const int row = b - p.n0;
        dc_row = reinterpret_cast<const TH*>(p.d_cat3) + ((i64)row * 3LL + 1LL) * (i64)D;
        e_row = reinterpret_cast<const TE*>(p.e3_1) + (i64)row * (i64)D;
        de_row = reinterpret_cast<TE*>(p.de3_1) + (i64)row * (i64)D;
        rstd = reinterpret_cast<const float*>(p.rstd3)[row * p.rstd_stride3 + 1];
    } else {
        const int row = b - p.n0 - p.n1;
        dc_row = reinterpret_cast<const TH*>(p.d_cat3) + ((i64)row * 3LL + 2LL) * (i64)D;
        e_row = reinterpret_cast<const TE*>(p.e3_2) + (i64)row * (i64)D;
        de_row = reinterpret_cast<TE*>(p.de3_2) + (i64)row * (i64)D;
        rstd = reinterpret_cast<const float*>(p.rstd3)[row * p.rstd_stride3 + 2];
    }

    const int tid = (int)threadIdx.x;
    if (D <= 2048) {
        float dc_reg[8];
        float xhat_reg[8];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            if (c < D) {
                float dcf = to_f32(dc_row[c]);
                float xhat = to_f32(e_row[c]) * rstd;
                dc_reg[k] = dcf;
                xhat_reg[k] = xhat;
                dot += dcf * xhat;
            } else {
                dc_reg[k] = 0.0f;
                xhat_reg[k] = 0.0f;
            }
        }
        const float c1 = block_sum_256(dot, sm_red) / (float)D;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = tid + k * 256;
            if (c < D) {
                de_row[c] = from_f32<TE>(rstd * (dc_reg[k] - xhat_reg[k] * c1));
            }
        }
    } else {
        float dot = 0.0f;
        for (int c = tid; c < D; c += 256) {
            float dcf = to_f32(dc_row[c]);
            float xhat = to_f32(e_row[c]) * rstd;
            dot += dcf * xhat;
        }
        const float c1 = block_sum_256(dot, sm_red) / (float)D;
        for (int c = tid; c < D; c += 256) {
            float dcf = to_f32(dc_row[c]);
            float xhat = to_f32(e_row[c]) * rstd;
            de_row[c] = from_f32<TE>(rstd * (dcf - xhat * c1));
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_unweighted_bwd_bf16(const __grid_constant__ DualUnweightedBwdParams p) {
    mtp_dual_unweighted_bwd_impl<__nv_bfloat16, __nv_bfloat16>(p);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_unweighted_bwd_bf16_efp32(const __grid_constant__ DualUnweightedBwdParams p) {
    mtp_dual_unweighted_bwd_impl<__nv_bfloat16, float>(p);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_dual_unweighted_bwd_fp32(const __grid_constant__ DualUnweightedBwdParams p) {
    mtp_dual_unweighted_bwd_impl<float, float>(p);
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
    __shared__ float sm_red[9];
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

__device__ __forceinline__ void adamw_elem_step(
    float g,
    float& w,
    float& m,
    float& v,
    const MTPAdamWParams& p
) {
    w = w * p.wd_factor;
    m = m + p.one_minus_beta1 * (g - m);
    v = v * p.beta2 + p.one_minus_beta2 * (g * g);
    const float denom = (sqrtf(v) / p.bc2_sqrt) + p.eps;
    w = w - p.step_size * (m / denom);
}

extern "C" __global__ __launch_bounds__(256, 4)
void mtp_adamw_step_and_cache_kernel(
    float* __restrict__ flat_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const float* __restrict__ sq_partials,
    const __grid_constant__ MTPAdamWParams p
) {
    __shared__ float sm_red[9];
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

        const bool vec4_ok = ((off & 3) == 0)
            && ((len & 3) == 0)
            && ((((u64)param) & 15ULL) == 0ULL)
            && (bf16_dst == nullptr || ((((u64)bf16_dst) & 7ULL) == 0ULL));

        if (vec4_ok) {
            const int len4 = len >> 2;
            float4* __restrict__ fg4 = reinterpret_cast<float4*>(flat_grad + off);
            float4* __restrict__ ea4 = reinterpret_cast<float4*>(exp_avg + off);
            float4* __restrict__ ev4 = reinterpret_cast<float4*>(exp_avg_sq + off);
            float4* __restrict__ pm4 = reinterpret_cast<float4*>(param);
            uint2* __restrict__ bf4 = reinterpret_cast<uint2*>(bf16_dst);

            for (int local4 = gid; local4 < len4; local4 += stride) {
                float4 g = fg4[local4];
                g.x *= clip_scale;
                g.y *= clip_scale;
                g.z *= clip_scale;
                g.w *= clip_scale;
                if (p.write_clipped_grad) {
                    fg4[local4] = g;
                } else if (p.zero_grad) {
                    fg4[local4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                float4 w = pm4[local4];
                float4 m = ea4[local4];
                float4 v = ev4[local4];
                adamw_elem_step(g.x, w.x, m.x, v.x, p);
                adamw_elem_step(g.y, w.y, m.y, v.y, p);
                adamw_elem_step(g.z, w.z, m.z, v.z, p);
                adamw_elem_step(g.w, w.w, m.w, v.w, p);
                ea4[local4] = m;
                ev4[local4] = v;
                pm4[local4] = w;
                if (bf4 != nullptr) {
                    union {
                        uint2 u;
                        __nv_bfloat162 b[2];
                    } cvt;
                    cvt.b[0] = __floats2bfloat162_rn(w.x, w.y);
                    cvt.b[1] = __floats2bfloat162_rn(w.z, w.w);
                    bf4[local4] = cvt.u;
                }
            }
        } else {
            for (int local = gid; local < len; local += stride) {
                const int fidx = off + local;
                const float g = flat_grad[fidx] * clip_scale;
                if (p.write_clipped_grad) {
                    flat_grad[fidx] = g;
                } else if (p.zero_grad) {
                    flat_grad[fidx] = 0.0f;
                }
                float w = param[local];
                float m = exp_avg[fidx];
                float v = exp_avg_sq[fidx];
                adamw_elem_step(g, w, m, v, p);
                exp_avg[fidx] = m;
                exp_avg_sq[fidx] = v;
                param[local] = w;
                if (bf16_dst != nullptr) {
                    bf16_dst[local] = __float2bfloat16_rn(w);
                }
            }
        }
    }
}
"""

_KERNEL_NAMES = [
    "prep_all_micro_u8_kernel",
    "prep_all_micro_i64_kernel",
    "mtp_topk_radix_idx_kernel",
    "gather_mtp_sel_and_stats_kernel",
    "gather_mtp_sel_parallel_kernel",
    "reduce_mtp_w_stats_kernel",
    "doc_boundaries_all_micro_kernel",
    "doc_boundaries_scan_tiles_kernel",
    "doc_boundaries_compact_kernel",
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
    "mtp_dual_multi_rmsnorm_fwd_bf16",
    "mtp_dual_multi_rmsnorm_fwd_bf16_efp32",
    "mtp_dual_multi_rmsnorm_fwd_fp32",
    "mtp_dual_res_rmsnorm_fwd_bf16",
    "mtp_dual_res_rmsnorm_fwd_fp32",
    "mtp_dual_res_rmsnorm_bwd_bf16",
    "mtp_dual_res_rmsnorm_bwd_fp32",
    "mtp_dual_rmsnorm_h_bwd_bf16",
    "mtp_dual_rmsnorm_h_bwd_fp32",
    "mtp_dual_reduce_part_dw_fp32",
    "mtp_dual_unweighted_bwd_bf16",
    "mtp_dual_unweighted_bwd_bf16_efp32",
    "mtp_dual_unweighted_bwd_fp32",
    "mtp_grad_sqnorm_kernel",
    "mtp_adamw_step_and_cache_kernel",
]


_RAW_STREAM_FN = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GET_DEV_FN = getattr(torch._C, "_cuda_getDevice", None)


class _RawCudaKernel:
    """Pre-bound `cuLaunchKernel` wrapper with zero-alloc C scalar / `__grid_constant__` struct packing."""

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
        self._sig_cache: dict[tuple, tuple[list, ctypes.Array]] = {}

    def __call__(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list,
        shared_mem: int = 0,
    ) -> None:
        _Tensor = torch.Tensor
        _Struct = ctypes.Structure
        _addressof = ctypes.addressof

        sig = tuple(
            0 if (isinstance(a, _Tensor) or a is None)
            else 1 if isinstance(a, _Struct)
            else 2 if isinstance(a, (int, bool))
            else 3 if isinstance(a, float)
            else 4
            for a in args
        )
        cached = self._sig_cache.get(sig)
        if cached is None:
            n = len(sig)
            slots = []
            c_ptrs = (ctypes.c_uint64 * n)()
            for i, kind in enumerate(sig):
                if kind == 0:
                    slot = ctypes.c_uint64(0)
                    slots.append(slot)
                    c_ptrs[i] = _addressof(slot)
                elif kind == 1:
                    slots.append(None)
                    c_ptrs[i] = 0
                elif kind == 2:
                    slot = ctypes.c_int32(0)
                    slots.append(slot)
                    c_ptrs[i] = _addressof(slot)
                elif kind == 3:
                    slot = ctypes.c_float(0.0)
                    slots.append(slot)
                    c_ptrs[i] = _addressof(slot)
                else:
                    raise TypeError(f"Unsupported kernel arg at {i}: {type(args[i])}")
            cached = (slots, c_ptrs)
            self._sig_cache[sig] = cached

        slots, c_ptrs = cached
        for i, a in enumerate(args):
            kind = sig[i]
            if kind == 0:
                slots[i].value = 0 if a is None else a.data_ptr()
            elif kind == 1:
                c_ptrs[i] = _addressof(a)
            elif kind == 2:
                slots[i].value = int(a)
            else:
                slots[i].value = a

        if _RAW_STREAM_FN is not None and _GET_DEV_FN is not None and torch.cuda.is_available():
            stream_ptr = _RAW_STREAM_FN(_GET_DEV_FN())
        else:
            stream_ptr = torch.cuda.current_stream().cuda_stream

        res = self._launch(
            self.func,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem,
            stream_ptr,
            c_ptrs,
            None,
        )
        if res != 0:
            torch.cuda._utils._check_cuda(res)


def compile_mtp_ptx_offline(arch: str = "90", cubin: bool = False) -> bytes:
    """Compiles `_MTP_CUDA_SOURCE` to PTX (or native SASS CUBIN) via `libnvrtc.so.12` even on CPU-only hosts."""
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
    if cubin and hasattr(libnvrtc, "nvrtcGetCUBINSize"):
        cubin_sz = ctypes.c_size_t()
        if libnvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)) == 0 and cubin_sz.value > 0:
            cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
            if libnvrtc.nvrtcGetCUBIN(prog, cubin_buf) == 0:
                libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                return cubin_buf.raw
    ptx_sz = ctypes.c_size_t()
    libnvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    libnvrtc.nvrtcGetPTX(prog, ptx_buf)
    libnvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.value


def _mtp_kernel_env_enabled() -> bool:
    req = os.environ.get("INK_A7_MTP_KERNEL", "").strip()
    if not req:
        return True
    req_lo = req.lower()
    if req_lo in ("auto", "1", "on", "cuda", "sm90"):
        return True
    if req_lo in ("0", "off", "none", "eager"):
        return False
    raise ValueError(
        f"Unknown INK_A7_MTP_KERNEL={req!r}; expected one of "
        "('auto', '1', 'on', 'cuda', 'sm90', '0', 'off', 'none', 'eager')"
    )


def get_mtp_kernels() -> Optional[dict[str, _RawCudaKernel]]:
    """Compiles and caches all 45 `extern "C"` kernels in a single native-SASS NVRTC module on the active CUDA device."""
    if not _mtp_kernel_env_enabled():
        return None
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

    image = compile_mtp_ptx_offline(arch=cc, cubin=True)
    libcuda = torch.cuda._utils._get_gpu_runtime_library()
    libcuda.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    libcuda.cuModuleLoadData.restype = ctypes.c_int
    libcuda.cuModuleGetFunction.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    libcuda.cuModuleGetFunction.restype = ctypes.c_int
    module = ctypes.c_void_p()
    with torch.cuda.current_stream():
        load_res = libcuda.cuModuleLoadData(ctypes.byref(module), image)
        if load_res != 0:
            ptx = compile_mtp_ptx_offline(arch=cc, cubin=False)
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


_ALLOW_MOCK_DISPATCH: bool = False


def _is_kern_tensor(t: torch.Tensor) -> bool:
    return (t.is_cuda or _ALLOW_MOCK_DISPATCH) and _mtp_kernel_env_enabled()


def _is_kern_dev(d: torch.device) -> bool:
    return (d.type == "cuda" or _ALLOW_MOCK_DISPATCH) and _mtp_kernel_env_enabled()


_DUAL_RETIRE_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _get_partial_dw_buf(device: torch.device, G: int, D: int) -> torch.Tensor:
    key = (device.type, device.index or 0, D)
    buf = _PARTIAL_BUF_CACHE.get(key)
    if buf is None or buf.shape[0] < G:
        buf = torch.empty((max(128, G), D), dtype=torch.float32, device=device)
        _PARTIAL_BUF_CACHE[key] = buf
    return buf[:G]


def _get_dual_retire_buf(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index or 0)
    buf = _DUAL_RETIRE_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((8,), dtype=torch.int32, device=device)
        _DUAL_RETIRE_CACHE[key] = buf
    return buf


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
        self.w3_cand_all = torch.empty((self.n_micro, n3), dtype=torch.float32, device=device)
        self.score_both = torch.full((2 * self.n_micro, n2), -1.0, dtype=torch.float32, device=device)
        self.score2_all = self.score_both[: self.n_micro]
        self.score3_pad = self.score_both[self.n_micro :]
        self.score3_all = self.score3_pad[:, :n3]
        self.block_w_sums = torch.empty((self.n_micro * self.num_w_blocks,), dtype=torch.float32, device=device)

        k2_alloc = max(1, self.k2_max)
        k3_alloc = max(1, self.k3_max)
        k_both_alloc = max(k2_alloc, k3_alloc)
        self.topk_val_both = torch.empty((2 * self.n_micro, k_both_alloc), dtype=torch.float32, device=device)
        self.topk_idx_both = torch.empty((2 * self.n_micro, k_both_alloc), dtype=torch.long, device=device)
        self.idx2_alloc = torch.empty((self.n_micro, k2_alloc), dtype=torch.long, device=device)
        self.idx3_alloc = torch.empty((self.n_micro, k3_alloc), dtype=torch.long, device=device)
        self.w2_sel_all = torch.empty((self.n_micro, k2_alloc), dtype=torch.float32, device=device)
        self.tgt2_all = torch.empty((self.n_micro, k2_alloc), dtype=torch.long, device=device)
        self.w3_sel_all = torch.empty((self.n_micro, k3_alloc), dtype=torch.float32, device=device)
        self.tgt3_all = torch.empty((self.n_micro, k3_alloc), dtype=torch.long, device=device)
        self.tok_emb_ids_all = torch.empty((self.n_micro, emb_stride_max), dtype=torch.long, device=device)
        self.gather_part_s23 = torch.empty((64,), dtype=torch.float32, device=device)
        self.gather_retire_cnt = torch.zeros((4,), dtype=torch.int32, device=device)
        self.w_stats = torch.zeros((3,), dtype=torch.float32, device=device)

        self._tgt_slices = [self.tgt_all[m_i] for m_i in range(self.n_micro)]
        self._w_slices = [self.w_all[m_i] for m_i in range(self.n_micro)]
        self._amask_slices = [self.amask_all[m_i] for m_i in range(self.n_micro)]
        self._conj_slices = [self.conj_all[m_i] for m_i in range(self.n_micro)]
        self._idx2_slices = [self.idx2_alloc[m_i] for m_i in range(self.n_micro)]
        self._idx3_slices = [self.idx3_alloc[m_i] for m_i in range(self.n_micro)]
        self._w2_sel_slices = [self.w2_sel_all[m_i] for m_i in range(self.n_micro)]
        self._tgt2_slices = [self.tgt2_all[m_i] for m_i in range(self.n_micro)]
        self._w3_sel_slices = [self.w3_sel_all[m_i] for m_i in range(self.n_micro)]
        self._tgt3_slices = [self.tgt3_all[m_i] for m_i in range(self.n_micro)]
        self._tok_full_slices = [self.tok_emb_ids_all[m_i] for m_i in range(self.n_micro)]
        self._w2_sel_flat = self.w2_sel_all.view(-1)
        self._tgt2_flat = self.tgt2_all.view(-1)
        self._w3_sel_flat = self.w3_sel_all.view(-1)
        self._tgt3_flat = self.tgt3_all.view(-1)
        self._tok_emb_flat = self.tok_emb_ids_all.view(-1)
        self._tp_params = TopkRadixParams()

        # Tile-parallel `doc_boundaries` workspace (`1` deferred event sync instead of `2 * n_micro` syncs)
        is_cuda = (device.type == "cuda" and torch.cuda.is_available())
        self.num_doc_tiles = max(1, (self.N_loc + 1023) // 1024)
        self.doc_tile_starts = torch.empty((self.n_micro, max(1, self.N_loc)), dtype=torch.int32, device=device)
        self.doc_tile_cnts = torch.empty((self.n_micro, self.num_doc_tiles), dtype=torch.int32, device=device)
        self.cu_all = torch.empty((self.n_micro, self.N_loc + 1), dtype=torch.int32, device=device)
        self.doc_meta_gpu = torch.empty((self.n_micro, 2), dtype=torch.int32, device=device)
        self.doc_meta_cpu = torch.empty((self.n_micro, 2), dtype=torch.int32, pin_memory=is_cuda)
        self.doc_meta_evt = torch.cuda.Event() if is_cuda else None
        self._doc_meta_synced: bool = True
        self._fallback_doc_bounds: Optional[list[tuple[torch.Tensor, int]]] = None

        self._pp_base = PrepParams()
        for i in range(9):
            self._pp_base.mtp_lut[i] = float(self.mtp_lut_host[i])
        self._pp_base.conj_mask = int(self.conj_mask_u32)
        self._pp_base.eos_id = int(self.eos_id)
        self._pp_base.N_loc = int(self.N_loc)
        self._pp_base.T = int(self.seq_len)
        self._pp_base.pad0 = 0

    def _ensure_doc_synced(self) -> None:
        if not self._doc_meta_synced:
            if self.doc_meta_evt is not None:
                self.doc_meta_evt.synchronize()
            self._doc_meta_synced = True

    def get_doc_bounds(self, m_i: int) -> tuple[torch.Tensor, int]:
        """Returns `(cu_seqlens, max_len)` for microbatch `m_i`, synchronizing `doc_meta_evt` at most once per step."""
        if self._fallback_doc_bounds is not None:
            return self._fallback_doc_bounds[m_i]
        self._ensure_doc_synced()
        num_docs = int(self.doc_meta_cpu[m_i, 0])
        mx = int(self.doc_meta_cpu[m_i, 1])
        return self.cu_all[m_i, : num_docs + 1], mx

    def resolve_doc_slices(self, micro_inputs: list) -> list:
        """Resolves deferred `(cu, mx)` entries in `micro_inputs` (synchronizing `doc_meta_evt` at most once)."""
        if not micro_inputs or micro_inputs[0][1] is not None:
            return micro_inputs
        out = []
        for m_i, it in enumerate(micro_inputs):
            cu, mx = self.get_doc_bounds(m_i)
            out.append((it[0], cu, mx, *it[3:]))
        return out

    def run_prep(
        self,
        ids_bl: torch.Tensor,
        cats_bl: torch.Tensor,
        w_lut_9_host: list[float] | tuple[float, ...],
        beta_conj_cur: float,
        lam2_cur: float,
        lam3_cur: float,
        doc_boundaries_fn,
        *,
        defer_doc_sync: bool = False,
    ):
        """Returns `(micro_inputs, w_stats)` with bit-exact Philox RNG stream and 1 (or 0 deferred) host event sync."""
        do_conj = bool(beta_conj_cur > 0.0)
        do_m2 = bool(lam2_cur > 0.0 and self.N_loc >= 2)
        do_m3 = bool(lam3_cur > 0.0 and self.N_loc >= 3)
        k2 = self.k2_max if do_m2 else 0
        k3 = self.k3_max if do_m3 else 0

        kerns = get_mtp_kernels() if (_is_kern_dev(self.device) and _is_kern_tensor(ids_bl)) else None
        if kerns is None or cats_bl.dtype not in (torch.uint8, torch.int64):
            return self._run_prep_fallback(
                ids_bl, cats_bl, w_lut_9_host, do_conj, do_m2, do_m3, k2, k3, doc_boundaries_fn
            )

        ids_c = ids_bl if ids_bl.is_contiguous() else ids_bl.contiguous()
        cats_c = cats_bl if cats_bl.is_contiguous() else cats_bl.contiguous()

        pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None)
        has_pre_cu_mx = pre_cu_mx is not None and len(pre_cu_mx) == self.n_micro
        use_gpu_doc = (not has_pre_cu_mx) and (
            getattr(doc_boundaries_fn, "__name__", "") in ("doc_boundaries", "doc_boundaries_no_max")
        )
        if use_gpu_doc:
            kerns["doc_boundaries_scan_tiles_kernel"](
                (self.num_doc_tiles, self.n_micro, 1),
                (256, 1, 1),
                [
                    ids_c,
                    self.doc_tile_starts,
                    self.doc_tile_cnts,
                    self.N_loc,
                    self.seq_len,
                    self.eos_id,
                    self.num_doc_tiles,
                ],
            )
            kerns["doc_boundaries_compact_kernel"](
                (self.n_micro, 1, 1),
                (256, 1, 1),
                [
                    self.doc_tile_starts,
                    self.doc_tile_cnts,
                    self.cu_all,
                    self.doc_meta_gpu,
                    self.N_loc,
                    self.seq_len,
                    self.num_doc_tiles,
                ],
            )
            self.doc_meta_cpu.copy_(self.doc_meta_gpu, non_blocking=True)
            if self.doc_meta_evt is not None:
                self.doc_meta_evt.record()
            self._doc_meta_synced = False
            self._fallback_doc_bounds = None

        # Preserve exact `for m_i in range(n_micro)` Philox RNG draw order (`uniform_()` == `torch.rand_like`)
        if do_m2 or do_m3:
            n3_draw = max(1, self.N_loc - 2)
            for m_i in range(self.n_micro):
                if do_m2:
                    self.score2_all[m_i].uniform_()
                if do_m3:
                    self.score3_pad[m_i, :n3_draw].uniform_()

        pp = self._pp_base
        for i in range(9):
            pp.w_lut[i] = float(w_lut_9_host[i])
        pp.do_conj = 1 if do_conj else 0
        pp.do_m2 = 1 if do_m2 else 0
        pp.do_m3 = 1 if do_m3 else 0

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
                self.score3_pad,
                self.block_w_sums,
                pp,
            ],
        )

        idx2_all = None
        idx3_all = None
        if k2 > 0 or k3 > 0:
            tp = self._tp_params
            tp.n_micro = self.n_micro
            if k2 > 0 and k3 > 0:
                tp.score2 = int(self.score2_all.data_ptr())
                tp.score3 = int(self.score3_pad.data_ptr())
                tp.idx2 = int(self.idx2_alloc.data_ptr())
                tp.idx3 = int(self.idx3_alloc.data_ptr())
                tp.stride2 = int(self.score2_all.stride(0))
                tp.stride3 = int(self.score3_pad.stride(0))
                tp.S2 = self.N_loc - 1
                tp.S3 = self.N_loc - 2
                tp.k2 = k2
                tp.k3 = k3
                tp.do_m2 = 1
                kerns["mtp_topk_radix_idx_kernel"]((2 * self.n_micro, 1, 1), (512, 1, 1), [tp])
                idx2_all = self.idx2_alloc
                idx3_all = self.idx3_alloc
            elif k2 > 0:
                tp.score2 = int(self.score2_all.data_ptr())
                tp.score3 = 0
                tp.idx2 = int(self.idx2_alloc.data_ptr())
                tp.idx3 = 0
                tp.stride2 = int(self.score2_all.stride(0))
                tp.stride3 = 0
                tp.S2 = self.N_loc - 1
                tp.S3 = 0
                tp.k2 = k2
                tp.k3 = 0
                tp.do_m2 = 1
                kerns["mtp_topk_radix_idx_kernel"]((self.n_micro, 1, 1), (512, 1, 1), [tp])
                idx2_all = self.idx2_alloc
            else:
                tp.score2 = 0
                tp.score3 = int(self.score3_pad.data_ptr())
                tp.idx2 = 0
                tp.idx3 = int(self.idx3_alloc.data_ptr())
                tp.stride2 = 0
                tp.stride3 = int(self.score3_pad.stride(0))
                tp.S2 = 0
                tp.S3 = self.N_loc - 2
                tp.k2 = 0
                tp.k3 = k3
                tp.do_m2 = 0
                kerns["mtp_topk_radix_idx_kernel"]((self.n_micro, 1, 1), (512, 1, 1), [tp])
                idx3_all = self.idx3_alloc

        emb_stride = k2 + 2 * k3
        w2_sel_flat = self._w2_sel_flat
        tgt2_flat = self._tgt2_flat
        w3_sel_flat = self._w3_sel_flat
        tgt3_flat = self._tgt3_flat
        tok_emb_flat = self._tok_emb_flat
        tot_gather = self.n_micro * (k2 + k3)
        tot_wb = self.n_micro * self.num_w_blocks
        if tot_gather > 0:
            G_gather = min(32, max(1, (tot_gather + 255) // 256))
            kerns["gather_mtp_sel_parallel_kernel"](
                (G_gather, 1, 1),
                (256, 1, 1),
                [
                    self.tgt_all,
                    self.w2_cand_all,
                    idx2_all,
                    self.w3_cand_all,
                    idx3_all,
                    w2_sel_flat,
                    tgt2_flat,
                    w3_sel_flat,
                    tgt3_flat,
                    tok_emb_flat,
                    self.gather_part_s23,
                    self.block_w_sums,
                    self.w_stats,
                    self.gather_retire_cnt,
                    self.n_micro,
                    self.N_loc,
                    k2,
                    k3,
                    tot_wb,
                ],
            )
        else:
            kerns["reduce_mtp_w_stats_kernel"](
                (1, 1, 1),
                (256, 1, 1),
                [
                    self.block_w_sums,
                    self.gather_part_s23,
                    self.w_stats,
                    tot_wb,
                    0,
                ],
            )

        if use_gpu_doc and not defer_doc_sync:
            self._ensure_doc_synced()
        elif has_pre_cu_mx:
            self._fallback_doc_bounds = list(pre_cu_mx)
            self._doc_meta_synced = True
        elif not use_gpu_doc:
            fb_bounds: list[tuple[torch.Tensor, int]] = []
            for m_i in range(self.n_micro):
                ids_2d = ids_c[m_i * self.micro : (m_i + 1) * self.micro]
                fb_bounds.append(doc_boundaries_fn(ids_2d, eos_id=self.eos_id))
            self._fallback_doc_bounds = fb_bounds
            self._doc_meta_synced = True

        full_tok_slices = (do_m2 and do_m3 and k2 == self.k2_max and k3 == self.k3_max and emb_stride > 0)
        micro_inputs = []
        for m_i in range(self.n_micro):
            ids_2d = ids_c[m_i * self.micro : (m_i + 1) * self.micro]
            if use_gpu_doc and defer_doc_sync:
                cu, mx = None, 0
            else:
                cu, mx = self.get_doc_bounds(m_i)
            ids_1d = ids_2d.reshape(-1)
            tgt_1d = self._tgt_slices[m_i]
            w_m = self._w_slices[m_i]
            a_mask_m = self._amask_slices[m_i]
            conj_m = self._conj_slices[m_i] if do_conj else None
            idx2 = self._idx2_slices[m_i] if do_m2 else None
            w2_sel = self._w2_sel_slices[m_i] if do_m2 else None
            tgt2 = self._tgt2_slices[m_i] if do_m2 else None
            idx3 = self._idx3_slices[m_i] if do_m3 else None
            w3_sel = self._w3_sel_slices[m_i] if do_m3 else None
            tgt3 = self._tgt3_slices[m_i] if do_m3 else None
            if full_tok_slices:
                tok_ids_m = self._tok_full_slices[m_i]
            elif emb_stride > 0:
                tok_ids_m = tok_emb_flat[m_i * emb_stride : (m_i + 1) * emb_stride]
            else:
                tok_ids_m = None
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
        fb_bounds: list[tuple[torch.Tensor, int]] = []
        pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None)
        has_pre_cu_mx = pre_cu_mx is not None and len(pre_cu_mx) == self.n_micro
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=self.device)

        for m_i in range(self.n_micro):
            ids_2d = ids_bl[m_i * self.micro : (m_i + 1) * self.micro]
            cats_2d = cats_bl[m_i * self.micro : (m_i + 1) * self.micro]
            cu, mx = pre_cu_mx[m_i] if has_pre_cu_mx else doc_boundaries_fn(ids_2d, eos_id=self.eos_id)
            fb_bounds.append((cu, mx))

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
        self._fallback_doc_bounds = fb_bounds
        self._doc_meta_synced = True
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

        kerns = get_mtp_kernels() if (_is_kern_tensor(h_c) and h_c.dtype in (torch.bfloat16, torch.float32)) else None
        if kerns is not None and (k2 > 0 or k3 > 0):
            if k2 > 0 and k3 > 0:
                idx2_c = idx2 if idx2.is_contiguous() else idx2.contiguous()
                idx3_c = idx3 if idx3.is_contiguous() else idx3.contiguous()
                h_both = torch.empty((k2 + k3, D), dtype=h_c.dtype, device=h_c.device)
                h2_in = h_both[:k2]
                h3_in = h_both[k2:]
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
            if (_is_kern_tensor(out) and out.dtype in (torch.bfloat16, torch.float32) and ctx.unique_indices and not torch.is_grad_enabled())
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
_CAN_FP32_OUT_BADDBMM: Optional[bool] = None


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


def _can_use_bf16_baddbmm_fp32_out(device: torch.device) -> bool:
    global _CAN_FP32_OUT_BADDBMM
    if _CAN_FP32_OUT_BADDBMM is not None:
        return _CAN_FP32_OUT_BADDBMM
    if device.type != "cuda":
        return False
    try:
        a = torch.ones((2, 16, 16), dtype=torch.bfloat16, device=device)
        buf = torch.zeros((1024,), dtype=torch.float32, device=device)
        o = torch.as_strided(buf, (2, 16, 16), (512, 16, 1), 0)
        torch.baddbmm(o, a.transpose(1, 2), a, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=o)
        _CAN_FP32_OUT_BADDBMM = bool(float(o[0, 0, 0].item()) == 16.0 and float(o[1, 0, 0].item()) == 16.0)
    except Exception:
        _CAN_FP32_OUT_BADDBMM = False
    return _CAN_FP32_OUT_BADDBMM


def _same_grad_storage(g1: torch.Tensor, g2: torch.Tensor, min_end_elems: int) -> bool:
    b1 = g1._base
    if b1 is not None and b1 is g2._base:
        return min_end_elems <= b1.numel() + b1.storage_offset()
    return (
        g1.untyped_storage().data_ptr() == g2.untyped_storage().data_ptr()
        and min_end_elems * g1.element_size() <= g1.untyped_storage().nbytes()
    )


def _accum_gc_pair_wgrad(
    wg_p: torch.Tensor,
    wc_p: torch.Tensor,
    d_gc: torch.Tensor,
    cat_in: torch.Tensor,
    mid: int,
    in_d: int,
    dt: torch.dtype,
    use_fp32_mm: bool,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Single-GEMM `[w_gate; w_cand]` wgrad accumulation when adjacent in `mtp_flat_buf`, else split fallback."""
    wg_g = wg_p.grad
    wc_g = wc_p.grad
    if (
        wg_p.requires_grad
        and wc_p.requires_grad
        and wg_g is not None
        and wc_g is not None
        and wg_g.dtype == torch.float32
        and wc_g.dtype == torch.float32
        and wg_g.is_contiguous()
        and wc_g.is_contiguous()
        and wc_g.data_ptr() == wg_g.data_ptr() + mid * in_d * 4
        and _same_grad_storage(wg_g, wc_g, wg_g.storage_offset() + 2 * mid * in_d)
        and not torch.is_grad_enabled()
        and (dt == torch.float32 or use_fp32_mm)
    ):
        g_gc_view = torch.as_strided(
            wg_g,
            (2 * mid, in_d),
            (in_d, 1),
            wg_g.storage_offset(),
        )
        if dt == torch.bfloat16:
            torch.addmm(g_gc_view, d_gc.t(), cat_in, beta=1.0, alpha=1.0, out_dtype=torch.float32, out=g_gc_view)
        else:
            torch.addmm(g_gc_view, d_gc.t(), cat_in, beta=1.0, alpha=1.0, out=g_gc_view)
        return None, None
    d_w_gate = _accum_linear_wgrad(wg_p, d_gc[:, :mid], cat_in, use_fp32_mm)
    d_w_cand = _accum_linear_wgrad(wc_p, d_gc[:, mid:], cat_in, use_fp32_mm)
    return d_w_gate, d_w_cand


def _accum_wproj_pair_wgrad(
    wp2_p: torch.Tensor,
    wp3_p: torch.Tensor,
    u_both: torch.Tensor,
    gated_both: torch.Tensor,
    K: int,
    D: int,
    mid: int,
    dt: torch.dtype,
    use_fp32_mm: bool,
    dev: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Single batched-GEMM `(w_proj2, w_proj3)` wgrad via strided `baddbmm` into `mtp_flat_buf` when `K2 == K3`."""
    wp2_g = wp2_p.grad
    wp3_g = wp3_p.grad
    if (
        wp2_p.requires_grad
        and wp3_p.requires_grad
        and wp2_g is not None
        and wp3_g is not None
        and wp2_g.dtype == torch.float32
        and wp3_g.dtype == torch.float32
        and wp2_g.is_contiguous()
        and wp3_g.is_contiguous()
        and not torch.is_grad_enabled()
    ):
        off2 = wp2_g.storage_offset()
        off3 = wp3_g.storage_offset()
        n_elem = D * mid
        if (
            off3 >= off2 + n_elem
            and wp3_g.data_ptr() == wp2_g.data_ptr() + (off3 - off2) * 4
            and _same_grad_storage(wp2_g, wp3_g, off3 + n_elem)
        ):
            if dt == torch.float32:
                g_pair = torch.as_strided(wp2_g, (2, D, mid), (off3 - off2, mid, 1), off2)
                torch.baddbmm(
                    g_pair,
                    u_both.view(2, K, D).transpose(1, 2),
                    gated_both.view(2, K, mid),
                    beta=1.0,
                    alpha=1.0,
                    out=g_pair,
                )
                return None, None
            if dt == torch.bfloat16 and _can_use_bf16_baddbmm_fp32_out(dev):
                g_pair = torch.as_strided(wp2_g, (2, D, mid), (off3 - off2, mid, 1), off2)
                torch.baddbmm(
                    g_pair,
                    u_both.view(2, K, D).transpose(1, 2),
                    gated_both.view(2, K, mid),
                    beta=1.0,
                    alpha=1.0,
                    out_dtype=torch.float32,
                    out=g_pair,
                )
                return None, None
    d_w_proj2 = _accum_linear_wgrad(wp2_p, u_both[:K], gated_both[:K], use_fp32_mm)
    d_w_proj3 = _accum_linear_wgrad(wp3_p, u_both[K:], gated_both[K:], use_fp32_mm)
    return d_w_proj2, d_w_proj3


def _prep_rmsnorm_dw_dst(param: torch.Tensor, need_grad: bool, D: int, dev: torch.device) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(kernel_dst_tensor, autograd_return_tensor)` for FP32 RMSNorm weight gradient accumulation."""
    if (
        param.requires_grad
        and param.grad is not None
        and param.grad.dtype == torch.float32
        and param.grad.is_contiguous()
        and not torch.is_grad_enabled()
    ):
        return param.grad, None
    if need_grad:
        g_out = torch.zeros((D,), dtype=torch.float32, device=dev)
        return g_out, g_out
    return None, None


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

        kerns = get_mtp_kernels() if (_is_kern_tensor(h_sel) and dt in (torch.bfloat16, torch.float32)) else None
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
            ctx.w_gate_param = w_gate
            ctx.w_cand_param = w_cand
            ctx.w_proj_param = w_proj
            ctx.ln_h_param = ln_h
            ctx.out_ln_param = out_ln
            need_e1 = bool(ctx.needs_input_grad[1])
            need_e2 = bool(n_parts == 3 and ctx.needs_input_grad[2] and e2_c is not None)
            ctx.has_saved_e1 = need_e1
            ctx.has_saved_e2 = need_e2
            saved = [h_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt]
            if need_e1:
                saved.append(e1_c)
            if need_e2:
                saved.append(e2_c)
            ctx.save_for_backward(*saved)
        return z_out

    @staticmethod
    def backward(ctx, dz: torch.Tensor):
        saved = ctx.saved_tensors
        h_c, ln_h_c, out_ln_c, cat_in, rstd_in, gc, gated, u_buf, rstd_out, w_gc_dt, w_proj_dt = saved[:11]
        pos = 11
        e1_c = saved[pos] if ctx.has_saved_e1 else None
        if ctx.has_saved_e1:
            pos += 1
        e2_c = saved[pos] if ctx.has_saved_e2 else None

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
        dst_oln, d_out_ln = _prep_rmsnorm_dw_dst(ctx.out_ln_param, bool(ctx.needs_input_grad[7]), D, dz_c.device)
        if dst_oln is not None:
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, dst_oln, G, D])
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
        d_w_gate, d_w_cand = _accum_gc_pair_wgrad(
            ctx.w_gate_param, ctx.w_cand_param, d_gc, cat_in, mid, n_parts * D, dt, use_fp32_mm
        )

        # 5. `ln_h` RMSNorm backward + fused `+ du_dt` residual into `d_h_sel`
        need_dh = bool(ctx.needs_input_grad[0])
        dh_out = torch.empty_like(h_c) if need_dh else None
        kerns[f"mtp_rmsnorm_h_bwd_{sfx}"](
            (G, 1, 1),
            (256, 1, 1),
            [d_cat_in, h_c, du_dt, rstd_in, ln_h_c, dh_out, part_dw, K, D, n_parts, 1 if need_dh else 0],
        )
        dst_lnh, d_ln_h = _prep_rmsnorm_dw_dst(ctx.ln_h_param, bool(ctx.needs_input_grad[3]), D, dz_c.device)
        if dst_lnh is not None:
            kerns["mtp_reduce_part_dw_fp32"](((D + 255) // 256, 1, 1), (256, 1, 1), [part_dw, dst_lnh, G, D])

        rmsnorm_sfx = ctx.rmsnorm_sfx
        de1 = None
        if ctx.needs_input_grad[1] and e1_c is not None:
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


def _as_paired_w_proj(w_proj2_dt: torch.Tensor, w_proj3_dt: torch.Tensor) -> Optional[torch.Tensor]:
    """Returns zero-copy `(2, D, mid)` view when `w_proj2_dt` & `w_proj3_dt` are adjacent inside one storage."""
    if (
        w_proj2_dt.ndim == 2
        and w_proj2_dt.shape == w_proj3_dt.shape
        and w_proj2_dt.dtype == w_proj3_dt.dtype
        and w_proj2_dt.is_contiguous()
        and w_proj3_dt.is_contiguous()
        and w_proj2_dt.untyped_storage().data_ptr() == w_proj3_dt.untyped_storage().data_ptr()
    ):
        D, mid = w_proj2_dt.shape
        eb = w_proj2_dt.element_size()
        nbytes = D * mid * eb
        st_bytes = w_proj2_dt.untyped_storage().nbytes()
        off2 = w_proj2_dt.storage_offset() * eb
        if w_proj3_dt.data_ptr() == w_proj2_dt.data_ptr() + nbytes and off2 + 2 * nbytes <= st_bytes:
            return torch.as_strided(w_proj2_dt, (2, D, mid), (D * mid, mid, 1))
    return None


class FusedDualMTPHorizonOp(torch.autograd.Function):
    """Joint exact-math `(head2, head3)` forward & backward cutting non-GEMM launches and temp buffers in half."""

    @staticmethod
    def forward(
        ctx,
        h2_sel: torch.Tensor,
        h3_sel: torch.Tensor,
        e2_1: torch.Tensor,
        e3_1: torch.Tensor,
        e3_2: torch.Tensor,
        ln_h2: torch.Tensor,
        w_gate2: torch.Tensor,
        w_cand2: torch.Tensor,
        w_proj2: torch.Tensor,
        out_ln2: torch.Tensor,
        ln_h3: torch.Tensor,
        w_gate3: torch.Tensor,
        w_cand3: torch.Tensor,
        w_proj3: torch.Tensor,
        out_ln3: torch.Tensor,
        w_gc2_cached: Optional[torch.Tensor],
        w_proj2_cached: Optional[torch.Tensor],
        w_gc3_cached: Optional[torch.Tensor],
        w_proj3_cached: Optional[torch.Tensor],
        eps: float,
        comm_pack: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = h2_sel.dtype
        K2, D = h2_sel.shape
        K3 = h3_sel.shape[0]
        mid = w_gate2.shape[0]
        dev = h2_sel.device

        kerns = get_mtp_kernels() if (_is_kern_tensor(h2_sel) and dt in (torch.bfloat16, torch.float32)) else None
        if kerns is None or K2 <= 0 or K3 <= 0:
            p2 = [
                F.rms_norm(h2_sel.float(), (D,), weight=ln_h2.float(), eps=eps).to(dt),
                F.rms_norm(e2_1.float(), (D,), eps=eps).to(dt),
            ]
            c2 = torch.cat(p2, dim=-1)
            g2 = F.silu(F.linear(c2, w_gate2.to(dt))) * F.linear(c2, w_cand2.to(dt))
            z2 = F.rms_norm((h2_sel + F.linear(g2, w_proj2.to(dt))).float(), (D,), weight=out_ln2.float(), eps=eps).to(dt)

            p3 = [
                F.rms_norm(h3_sel.float(), (D,), weight=ln_h3.float(), eps=eps).to(dt),
                F.rms_norm(e3_1.float(), (D,), eps=eps).to(dt),
                F.rms_norm(e3_2.float(), (D,), eps=eps).to(dt),
            ]
            c3 = torch.cat(p3, dim=-1)
            g3 = F.silu(F.linear(c3, w_gate3.to(dt))) * F.linear(c3, w_cand3.to(dt))
            z3 = F.rms_norm((h3_sel + F.linear(g3, w_proj3.to(dt))).float(), (D,), weight=out_ln3.float(), eps=eps).to(dt)
            return z2, z3

        sfx = "bf16" if dt == torch.bfloat16 else "fp32"
        h2_c = h2_sel if h2_sel.is_contiguous() else h2_sel.contiguous()
        h3_c = h3_sel if (h3_sel.dtype == dt and h3_sel.is_contiguous()) else h3_sel.to(dt).contiguous()
        if dt == torch.float32:
            e2_1_c = e2_1 if (e2_1.dtype == torch.float32 and e2_1.is_contiguous()) else e2_1.to(torch.float32).contiguous()
            e3_1_c = e3_1 if (e3_1.dtype == torch.float32 and e3_1.is_contiguous()) else e3_1.to(torch.float32).contiguous()
            e3_2_c = e3_2 if (e3_2.dtype == torch.float32 and e3_2.is_contiguous()) else e3_2.to(torch.float32).contiguous()
            rmsnorm_sfx = "fp32"
        else:
            e_dt = e2_1.dtype if e2_1.dtype in (torch.bfloat16, torch.float32) else torch.float32
            if e3_1.dtype != e_dt or e3_2.dtype != e_dt:
                e_dt = torch.float32
            e2_1_c = e2_1 if (e2_1.dtype == e_dt and e2_1.is_contiguous()) else e2_1.to(e_dt).contiguous()
            e3_1_c = e3_1 if (e3_1.dtype == e_dt and e3_1.is_contiguous()) else e3_1.to(e_dt).contiguous()
            e3_2_c = e3_2 if (e3_2.dtype == e_dt and e3_2.is_contiguous()) else e3_2.to(e_dt).contiguous()
            rmsnorm_sfx = "bf16_efp32" if e_dt == torch.float32 else "bf16"
        ln_h2_c = ln_h2 if (ln_h2.dtype == torch.float32 and ln_h2.is_contiguous()) else ln_h2.float().contiguous()
        out_ln2_c = out_ln2 if (out_ln2.dtype == torch.float32 and out_ln2.is_contiguous()) else out_ln2.float().contiguous()
        ln_h3_c = ln_h3 if (ln_h3.dtype == torch.float32 and ln_h3.is_contiguous()) else ln_h3.float().contiguous()
        out_ln3_c = out_ln3 if (out_ln3.dtype == torch.float32 and out_ln3.is_contiguous()) else out_ln3.float().contiguous()

        need_bwd = (not torch.is_inference_mode_enabled()) and any(ctx.needs_input_grad)
        need_e2_1 = bool(need_bwd and ctx.needs_input_grad[2])
        need_e3_1 = bool(need_bwd and ctx.needs_input_grad[3])
        need_e3_2 = bool(need_bwd and ctx.needs_input_grad[4])
        rstd_stride2 = 2 if need_e2_1 else 1
        rstd_stride3 = 3 if (need_e3_1 or need_e3_2) else 1
        rstd2_len = K2 * rstd_stride2
        rstd3_len = K3 * rstd_stride3
        K_tot = K2 + K3

        # 1. Joint 5-part input RMSNorm across head2 (`2*K2` blocks) + head3 (`3*K3` blocks) in 1 packed buffer + 1 launch
        cat_split = 2 * K2 * D
        cat_both = torch.empty((cat_split + 3 * K3 * D,), dtype=dt, device=dev)
        cat2_in = cat_both[:cat_split].view(K2, 2 * D)
        cat3_in = cat_both[cat_split:].view(K3, 3 * D)
        rstd_all = torch.empty((rstd2_len + rstd3_len,), dtype=torch.float32, device=dev) if need_bwd else None

        p_mn = DualMultiNormFwdParams()
        p_mn.h2 = int(h2_c.data_ptr())
        p_mn.e2_1 = int(e2_1_c.data_ptr())
        p_mn.h3 = int(h3_c.data_ptr())
        p_mn.e3_1 = int(e3_1_c.data_ptr())
        p_mn.e3_2 = int(e3_2_c.data_ptr())
        p_mn.ln_h2 = int(ln_h2_c.data_ptr())
        p_mn.ln_h3 = int(ln_h3_c.data_ptr())
        p_mn.cat2 = int(cat2_in.data_ptr())
        p_mn.cat3 = int(cat3_in.data_ptr())
        p_mn.rstd2 = int(rstd_all.data_ptr()) if rstd_all is not None else 0
        p_mn.rstd3 = (int(rstd_all.data_ptr()) + rstd2_len * 4) if rstd_all is not None else 0
        p_mn.K2 = K2
        p_mn.D = D
        p_mn.rstd_stride2 = rstd_stride2
        p_mn.rstd_stride3 = rstd_stride3
        p_mn.eps = float(eps)
        p_mn.pad0 = 0
        kerns[f"mtp_dual_multi_rmsnorm_fwd_{rmsnorm_sfx}"]((2 * K2 + 3 * K3, 1, 1), (256, 1, 1), [p_mn])

        w_gc2_dt = w_gc2_cached if (dt == torch.bfloat16 and w_gc2_cached is not None) else torch.cat([w_gate2.to(dt), w_cand2.to(dt)], dim=0)
        w_gc3_dt = w_gc3_cached if (dt == torch.bfloat16 and w_gc3_cached is not None) else torch.cat([w_gate3.to(dt), w_cand3.to(dt)], dim=0)
        if dt == torch.bfloat16 and w_proj2_cached is not None and w_proj3_cached is not None:
            w_proj2_dt = w_proj2_cached
            w_proj3_dt = w_proj3_cached
        elif K2 == K3 and w_proj2.shape == w_proj3.shape:
            w_proj_stack = torch.stack((w_proj2.to(dt), w_proj3.to(dt)), dim=0)
            w_proj2_dt = w_proj_stack[0]
            w_proj3_dt = w_proj_stack[1]
        else:
            w_proj2_dt = w_proj2.to(dt)
            w_proj3_dt = w_proj3.to(dt)
        w_proj_both_dt = _as_paired_w_proj(w_proj2_dt, w_proj3_dt) if K2 == K3 else None

        # 2. Gate/cand GEMMs into shared `[K2 + K3, 2*mid]` buffer + 1-launch SwiGLU across `K2 + K3` rows
        gc_both = torch.empty((K_tot, 2 * mid), dtype=dt, device=dev)
        torch.mm(cat2_in, w_gc2_dt.t(), out=gc_both[:K2])
        torch.mm(cat3_in, w_gc3_dt.t(), out=gc_both[K2:])
        gated_both = torch.empty((K_tot, mid), dtype=dt, device=dev)
        kerns[f"mtp_swiglu_fwd_{sfx}"]((K_tot, 1, 1), (256, 1, 1), [gc_both, gated_both, mid])

        # 3. Down-proj GEMM (`1` batched `bmm` when `K2 == K3`) + 1-launch residual + output RMSNorm -> `z_both = [z2; z3]`
        u_both = torch.empty((K_tot, D), dtype=dt, device=dev)
        if w_proj_both_dt is not None:
            torch.bmm(gated_both.view(2, K2, mid), w_proj_both_dt.transpose(1, 2), out=u_both.view(2, K2, D))
        else:
            torch.mm(gated_both[:K2], w_proj2_dt.t(), out=u_both[:K2])
            torch.mm(gated_both[K2:], w_proj3_dt.t(), out=u_both[K2:])
        z_both = torch.empty((K_tot, D), dtype=dt, device=dev)
        rstd_out_both = torch.empty((K_tot,), dtype=torch.float32, device=dev) if need_bwd else None
        kerns[f"mtp_dual_res_rmsnorm_fwd_{sfx}"](
            (K_tot, 1, 1),
            (256, 1, 1),
            [h2_c, h3_c, u_both, out_ln2_c, out_ln3_c, z_both, rstd_out_both, K2, D, float(eps)],
        )

        if need_bwd:
            ctx.k2 = K2
            ctx.k3 = K3
            ctx.d = D
            ctx.mid = mid
            ctx.dt = dt
            ctx.rmsnorm_sfx = rmsnorm_sfx
            ctx.orig_h3_dtype = h3_sel.dtype
            ctx.orig_e21_dtype = e2_1.dtype
            ctx.orig_e31_dtype = e3_1.dtype
            ctx.orig_e32_dtype = e3_2.dtype
            ctx.rstd_stride2 = rstd_stride2
            ctx.rstd_stride3 = rstd_stride3
            ctx.ln_h2_param = ln_h2
            ctx.w_gate2_param = w_gate2
            ctx.w_cand2_param = w_cand2
            ctx.w_proj2_param = w_proj2
            ctx.out_ln2_param = out_ln2
            ctx.ln_h3_param = ln_h3
            ctx.w_gate3_param = w_gate3
            ctx.w_cand3_param = w_cand3
            ctx.w_proj3_param = w_proj3
            ctx.out_ln3_param = out_ln3

            ctx.has_e2_1 = need_e2_1
            ctx.has_e3_1 = need_e3_1
            ctx.has_e3_2 = need_e3_2
            ctx.comm_pack = comm_pack
            saved = [
                h2_c,
                h3_c,
                ln_h2_c,
                out_ln2_c,
                ln_h3_c,
                out_ln3_c,
                cat_both,
                rstd_all,
                gc_both,
                gated_both,
                u_both,
                rstd_out_both,
                w_gc2_dt,
                w_proj2_dt,
                w_gc3_dt,
                w_proj3_dt,
            ]
            if need_e2_1:
                saved.append(e2_1_c)
            if need_e3_1:
                saved.append(e3_1_c)
            if need_e3_2:
                saved.append(e3_2_c)
            ctx.save_for_backward(*saved)

        return z_both[:K2], z_both[K2:]

    @staticmethod
    def backward(ctx, dz2: Optional[torch.Tensor], dz3: Optional[torch.Tensor]):
        saved = ctx.saved_tensors
        (
            h2_c,
            h3_c,
            ln_h2_c,
            out_ln2_c,
            ln_h3_c,
            out_ln3_c,
            cat_both,
            rstd_all,
            gc_both,
            gated_both,
            u_both,
            rstd_out_both,
            w_gc2_dt,
            w_proj2_dt,
            w_gc3_dt,
            w_proj3_dt,
        ) = saved[:16]
        pos = 16
        e2_1_c = saved[pos] if ctx.has_e2_1 else None
        if ctx.has_e2_1:
            pos += 1
        e3_1_c = saved[pos] if ctx.has_e3_1 else None
        if ctx.has_e3_1:
            pos += 1
        e3_2_c = saved[pos] if ctx.has_e3_2 else None

        K2 = ctx.k2
        K3 = ctx.k3
        K_tot = K2 + K3
        D = ctx.d
        cat_split = 2 * K2 * D
        cat2_in = cat_both[:cat_split].view(K2, 2 * D)
        cat3_in = cat_both[cat_split:].view(K3, 3 * D)
        mid = ctx.mid
        dt = ctx.dt
        rstd_stride2 = ctx.rstd_stride2
        rstd_stride3 = ctx.rstd_stride3
        rstd2_len = K2 * rstd_stride2
        dev = h2_c.device
        sfx = "bf16" if dt == torch.bfloat16 else "fp32"
        kerns = get_mtp_kernels()

        dz2_c = torch.zeros((K2, D), dtype=dt, device=dev) if dz2 is None else (dz2 if dz2.is_contiguous() else dz2.contiguous())
        dz3_c = torch.zeros((K3, D), dtype=dt, device=dev) if dz3 is None else (dz3 if dz3.is_contiguous() else dz3.contiguous())
        G2 = min(K2, 64)
        G3 = min(K3, 64)
        part_dw = _get_partial_dw_buf(dev, G2 + G3, D)
        fuse_dw = (D <= 2048)
        retire_buf = _get_dual_retire_buf(dev) if fuse_dw else None

        dst_oln2, d_out_ln2 = _prep_rmsnorm_dw_dst(ctx.out_ln2_param, bool(ctx.needs_input_grad[9]), D, dev)
        dst_oln3, d_out_ln3 = _prep_rmsnorm_dw_dst(ctx.out_ln3_param, bool(ctx.needs_input_grad[14]), D, dev)
        has_oln_dw = (dst_oln2 is not None or dst_oln3 is not None)

        # 1. Joint `(out_ln2, out_ln3)` RMSNorm + residual split + fused last-CTA `part_dw` retirement
        p_rb = DualResNormBwdParams()
        p_rb.dz2 = int(dz2_c.data_ptr())
        p_rb.dz3 = int(dz3_c.data_ptr())
        p_rb.u_both = int(u_both.data_ptr())
        p_rb.rstd_out_both = int(rstd_out_both.data_ptr())
        p_rb.out_ln2 = int(out_ln2_c.data_ptr())
        p_rb.out_ln3 = int(out_ln3_c.data_ptr())
        p_rb.part_dw_both = int(part_dw.data_ptr())
        p_rb.dw_acc2 = int(dst_oln2.data_ptr()) if (fuse_dw and dst_oln2 is not None) else 0
        p_rb.dw_acc3 = int(dst_oln3.data_ptr()) if (fuse_dw and dst_oln3 is not None) else 0
        p_rb.retire_cnt = int(retire_buf.data_ptr()) if (fuse_dw and has_oln_dw) else 0
        p_rb.K2 = K2
        p_rb.K3 = K3
        p_rb.G2 = G2
        p_rb.G3 = G3
        p_rb.D = D
        p_rb.pad0 = 0
        kerns[f"mtp_dual_res_rmsnorm_bwd_{sfx}"]((G2 + G3, 1, 1), (256, 1, 1), [p_rb])

        if (not fuse_dw) and has_oln_dw:
            kerns["mtp_dual_reduce_part_dw_fp32"](
                ((D + 255) // 256, 2, 1),
                (256, 1, 1),
                [part_dw, dst_oln2, dst_oln3, G2, G3, D],
            )
        du2 = u_both[:K2]
        du3 = u_both[K2:]

        # 2. `w_proj2` & `w_proj3` backward into shared `d_gated_both` (`1` batched `bmm` + `1` strided `baddbmm` when `K2 == K3`)
        use_fp32_mm = _can_use_bf16_mm_fp32_out(dev)
        d_gated_both = torch.empty((K_tot, mid), dtype=dt, device=dev)
        w_proj_both_dt = _as_paired_w_proj(w_proj2_dt, w_proj3_dt) if K2 == K3 else None
        if w_proj_both_dt is not None:
            torch.bmm(u_both.view(2, K2, D), w_proj_both_dt, out=d_gated_both.view(2, K2, mid))
        else:
            torch.mm(du2, w_proj2_dt, out=d_gated_both[:K2])
            torch.mm(du3, w_proj3_dt, out=d_gated_both[K2:])
        if K2 == K3:
            d_w_proj2, d_w_proj3 = _accum_wproj_pair_wgrad(
                ctx.w_proj2_param, ctx.w_proj3_param, u_both, gated_both, K2, D, mid, dt, use_fp32_mm, dev
            )
        else:
            d_w_proj2 = _accum_linear_wgrad(ctx.w_proj2_param, du2, gated_both[:K2], use_fp32_mm)
            d_w_proj3 = _accum_linear_wgrad(ctx.w_proj3_param, du3, gated_both[K2:], use_fp32_mm)

        # 3. Single-launch in-place SwiGLU backward across `K2 + K3` rows
        kerns[f"mtp_swiglu_bwd_inplace_{sfx}"]((K_tot, 1, 1), (256, 1, 1), [d_gated_both, gc_both, mid])
        d_gc2 = gc_both[:K2]
        d_gc3 = gc_both[K2:]

        # 4. `[w_gate2; w_cand2]` & `[w_gate3; w_cand3]` wgrad first, then reuse `cat_both` in-place for `d_cat`!
        d_w_gate2, d_w_cand2 = _accum_gc_pair_wgrad(
            ctx.w_gate2_param, ctx.w_cand2_param, d_gc2, cat2_in, mid, 2 * D, dt, use_fp32_mm
        )
        d_w_gate3, d_w_cand3 = _accum_gc_pair_wgrad(
            ctx.w_gate3_param, ctx.w_cand3_param, d_gc3, cat3_in, mid, 3 * D, dt, use_fp32_mm
        )
        if not torch.is_grad_enabled():
            d_cat2_in = cat2_in
            d_cat3_in = cat3_in
            torch.mm(d_gc2, w_gc2_dt, out=d_cat2_in)
            torch.mm(d_gc3, w_gc3_dt, out=d_cat3_in)
        else:
            d_cat2_in = torch.mm(d_gc2, w_gc2_dt)
            d_cat3_in = torch.mm(d_gc3, w_gc3_dt)

        # 5. Joint `(ln_h2, ln_h3)` RMSNorm backward + `+ du` residual + fused last-CTA `part_dw` retirement in 1 launch
        need_dh2 = bool(ctx.needs_input_grad[0])
        need_dh3 = bool(ctx.needs_input_grad[1])
        if need_dh2 and need_dh3:
            dh_both = torch.empty((K_tot, D), dtype=dt, device=dev)
            dh2_out = dh_both[:K2]
            dh3_out = dh_both[K2:]
        else:
            dh2_out = torch.empty_like(h2_c) if need_dh2 else None
            dh3_out = torch.empty_like(h3_c) if need_dh3 else None

        dst_lnh2, d_ln_h2 = _prep_rmsnorm_dw_dst(ctx.ln_h2_param, bool(ctx.needs_input_grad[5]), D, dev)
        dst_lnh3, d_ln_h3 = _prep_rmsnorm_dw_dst(ctx.ln_h3_param, bool(ctx.needs_input_grad[10]), D, dev)
        has_lnh_dw = (dst_lnh2 is not None or dst_lnh3 is not None)

        p_hb = DualHorizonBwdParams()
        p_hb.d_cat2 = int(d_cat2_in.data_ptr())
        p_hb.d_cat3 = int(d_cat3_in.data_ptr())
        p_hb.h2 = int(h2_c.data_ptr())
        p_hb.h3 = int(h3_c.data_ptr())
        p_hb.du_both = int(u_both.data_ptr())
        p_hb.rstd2 = int(rstd_all.data_ptr())
        p_hb.rstd3 = int(rstd_all.data_ptr()) + rstd2_len * 4
        p_hb.ln_h2 = int(ln_h2_c.data_ptr())
        p_hb.ln_h3 = int(ln_h3_c.data_ptr())
        p_hb.dh2_out = int(dh2_out.data_ptr()) if dh2_out is not None else 0
        p_hb.dh3_out = int(dh3_out.data_ptr()) if dh3_out is not None else 0
        p_hb.part_dw_both = int(part_dw.data_ptr())
        p_hb.dw_acc2 = int(dst_lnh2.data_ptr()) if (fuse_dw and dst_lnh2 is not None) else 0
        p_hb.dw_acc3 = int(dst_lnh3.data_ptr()) if (fuse_dw and dst_lnh3 is not None) else 0
        p_hb.retire_cnt = (int(retire_buf.data_ptr()) + 8) if (fuse_dw and has_lnh_dw) else 0
        p_hb.K2 = K2
        p_hb.K3 = K3
        p_hb.G2 = G2
        p_hb.G3 = G3
        p_hb.D = D
        p_hb.rstd_stride2 = rstd_stride2
        p_hb.rstd_stride3 = rstd_stride3
        p_hb.pad0 = 0
        kerns[f"mtp_dual_rmsnorm_h_bwd_{sfx}"]((G2 + G3, 1, 1), (256, 1, 1), [p_hb])

        if (not fuse_dw) and has_lnh_dw:
            kerns["mtp_dual_reduce_part_dw_fp32"](
                ((D + 255) // 256, 2, 1),
                (256, 1, 1),
                [part_dw, dst_lnh2, dst_lnh3, G2, G3, D],
            )

        # Launch async NVLink `all_reduce(mtp_flat_buf)` at the very top of the final microbatch's backward,
        # overlapping 100% of `mtp_flat_buf` (`100.66 MiB` at `1.2B`) with `model.hidden.backward()` (`170-950 ms`).
        if (
            ctx.comm_pack is not None
            and d_ln_h2 is None
            and d_w_gate2 is None
            and d_w_cand2 is None
            and d_w_proj2 is None
            and d_out_ln2 is None
            and d_ln_h3 is None
            and d_w_gate3 is None
            and d_w_cand3 is None
            and d_w_proj3 is None
            and d_out_ln3 is None
        ):
            mtp_flat_buf = ctx.comm_pack[0]
            mtp_works = ctx.comm_pack[1]
            mtp_pg = ctx.comm_pack[2] if len(ctx.comm_pack) >= 3 else None
            if (
                mtp_flat_buf is not None
                and mtp_works is not None
                and len(mtp_works) == 0
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            ):
                mtp_works.append(
                    torch.distributed.all_reduce(
                        mtp_flat_buf,
                        op=torch.distributed.ReduceOp.AVG,
                        group=mtp_pg,
                        async_op=True,
                    )
                )

        if dh3_out is not None and dh3_out.dtype != ctx.orig_h3_dtype:
            dh3_out = dh3_out.to(ctx.orig_h3_dtype)

        need_g_e21 = bool(ctx.needs_input_grad[2] and e2_1_c is not None)
        need_g_e31 = bool(ctx.needs_input_grad[3] and e3_1_c is not None)
        need_g_e32 = bool(ctx.needs_input_grad[4] and e3_2_c is not None)
        de2_1 = torch.empty_like(e2_1_c) if need_g_e21 else None
        de3_1 = torch.empty_like(e3_1_c) if need_g_e31 else None
        de3_2 = torch.empty_like(e3_2_c) if need_g_e32 else None
        n0 = K2 if need_g_e21 else 0
        n1 = K3 if need_g_e31 else 0
        n2 = K3 if need_g_e32 else 0
        if n0 + n1 + n2 > 0:
            p_ub = DualUnweightedBwdParams()
            p_ub.d_cat2 = int(d_cat2_in.data_ptr())
            p_ub.d_cat3 = int(d_cat3_in.data_ptr())
            p_ub.e2_1 = int(e2_1_c.data_ptr()) if need_g_e21 else 0
            p_ub.e3_1 = int(e3_1_c.data_ptr()) if need_g_e31 else 0
            p_ub.e3_2 = int(e3_2_c.data_ptr()) if need_g_e32 else 0
            p_ub.rstd2 = int(rstd_all.data_ptr())
            p_ub.rstd3 = int(rstd_all.data_ptr()) + rstd2_len * 4
            p_ub.de2_1 = int(de2_1.data_ptr()) if de2_1 is not None else 0
            p_ub.de3_1 = int(de3_1.data_ptr()) if de3_1 is not None else 0
            p_ub.de3_2 = int(de3_2.data_ptr()) if de3_2 is not None else 0
            p_ub.n0 = n0
            p_ub.n1 = n1
            p_ub.D = D
            p_ub.rstd_stride2 = rstd_stride2
            p_ub.rstd_stride3 = rstd_stride3
            p_ub.pad0 = 0
            kerns[f"mtp_dual_unweighted_bwd_{ctx.rmsnorm_sfx}"]((n0 + n1 + n2, 1, 1), (256, 1, 1), [p_ub])
            if de2_1 is not None and de2_1.dtype != ctx.orig_e21_dtype:
                de2_1 = de2_1.to(ctx.orig_e21_dtype)
            if de3_1 is not None and de3_1.dtype != ctx.orig_e31_dtype:
                de3_1 = de3_1.to(ctx.orig_e31_dtype)
            if de3_2 is not None and de3_2.dtype != ctx.orig_e32_dtype:
                de3_2 = de3_2.to(ctx.orig_e32_dtype)

        return (
            dh2_out,
            dh3_out,
            de2_1,
            de3_1,
            de3_2,
            d_ln_h2,
            d_w_gate2,
            d_w_cand2,
            d_w_proj2,
            d_out_ln2,
            d_ln_h3,
            d_w_gate3,
            d_w_cand3,
            d_w_proj3,
            d_out_ln3,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def get_horizon_head_bf16_cache(head) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(w_gc_bf16, w_proj_bf16)` lazily allocated and auto-refreshed whenever parameter `_version` changes."""
    wg = head.w_gate.weight
    wc = head.w_cand.weight
    wp = head.w_proj.weight
    if not _is_kern_tensor(wg):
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
    if len(e_toks) not in (1, 2) or not _is_kern_tensor(h_sel) or dt not in (torch.bfloat16, torch.float32):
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


def get_dual_horizon_bf16_caches(
    mtp_mod,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Returns `(w_gc2, w_proj2, w_gc3, w_proj3)` with `(w_proj2, w_proj3)` co-located in one `(2, D, mid)` storage."""
    head2 = mtp_mod.head2
    head3 = mtp_mod.head3
    wg2, wc2, wp2 = head2.w_gate.weight, head2.w_cand.weight, head2.w_proj.weight
    wg3, wc3, wp3 = head3.w_gate.weight, head3.w_cand.weight, head3.w_proj.weight
    if (
        _is_kern_tensor(wp2)
        and wp2.shape == wp3.shape
        and wp2.device == wp3.device
        and not wp2.is_inference()
        and not wp3.is_inference()
    ):
        dual_ver = (
            wg2._version,
            wc2._version,
            wp2._version,
            wg3._version,
            wc3._version,
            wp3._version,
            wg2.data_ptr(),
            wc2.data_ptr(),
            wp2.data_ptr(),
            wg3.data_ptr(),
            wc3.data_ptr(),
            wp3.data_ptr(),
            wp2.device,
        )
        cached_tup = getattr(mtp_mod, "_dual_bf16_tup", None)
        if (
            cached_tup is not None
            and getattr(mtp_mod, "_dual_bf16_ver", None) == dual_ver
            and getattr(head2, "_bf16_ver", None) is not None
            and getattr(head3, "_bf16_ver", None) is not None
            and not cached_tup[0].is_inference()
            and not cached_tup[1].is_inference()
        ):
            return cached_tup
        D, mid = wp2.shape
        wp_both = getattr(mtp_mod, "_w_proj_both_bf16", None)
        if (
            wp_both is None
            or wp_both.is_inference()
            or wp_both.device != wp2.device
            or wp_both.shape != (2, D, mid)
            or getattr(head2, "_w_proj_bf16", None) is None
            or getattr(head3, "_w_proj_bf16", None) is None
            or _as_paired_w_proj(head2._w_proj_bf16, head3._w_proj_bf16) is None
        ):
            with torch.inference_mode(False), torch.no_grad():
                wp_both = torch.empty((2, D, mid), dtype=torch.bfloat16, device=wp2.device)
                wp_both[0].copy_(wp2.detach())
                wp_both[1].copy_(wp3.detach())
                mtp_mod._w_proj_both_bf16 = wp_both
                head2._w_proj_bf16 = wp_both[0]
                head3._w_proj_bf16 = wp_both[1]
                head2._bf16_ver = None
                head3._bf16_ver = None
        w_gc2_c, w_proj2_c = get_horizon_head_bf16_cache(head2)
        w_gc3_c, w_proj3_c = get_horizon_head_bf16_cache(head3)
        res_tup = (w_gc2_c, w_proj2_c, w_gc3_c, w_proj3_c)
        mtp_mod._dual_bf16_tup = res_tup
        mtp_mod._dual_bf16_ver = dual_ver
        return res_tup
    if _is_kern_tensor(wp2) and wp2.shape == wp3.shape and wp2.device == wp3.device:
        # `inference_mode` path: still co-locate `(w_proj2, w_proj3)` so `torch.bmm` runs in inference too
        mid2, in2 = wg2.shape
        mid3, in3 = wg3.shape
        w_gc2 = torch.empty((2 * mid2, in2), dtype=torch.bfloat16, device=wg2.device)
        w_gc2[:mid2].copy_(wg2)
        w_gc2[mid2:].copy_(wc2)
        w_gc3 = torch.empty((2 * mid3, in3), dtype=torch.bfloat16, device=wg3.device)
        w_gc3[:mid3].copy_(wg3)
        w_gc3[mid3:].copy_(wc3)
        wp_both = torch.stack((wp2.to(torch.bfloat16), wp3.to(torch.bfloat16)), dim=0)
        return w_gc2, wp_both[0], w_gc3, wp_both[1]
    w_gc2_c, w_proj2_c = get_horizon_head_bf16_cache(head2)
    w_gc3_c, w_proj3_c = get_horizon_head_bf16_cache(head3)
    return w_gc2_c, w_proj2_c, w_gc3_c, w_proj3_c


def horizon_heads_dual_forward(
    mtp_mod,
    h2_in: torch.Tensor,
    h3_in: torch.Tensor,
    e2_1: torch.Tensor,
    e3_1: torch.Tensor,
    e3_2: torch.Tensor,
    comm_pack: Optional[tuple] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint exact-math `(head2, head3)` forward & backward (`0.0 ULP` vs separate `horizon_head_forward`)."""
    head2 = mtp_mod.head2
    head3 = mtp_mod.head3
    dt = h2_in.dtype
    if (
        not _is_kern_tensor(h2_in)
        or dt not in (torch.bfloat16, torch.float32)
        or h2_in.shape[0] <= 0
        or h3_in.shape[0] <= 0
        or head2.d != head3.d
        or head2.w_gate.weight.shape[0] != head3.w_gate.weight.shape[0]
        or head2.eps != head3.eps
    ):
        return (
            horizon_head_forward(head2, h2_in, e2_1),
            horizon_head_forward(head3, h3_in, e3_1, e3_2),
        )
    if dt == torch.bfloat16:
        w_gc2_c, w_proj2_c, w_gc3_c, w_proj3_c = get_dual_horizon_bf16_caches(mtp_mod)
    else:
        w_gc2_c = w_proj2_c = w_gc3_c = w_proj3_c = None
    return FusedDualMTPHorizonOp.apply(
        h2_in,
        h3_in,
        e2_1,
        e3_1,
        e3_2,
        head2.ln_h,
        head2.w_gate.weight,
        head2.w_cand.weight,
        head2.w_proj.weight,
        head2.out_ln,
        head3.ln_h,
        head3.w_gate.weight,
        head3.w_cand.weight,
        head3.w_proj.weight,
        head3.out_ln,
        w_gc2_c,
        w_proj2_c,
        w_gc3_c,
        w_proj3_c,
        float(head2.eps),
        comm_pack,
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
            torch.zeros((256,), dtype=torch.float32, device=self.device) if _is_kern_dev(self.device) else None
        )
        self._ap_cached: Optional[MTPAdamWParams] = None
        self._ap_ptr_sig: Optional[tuple] = None
        self._bind_optimizer_state()
        if _is_kern_dev(self.device):
            get_dual_horizon_bf16_caches(self.mtp_mod)

    def _bind_optimizer_state(self) -> None:
        self.offs: list[int] = []
        self.ends: list[int] = []
        self.step_tensors: list[torch.Tensor] = []
        step_dev = (
            self.device
            if any(bool(pg.get("fused", False) or pg.get("capturable", False)) for pg in self.mtp_opt.param_groups)
            else torch.device("cpu")
        )
        off = 0
        for p in self.mtp_params:
            nm = p.numel()
            self.offs.append(off)
            self.ends.append(off + nm)
            st = self.mtp_opt.state[p]
            st_step = torch.tensor(float(self.step_count), dtype=torch.float32, device=step_dev)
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
        if _is_kern_dev(self.device):
            get_dual_horizon_bf16_caches(self.mtp_mod)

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
        if _is_kern_dev(self.device):
            self.mtp_mod.head2._bf16_ver = None
            self.mtp_mod.head3._bf16_ver = None
            get_dual_horizon_bf16_caches(self.mtp_mod)

    @torch.no_grad()
    def clip_and_step(
        self,
        lr: float,
        write_clipped_grad: bool = False,
        zero_grad_after_step: bool = False,
    ) -> None:
        lr_f = float(lr)
        for grp in self.mtp_opt.param_groups:
            grp["lr"] = lr_f

        kerns = (
            get_mtp_kernels()
            if (_is_kern_dev(self.device) and len(self.mtp_params) == 10 and _is_kern_tensor(self.mtp_flat_buf))
            else None
        )
        if kerns is None:
            self.sync_to_torch_opt()
            mtp_norm = self.mtp_flat_buf.norm()
            self.mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            self.mtp_opt.step()
            if zero_grad_after_step and not write_clipped_grad:
                self.mtp_flat_buf.zero_()
            self.step_count += 1
            self.mtp_mod._dual_bf16_ver = None
            self.mtp_mod.head2._bf16_ver = None
            self.mtp_mod.head3._bf16_ver = None
            return

        if self.sq_partials is None:
            self.sq_partials = torch.zeros((256,), dtype=torch.float32, device=self.device)

        # Ensure BF16 caches exist & match current parameter versions before in-register update
        h2_gc, h2_proj, h3_gc, h3_proj = get_dual_horizon_bf16_caches(self.mtp_mod)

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

        ptr_sig = (
            int(h2_gc.data_ptr()),
            int(h2_proj.data_ptr()),
            int(h3_gc.data_ptr()),
            int(h3_proj.data_ptr()),
            tuple(int(p.data_ptr()) for p in self.mtp_params),
        )
        ap = self._ap_cached
        if ap is None or self._ap_ptr_sig != ptr_sig:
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
            ap = MTPAdamWParams()
            for idx_p, p in enumerate(self.mtp_params):
                tgt_t = target_by_param_id.get(id(p))
                if tgt_t is not None:
                    assert tgt_t.is_contiguous() and tgt_t.numel() == p.numel()
                    ap.bf16_ptrs[idx_p] = int(tgt_t.data_ptr())
                else:
                    ap.bf16_ptrs[idx_p] = 0
                ap.p_ptrs[idx_p] = int(p.data_ptr())
                ap.offs[idx_p] = int(self.offs[idx_p])
                ap.ends[idx_p] = int(self.ends[idx_p])
            ap.total_numel = int(self.total_numel)
            ap.beta1 = self.beta1
            ap.one_minus_beta1 = 1.0 - self.beta1
            ap.beta2 = self.beta2
            ap.one_minus_beta2 = 1.0 - self.beta2
            ap.eps = self.eps
            self._ap_cached = ap
            self._ap_ptr_sig = ptr_sig

        ap.write_clipped_grad = 1 if write_clipped_grad else 0
        ap.zero_grad = 1 if (zero_grad_after_step and not write_clipped_grad) else 0
        ap.pad0 = 0
        ap.wd_factor = wd_factor
        ap.step_size = step_size
        ap.bc2_sqrt = bc2_sqrt

        grid_x = min(512, max(64, (self.total_numel + 1023) // 1024))
        kerns["mtp_adamw_step_and_cache_kernel"](
            (grid_x, 1, 1),
            (256, 1, 1),
            [self.mtp_flat_buf, self.exp_avg_flat, self.exp_avg_sq_flat, self.sq_partials, ap],
        )


def verify_a7_part3_on_device(hidden: int, device: torch.device) -> None:
    """Fast untimed startup verification on GPU (`< 5 ms`): checks FP32 fwd+bwd parity, dual horizon, & doc_boundaries."""
    if device.type != "cuda":
        return
    kerns = get_mtp_kernels()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        K2 = 24
        K3 = 32
        D = int(hidden)
        mid = max(256, D // 2)
        eps = 1e-6
        g = torch.Generator(device="cpu").manual_seed(2026)

        h2 = torch.randn((K2, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        h3 = torch.randn((K3, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        e2_1 = torch.randn((K2, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        e3_1 = torch.randn((K3, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        e3_2 = torch.randn((K3, D), generator=g, dtype=torch.float32).to(device).requires_grad_(True)

        ln2 = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        wg2 = (torch.randn((mid, 2 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wc2 = (torch.randn((mid, 2 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wp2 = (torch.randn((D, mid), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        oln2 = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)

        ln3 = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
        wg3 = (torch.randn((mid, 3 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wc3 = (torch.randn((mid, 3 * D), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        wp3 = (torch.randn((D, mid), generator=g, dtype=torch.float32) * 0.02).to(device).requires_grad_(True)
        oln3 = torch.randn((D,), generator=g, dtype=torch.float32).to(device).requires_grad_(True)

        dy2 = torch.randn((K2, D), generator=g, dtype=torch.float32).to(device)
        dy3 = torch.randn((K3, D), generator=g, dtype=torch.float32).to(device)

        all_t = (h2, h3, e2_1, e3_1, e3_2, ln2, wg2, wc2, wp2, oln2, ln3, wg3, wc3, wp3, oln3)

        c2_ref = torch.cat([F.rms_norm(h2, (D,), weight=ln2, eps=eps), F.rms_norm(e2_1, (D,), eps=eps)], dim=-1)
        z2_ref = F.rms_norm(h2 + F.linear(F.silu(F.linear(c2_ref, wg2)) * F.linear(c2_ref, wc2), wp2), (D,), weight=oln2, eps=eps)
        c3_ref = torch.cat([F.rms_norm(h3, (D,), weight=ln3, eps=eps), F.rms_norm(e3_1, (D,), eps=eps), F.rms_norm(e3_2, (D,), eps=eps)], dim=-1)
        z3_ref = F.rms_norm(h3 + F.linear(F.silu(F.linear(c3_ref, wg3)) * F.linear(c3_ref, wc3), wp3), (D,), weight=oln3, eps=eps)
        torch.autograd.backward([z2_ref, z3_ref], [dy2, dy3])
        ref_grads = [t.grad.detach().clone() for t in all_t]
        for t in all_t:
            t.grad = None

        z2_s = FusedMTPHorizonOp.apply(h2, e2_1, None, ln2, wg2, wc2, wp2, oln2, None, None, eps)
        z3_s = FusedMTPHorizonOp.apply(h3, e3_1, e3_2, ln3, wg3, wc3, wp3, oln3, None, None, eps)
        torch.autograd.backward([z2_s, z3_s], [dy2, dy3])
        single_grads = [t.grad.detach().clone() for t in all_t]
        for t in all_t:
            t.grad = None

        z2_d, z3_d = FusedDualMTPHorizonOp.apply(
            h2, h3, e2_1, e3_1, e3_2, ln2, wg2, wc2, wp2, oln2, ln3, wg3, wc3, wp3, oln3, None, None, None, None, eps
        )
        torch.autograd.backward([z2_d, z3_d], [dy2, dy3])
        dual_grads = [t.grad.detach() for t in all_t]

        f_err = max(
            float((z2_ref.detach() - z2_s.detach()).abs().max().item()),
            float((z3_ref.detach() - z3_s.detach()).abs().max().item()),
            float((z2_ref.detach() - z2_d.detach()).abs().max().item()),
            float((z3_ref.detach() - z3_d.detach()).abs().max().item()),
        )
        b_err = max(
            max(float((rg - sg).abs().max().item()) for rg, sg in zip(ref_grads, single_grads)),
            max(float((rg - dg).abs().max().item()) for rg, dg in zip(ref_grads, dual_grads)),
        )
        if f_err > 1e-4 or b_err > 1e-4:
            raise RuntimeError(f"A7 Part 3 FP32 startup self-check failed: fwd={f_err:.3e}, bwd={b_err:.3e}")

        # Also verify equal-K (`K2 == K3`) batched `w_proj` `torch.bmm` fastpath in both FP32 and BF16
        for t in all_t:
            t.grad = None
        h3_eq = h3[:K2].detach().clone().requires_grad_(True)
        e3_1_eq = e3_1[:K2].detach().clone().requires_grad_(True)
        e3_2_eq = e3_2[:K2].detach().clone().requires_grad_(True)
        dy3_eq = dy3[:K2].contiguous()
        eq_t = (h2, h3_eq, e2_1, e3_1_eq, e3_2_eq, ln2, wg2, wc2, wp2, oln2, ln3, wg3, wc3, wp3, oln3)
        z2_eq_s = FusedMTPHorizonOp.apply(h2, e2_1, None, ln2, wg2, wc2, wp2, oln2, None, None, eps)
        z3_eq_s = FusedMTPHorizonOp.apply(h3_eq, e3_1_eq, e3_2_eq, ln3, wg3, wc3, wp3, oln3, None, None, eps)
        torch.autograd.backward([z2_eq_s, z3_eq_s], [dy2, dy3_eq])
        eq_s_grads = [t.grad.detach().clone() for t in eq_t]
        for t in eq_t:
            t.grad = None
        z2_eq_d, z3_eq_d = FusedDualMTPHorizonOp.apply(
            h2, h3_eq, e2_1, e3_1_eq, e3_2_eq, ln2, wg2, wc2, wp2, oln2, ln3, wg3, wc3, wp3, oln3, None, None, None, None, eps
        )
        torch.autograd.backward([z2_eq_d, z3_eq_d], [dy2, dy3_eq])
        eq_d_grads = [t.grad.detach() for t in eq_t]
        f_eq = max(
            float((z2_eq_s.detach() - z2_eq_d.detach()).abs().max().item()),
            float((z3_eq_s.detach() - z3_eq_d.detach()).abs().max().item()),
        )
        b_eq = max(float((sg - dg).abs().max().item()) for sg, dg in zip(eq_s_grads, eq_d_grads))
        if f_eq > 1e-4 or b_eq > 1e-4:
            raise RuntimeError(f"A7 Part 3 K2==K3 bmm self-check failed: fwd={f_eq:.3e}, bwd={b_eq:.3e}")

        if kerns is not None:
            ids_test = torch.randint(0, 64, (4, 1536), generator=g, dtype=torch.long).to(device)
            ids_test[0, 17] = 3
            ids_test[1, 0] = 3
            ids_test[1, 1023] = 3
            ids_test[1, 1024] = 3
            ids_test[1, 1535] = 3
            n_loc_t = 3072
            n_tiles_t = 3
            t_starts = torch.empty((2, n_loc_t), dtype=torch.int32, device=device)
            t_cnts = torch.empty((2, n_tiles_t), dtype=torch.int32, device=device)
            cu_all = torch.empty((2, n_loc_t + 1), dtype=torch.int32, device=device)
            meta_gpu = torch.empty((2, 2), dtype=torch.int32, device=device)
            kerns["doc_boundaries_scan_tiles_kernel"](
                (n_tiles_t, 2, 1), (256, 1, 1), [ids_test, t_starts, t_cnts, n_loc_t, 1536, 3, n_tiles_t]
            )
            kerns["doc_boundaries_compact_kernel"](
                (2, 1, 1), (256, 1, 1), [t_starts, t_cnts, cu_all, meta_gpu, n_loc_t, 1536, n_tiles_t]
            )
            meta_cpu = meta_gpu.cpu()
            for m_i in range(2):
                sub = ids_test[m_i * 2 : (m_i + 1) * 2]
                starts = torch.zeros_like(sub, dtype=torch.bool)
                starts[:, 0] = True
                starts[:, 1:] = sub[:, :-1] == 3
                pos = torch.nonzero(starts.reshape(-1), as_tuple=False).squeeze(-1).to(torch.int32)
                cu_ref = torch.cat([pos, torch.tensor([n_loc_t], device=device, dtype=torch.int32)])
                mx_ref = int((cu_ref[1:] - cu_ref[:-1]).max().item())
                nd = int(meta_cpu[m_i, 0].item())
                mx_got = int(meta_cpu[m_i, 1].item())
                if mx_got != mx_ref or not torch.equal(cu_all[m_i, : nd + 1], cu_ref):
                    raise RuntimeError(f"A7 Part 3 doc_boundaries self-check failed on micro {m_i}")

            # Verify `mtp_topk_radix_idx_kernel` across mixed zero/positive + tie-breaking scores
            s2_t = torch.zeros((2, 8191), dtype=torch.float32, device=device)
            s3_t = torch.zeros((2, 8191), dtype=torch.float32, device=device)
            r2_t = torch.rand((2, 8191), generator=g, dtype=torch.float32).to(device)
            r3_t = torch.rand((2, 8190), generator=g, dtype=torch.float32).to(device)
            cats2_t = torch.tensor([0.0, 1.0, 1.4, 2.0], device=device)[
                torch.randint(0, 4, (2, 8191), generator=g).to(device)
            ]
            cats3_t = torch.tensor([0.0, 1.0, 1.4, 2.0], device=device)[
                torch.randint(0, 4, (2, 8190), generator=g).to(device)
            ]
            s2_t.copy_(cats2_t + 1e-4 * r2_t * (cats2_t > 0.0).float())
            s3_t[0, :8190].copy_(cats3_t[0] + 1e-4 * r3_t[0] * (cats3_t[0] > 0.0).float())
            # Row 1 of s3_t: all zeros (tests 100% tie-break & early exit)
            s3_t[1].zero_()
            idx2_t = torch.empty((2, 768), dtype=torch.long, device=device)
            idx3_t = torch.empty((2, 512), dtype=torch.long, device=device)
            tp_t = TopkRadixParams()
            tp_t.score2 = int(s2_t.data_ptr())
            tp_t.score3 = int(s3_t.data_ptr())
            tp_t.idx2 = int(idx2_t.data_ptr())
            tp_t.idx3 = int(idx3_t.data_ptr())
            tp_t.n_micro = 2
            tp_t.stride2 = 8191
            tp_t.stride3 = 8191
            tp_t.S2 = 8191
            tp_t.S3 = 8190
            tp_t.k2 = 768
            tp_t.k3 = 512
            tp_t.do_m2 = 1
            kerns["mtp_topk_radix_idx_kernel"]((4, 1, 1), (512, 1, 1), [tp_t])
            for r_i in range(2):
                if int(idx2_t[r_i].unique().numel()) != 768 or int(idx3_t[r_i].unique().numel()) != 512:
                    raise RuntimeError("A7 Part 3 mtp_topk_radix_idx_kernel duplicate index")
                v2_ref = torch.topk(s2_t[r_i], k=768, largest=True, sorted=True).values
                v2_got = s2_t[r_i].index_select(0, idx2_t[r_i]).sort(descending=True).values
                v3_ref = torch.topk(s3_t[r_i, :8190], k=512, largest=True, sorted=True).values
                v3_got = s3_t[r_i, :8190].index_select(0, idx3_t[r_i]).sort(descending=True).values
                if not torch.equal(v2_ref, v2_got) or not torch.equal(v3_ref, v3_got):
                    raise RuntimeError("A7 Part 3 mtp_topk_radix_idx_kernel value multiset mismatch")
            if not torch.equal(idx3_t[1], torch.arange(512, device=device, dtype=torch.long)):
                raise RuntimeError("A7 Part 3 mtp_topk_radix_idx_kernel lowest-index tie-break mismatch")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
