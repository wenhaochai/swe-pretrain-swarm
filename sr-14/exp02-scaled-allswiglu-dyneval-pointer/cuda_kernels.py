"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Online-Softmax HomoConj+CopyMix CE + Exact Causal Transducer-PPM* (`sr-14/exp01`).

Upgrades over `0e708f9825de/cuda_kernels.py`:
  1. Exact Causal In-Window 64-gram Transducer-PPM* Suffix Matcher (`compute_causal_transducer_ppm`):
       - NVRTC 2-kernel pipeline (`ppm_build_prev_kernel` + 132-SM data-parallel `ppm_match_suffix_kernel`)
         using 16 KiB static SMEM (`head[4096]`), canonical (`escaped -> raw`, `cat -n gutter -> \\n`) 2-gram
         hash chains, up to 64-token exact backward suffix verification, and RFC-8259 escape projection.
       - Strictly causal (`a + s + 1 <= p` for every candidate read -> `max_diff == 0.0` under future perturbation).
       - Outputs pairwise-distinct `cand_ids[N, 6]` (`int32`) and `cand_feats[N, 16]` (`float32`), with a
         bit-identical CPU implementation for local verification.
  2. Fused Sparse Candidate Copy-Logit Mixing inside `dense_ce_online_bf16_inplace_kernel`:
       - Applies signed contextual `cand_delta[row, 6]` directly to `smem[cid]` inside on-chip 64 KiB SRAM
         before the vector-max online-softmax reduction, and writes exact `grad_cand_delta[row, 6]` in the
         same pass with zero extra HBM round-trips.
"""
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
PPM_NUM_CANDS = 6
PPM_NUM_FEATS = 16
_CE_KERNEL_CACHE = {}
_PPM_KERNEL_CACHE = {}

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
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_delta,
    float* __restrict__ grad_cand_delta,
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
        if (HAS_CAND && threadIdx.x < 6) {
            grad_cand_delta[row * 6 + threadIdx.x] = 0.0f;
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

    extern __shared__ __nv_bfloat16 smem[];

    float m = -1e30f;
    float d = 0.0f;

    if constexpr (HAS_CAND != 0) {
        // Stage A: 128-bit HBM -> SMEM load
        #pragma unroll 8
        for (int i = 0; i < NUM_LOADS; i++) {
            int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
            if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                U4BF16 u = *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
                if (idx < SMEM_ELEMS) {
                    *reinterpret_cast<U4BF16*>(&smem[idx]) = u;
                }
            }
        }
        __syncthreads();
        // Stage B: Apply pairwise-distinct contextual candidate copy logits in on-chip SMEM
        if (threadIdx.x < 6) {
            int cid = cand_ids[row * 6 + threadIdx.x];
            if (cid >= 0 && cid < VOCAB_SIZE) {
                float delta = cand_delta[row * 6 + threadIdx.x];
                if (cid < SMEM_ELEMS) {
                    float z_upd = __bfloat162float(smem[cid]) + delta;
                    smem[cid] = __float2bfloat16_rn(z_upd);
                } else {
                    float z_upd = __bfloat162float(row_ptr[cid]) + delta;
                    row_ptr[cid] = __float2bfloat16_rn(z_upd);
                }
            }
        }
        __syncthreads();
        // Stage C: 128-bit SMEM vector-max online-softmax reduction
        #pragma unroll 8
        for (int i = 0; i < NUM_LOADS; i++) {
            int idx = i * STRIDE + threadIdx.x * VEC_WIDTH;
            if (i < NUM_FULL_LOADS || idx < VOCAB_SIZE) {
                U4BF16 u = (idx < SMEM_ELEMS)
                    ? *reinterpret_cast<const U4BF16*>(&smem[idx])
                    : *reinterpret_cast<const U4BF16*>(&row_ptr[idx]);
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
    } else {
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
    }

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

    if constexpr (HAS_CAND != 0) {
        if (threadIdx.x < 6) {
            int cid = cand_ids[row * 6 + threadIdx.x];
            float gd = 0.0f;
            if (cid >= 0 && cid < VOCAB_SIZE) {
                float zk = (cid < SMEM_ELEMS) ? __bfloat162float(smem[cid]) : __bfloat162float(row_ptr[cid]);
                gd = scale * __expf(zk - lse)
                   - ((cid == tgt_i) ? tgt_sub : 0.0f)
                   - ((cid == conj_i) ? conj_sub : 0.0f);
            }
            grad_cand_delta[row * 6 + threadIdx.x] = gd;
        }
    }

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

_CAUSAL_PPM_CUDA_SOURCE = r"""
#define int64_t long long

extern "C" __global__ void ppm_build_prev_kernel(
    const int64_t* __restrict__ ids_flat,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ canon_lut,
    const unsigned char* __restrict__ is_gutter_lut,
    const int* __restrict__ gutter_nl_lut,
    int* __restrict__ c_buf,
    int* __restrict__ prev_step,
    int* __restrict__ prev_pos,
    int* __restrict__ doc_start_buf,
    int vocab_size
) {
    __shared__ int head[4096];
    const int seg = blockIdx.x;
    const int a = cu_seqlens[seg];
    const int b = cu_seqlens[seg + 1];
    const int L = b - a;
    if (L <= 0) return;

    for (int i = threadIdx.x; i < 4096; i += 32) {
        head[i] = -1;
    }
    for (int t = threadIdx.x; t < L; t += 32) {
        int64_t raw = ids_flat[a + t];
        int c = (raw >= 0 && raw < vocab_size) ? canon_lut[raw] : 0;
        int p_step = t - 1;
        if (t >= 1) {
            int64_t raw_m1 = ids_flat[a + t - 1];
            if (raw_m1 >= 0 && raw_m1 < vocab_size && is_gutter_lut[raw_m1] != 0 && raw >= 0 && raw < vocab_size) {
                int g_nl = gutter_nl_lut[raw];
                if (g_nl >= 0) {
                    c = g_nl;
                    p_step = t - 2;
                }
            }
        }
        c_buf[a + t] = c;
        prev_step[a + t] = p_step;
        doc_start_buf[a + t] = a;
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        prev_pos[a] = -1;
    }
    for (int t = 1; t < L; t++) {
        int p_step = prev_step[a + t];
        if (p_step >= 0) {
            unsigned int cm1 = (unsigned int)c_buf[a + p_step];
            unsigned int c0  = (unsigned int)c_buf[a + t];
            unsigned int h = (cm1 * 2654435761u) ^ (c0 * 2246822519u);
            int bucket = (int)((h >> 20) & 4095u);
            if ((bucket & 31) == (int)threadIdx.x) {
                prev_pos[a + t] = head[bucket];
                head[bucket] = t;
            }
        } else if (threadIdx.x == 0) {
            prev_pos[a + t] = -1;
        }
    }
}

extern "C" __global__ void ppm_match_suffix_kernel(
    const int64_t* __restrict__ ids_flat,
    const int* __restrict__ c_buf,
    const int* __restrict__ prev_step,
    const int* __restrict__ prev_pos,
    const int* __restrict__ doc_start_buf,
    const int* __restrict__ esc_lut,
    int* __restrict__ cand_ids,
    float* __restrict__ cand_feats,
    int N,
    int vocab_size
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;

    int* out_ids = cand_ids + p * 6;
    float* out_f = cand_feats + p * 16;
    #pragma unroll
    for (int k = 0; k < 6; k++) out_ids[k] = -1;
    #pragma unroll
    for (int f = 0; f < 16; f++) out_f[f] = 0.0f;

    const int a = doc_start_buf[p];
    const int t = p - a;
    if (t < 1) return;
    const int q_prev = prev_step[p];
    if (q_prev < 0) return;

    const int cm1 = c_buf[a + q_prev];
    const int c0  = c_buf[p];

    int b0_len = 0, b0_dist = 0, b0_cnt = 0, b0_raw = -1, b0_can = -1;
    int b1_len = 0, b1_dist = 0, b1_cnt = 0, b1_raw = -1, b1_can = -1;
    int c_other = -1, n_distinct = 0;

    int s = prev_pos[p];
    int probes = 0;
    int hops = 0;
    while (s >= 1 && probes < 24 && hops < 64) {
        hops++;
        int next_s = prev_pos[a + s];
        // Strictly causal: s <= t - 1 => a + s + 1 <= p. Skip `s` if it was an absorbed gutter prefix.
        if (prev_step[a + s + 1] == s - 1) {
            s = next_s;
            continue;
        }
        int s_prev = prev_step[a + s];
        if (s_prev >= 0 && c_buf[a + s] == c0 && c_buf[a + s_prev] == cm1) {
            probes++;
            int us = prev_step[a + s_prev];
            int uq = prev_step[a + q_prev];
            int len = 2;
            while (len < 64 && us >= 0 && uq >= 0 && c_buf[a + us] == c_buf[a + uq]) {
                len++;
                us = prev_step[a + us];
                uq = prev_step[a + uq];
            }
            // Strictly causal: if s + 2 <= t (`a + s + 2 <= p`) and `s + 2` contracted gutter `s + 1`,
            // emit the contracted `canon(\n + indent)` continuation directly!
            int r_tok, c_tok;
            if (s + 2 <= t && prev_step[a + s + 2] == s) {
                c_tok = c_buf[a + s + 2];
                r_tok = c_tok;
            } else {
                r_tok = (int)ids_flat[a + s + 1];
                c_tok = c_buf[a + s + 1];
            }
            int dist = t - s;

            if (c_tok != b0_can && c_tok != b1_can && c_tok != c_other) {
                n_distinct++;
                c_other = c_tok;
            }

            if (c_tok == b0_can) {
                b0_cnt++;
                if (len > b0_len) {
                    b0_len = len;
                    b0_dist = dist;
                    b0_raw = r_tok;
                }
            } else if (c_tok == b1_can) {
                b1_cnt++;
                if (len > b1_len) {
                    b1_len = len;
                    b1_dist = dist;
                    b1_raw = r_tok;
                }
                if (b1_len > b0_len) {
                    int tl = b0_len, td = b0_dist, tc = b0_cnt, tr = b0_raw, tcan = b0_can;
                    b0_len = b1_len; b0_dist = b1_dist; b0_cnt = b1_cnt; b0_raw = b1_raw; b0_can = b1_can;
                    b1_len = tl; b1_dist = td; b1_cnt = tc; b1_raw = tr; b1_can = tcan;
                }
            } else if (len > b0_len) {
                b1_len = b0_len; b1_dist = b0_dist; b1_cnt = b0_cnt; b1_raw = b0_raw; b1_can = b0_can;
                b0_len = len; b0_dist = dist; b0_cnt = 1; b0_raw = r_tok; b0_can = c_tok;
            } else if (len > b1_len) {
                b1_len = len; b1_dist = dist; b1_cnt = 1; b1_raw = r_tok; b1_can = c_tok;
            }
        }
        s = next_s;
    }

    constexpr float INV_LOG65 = 0.23955521f; // 1.0f / log1pf(64.0f)
    if (b0_len >= 2 && b0_raw >= 0 && b0_raw < vocab_size) {
        int er0 = esc_lut[b0_raw];
        int ec0 = (b0_can >= 0 && b0_can < vocab_size) ? esc_lut[b0_can] : -1;
        int e0 = (er0 >= 0) ? er0 : ec0;
        out_ids[0] = b0_raw;
        if (b0_can != b0_raw) {
            out_ids[1] = b0_can;
        }
        if (e0 >= 0 && e0 != out_ids[0] && e0 != out_ids[1]) {
            out_ids[2] = e0;
        }
        out_f[0] = 1.0f;
        out_f[1] = log1pf((float)b0_len) * INV_LOG65;
        out_f[2] = (b0_len >= 8) ? 1.0f : 0.0f;
        out_f[3] = (b0_len >= 16) ? 1.0f : 0.0f;
        out_f[4] = 1.0f / (1.0f + 0.25f * log1pf((float)b0_dist));
        out_f[5] = 0.5f * log1pf((float)b0_cnt);
        out_f[6] = (b0_raw != b0_can) ? 1.0f : 0.0f;
        out_f[7] = (n_distinct <= 1) ? 1.0f : (1.0f / (float)n_distinct); // PPM* determinism score
    }

    if (b1_len >= 2 && b1_raw >= 0 && b1_raw < vocab_size) {
        int er1 = esc_lut[b1_raw];
        int ec1 = (b1_can >= 0 && b1_can < vocab_size) ? esc_lut[b1_can] : -1;
        int e1 = (er1 >= 0) ? er1 : ec1;
        int c3 = b1_raw;
        if (c3 != out_ids[0] && c3 != out_ids[1] && c3 != out_ids[2]) {
            out_ids[3] = c3;
        }
        if (b1_can != out_ids[0] && b1_can != out_ids[1] && b1_can != out_ids[2] && b1_can != out_ids[3]) {
            out_ids[4] = b1_can;
        }
        if (e1 >= 0 && e1 != out_ids[0] && e1 != out_ids[1] && e1 != out_ids[2] && e1 != out_ids[3] && e1 != out_ids[4]) {
            out_ids[5] = e1;
        }
        out_f[8]  = 1.0f;
        out_f[9]  = log1pf((float)b1_len) * INV_LOG65;
        out_f[10] = (b1_len >= 8) ? 1.0f : 0.0f;
        out_f[11] = (b1_len >= 16) ? 1.0f : 0.0f;
        out_f[12] = 1.0f / (1.0f + 0.25f * log1pf((float)b1_dist));
        out_f[13] = 0.5f * log1pf((float)b1_cnt);
        out_f[14] = (b1_raw != b1_can) ? 1.0f : 0.0f;
        out_f[15] = (b1_dist < b0_dist) ? 1.0f : 0.0f; // edit-shadow recency conflict flag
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


def get_ppm_kernels():
    """Compiles and caches the NVRTC Causal Transducer-PPM* Suffix Matcher kernels."""
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _PPM_KERNEL_CACHE:
        return _PPM_KERNEL_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability()
        inc_dirs = _ensure_cuda_include_dirs()
        cc = "90" if major >= 9 else f"{major}0"
        k_build = torch.cuda._compile_kernel(
            _CAUSAL_PPM_CUDA_SOURCE,
            "ppm_build_prev_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        k_match = torch.cuda._compile_kernel(
            _CAUSAL_PPM_CUDA_SOURCE,
            "ppm_match_suffix_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _PPM_KERNEL_CACHE[dev_idx] = (k_build, k_match)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] NVRTC PPM kernel compile fallback: {exc}", flush=True)
        _PPM_KERNEL_CACHE[dev_idx] = None
    return _PPM_KERNEL_CACHE[dev_idx]


def _causal_ppm_cpu(
    ids_np: np.ndarray,
    cu_np: np.ndarray,
    canon_np: np.ndarray,
    esc_np: np.ndarray,
    is_gutter_np: np.ndarray,
    gutter_nl_np: np.ndarray,
    vocab_size: int,
):
    """Exact bit-matched CPU reference for `ppm_build_prev_kernel` + `ppm_match_suffix_kernel`."""
    N = int(ids_np.shape[0])
    cand_ids = np.full((N, 6), -1, dtype=np.int32)
    cand_feats = np.zeros((N, 16), dtype=np.float32)
    if N == 0:
        return cand_ids, cand_feats

    inv_log65 = np.float32(0.23955521)
    n_segs = len(cu_np) - 1
    esc_list = esc_np.tolist()
    is_gut_list = is_gutter_np.tolist()
    gut_nl_list = gutter_nl_np.tolist()
    for seg in range(n_segs):
        a = int(cu_np[seg])
        b = int(cu_np[seg + 1])
        L = b - a
        if L <= 1:
            continue
        raw_seg = ids_np[a:b]
        valid_r = (raw_seg >= 0) & (raw_seg < vocab_size)
        c_seg = np.where(valid_r, canon_np[np.clip(raw_seg, 0, vocab_size - 1)], 0).astype(np.int32)
        r_list = raw_seg.tolist()
        c_list = c_seg.tolist()
        prev_step = [t - 1 for t in range(L)]
        for t in range(1, L):
            rm1 = r_list[t - 1]
            rt = r_list[t]
            if 0 <= rm1 < vocab_size and is_gut_list[rm1] != 0 and 0 <= rt < vocab_size:
                g_nl = gut_nl_list[rt]
                if g_nl >= 0:
                    c_list[t] = g_nl
                    prev_step[t] = t - 2

        head = [-1] * 4096
        prev = [-1] * L
        for t in range(1, L):
            q_prev = prev_step[t]
            if q_prev < 0:
                prev[t] = -1
                continue
            cm1 = c_list[q_prev]
            c0 = c_list[t]
            h = ((cm1 & 0xFFFFFFFF) * 2654435761) ^ ((c0 & 0xFFFFFFFF) * 2246822519)
            bkt = ((h & 0xFFFFFFFF) >> 20) & 4095
            s = head[bkt]
            prev[t] = s
            head[bkt] = t

            b0_len = 0
            b0_dist = 0
            b0_cnt = 0
            b0_raw = -1
            b0_can = -1
            b1_len = 0
            b1_dist = 0
            b1_cnt = 0
            b1_raw = -1
            b1_can = -1
            c_other = -1
            n_distinct = 0

            probes = 0
            hops = 0
            while s >= 1 and probes < 24 and hops < 64:
                hops += 1
                next_s = prev[s]
                if prev_step[s + 1] == s - 1:
                    s = next_s
                    continue
                s_prev = prev_step[s]
                if s_prev >= 0 and c_list[s] == c0 and c_list[s_prev] == cm1:
                    probes += 1
                    us = prev_step[s_prev]
                    uq = prev_step[q_prev]
                    ln = 2
                    while ln < 64 and us >= 0 and uq >= 0 and c_list[us] == c_list[uq]:
                        ln += 1
                        us = prev_step[us]
                        uq = prev_step[uq]
                    if s + 2 <= t and prev_step[s + 2] == s:
                        c_tok = int(c_list[s + 2])
                        r_tok = c_tok
                    else:
                        r_tok = int(r_list[s + 1])
                        c_tok = int(c_list[s + 1])
                    dist_ts = t - s
                    if c_tok != b0_can and c_tok != b1_can and c_tok != c_other:
                        n_distinct += 1
                        c_other = c_tok
                    if c_tok == b0_can:
                        b0_cnt += 1
                        if ln > b0_len:
                            b0_len = ln
                            b0_dist = dist_ts
                            b0_raw = r_tok
                    elif c_tok == b1_can:
                        b1_cnt += 1
                        if ln > b1_len:
                            b1_len = ln
                            b1_dist = dist_ts
                            b1_raw = r_tok
                        if b1_len > b0_len:
                            b0_len, b1_len = b1_len, b0_len
                            b0_dist, b1_dist = b1_dist, b0_dist
                            b0_cnt, b1_cnt = b1_cnt, b0_cnt
                            b0_raw, b1_raw = b1_raw, b0_raw
                            b0_can, b1_can = b1_can, b0_can
                    elif ln > b0_len:
                        b1_len, b1_dist, b1_cnt, b1_raw, b1_can = b0_len, b0_dist, b0_cnt, b0_raw, b0_can
                        b0_len, b0_dist, b0_cnt, b0_raw, b0_can = ln, dist_ts, 1, r_tok, c_tok
                    elif ln > b1_len:
                        b1_len, b1_dist, b1_cnt, b1_raw, b1_can = ln, dist_ts, 1, r_tok, c_tok
                s = next_s

            p = a + t
            if b0_len >= 2 and 0 <= b0_raw < vocab_size:
                er0 = esc_list[b0_raw]
                ec0 = esc_list[b0_can] if (0 <= b0_can < vocab_size) else -1
                e0 = er0 if er0 >= 0 else ec0
                o0 = b0_raw
                o1 = b0_can if b0_can != o0 else -1
                o2 = e0 if (e0 >= 0 and e0 != o0 and e0 != o1) else -1
                cand_ids[p, 0] = o0
                cand_ids[p, 1] = o1
                cand_ids[p, 2] = o2
                cand_feats[p, 0] = 1.0
                cand_feats[p, 1] = math.log1p(b0_len) * float(inv_log65)
                cand_feats[p, 2] = 1.0 if b0_len >= 8 else 0.0
                cand_feats[p, 3] = 1.0 if b0_len >= 16 else 0.0
                cand_feats[p, 4] = 1.0 / (1.0 + 0.25 * math.log1p(b0_dist))
                cand_feats[p, 5] = 0.5 * math.log1p(b0_cnt)
                cand_feats[p, 6] = 1.0 if b0_raw != b0_can else 0.0
                cand_feats[p, 7] = 1.0 if n_distinct <= 1 else (1.0 / float(n_distinct))
                if b1_len >= 2 and 0 <= b1_raw < vocab_size:
                    er1 = esc_list[b1_raw]
                    ec1 = esc_list[b1_can] if (0 <= b1_can < vocab_size) else -1
                    e1 = er1 if er1 >= 0 else ec1
                    o3 = b1_raw if (b1_raw != o0 and b1_raw != o1 and b1_raw != o2) else -1
                    o4 = b1_can if (b1_can != o0 and b1_can != o1 and b1_can != o2 and b1_can != o3) else -1
                    o5 = e1 if (e1 >= 0 and e1 != o0 and e1 != o1 and e1 != o2 and e1 != o3 and e1 != o4) else -1
                    cand_ids[p, 3] = o3
                    cand_ids[p, 4] = o4
                    cand_ids[p, 5] = o5
                    cand_feats[p, 8] = 1.0
                    cand_feats[p, 9] = math.log1p(b1_len) * float(inv_log65)
                    cand_feats[p, 10] = 1.0 if b1_len >= 8 else 0.0
                    cand_feats[p, 11] = 1.0 if b1_len >= 16 else 0.0
                    cand_feats[p, 12] = 1.0 / (1.0 + 0.25 * math.log1p(b1_dist))
                    cand_feats[p, 13] = 0.5 * math.log1p(b1_cnt)
                    cand_feats[p, 14] = 1.0 if b1_raw != b1_can else 0.0
                    cand_feats[p, 15] = 1.0 if b1_dist < b0_dist else 0.0
    return cand_ids, cand_feats


@torch.no_grad()
def compute_causal_transducer_ppm(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    canon_lut: torch.Tensor,
    esc_lut: torch.Tensor,
    is_gutter_lut: torch.Tensor,
    gutter_nl_lut: torch.Tensor,
    vocab_size: int,
):
    """Computes strictly causal `(cand_ids [N, 6] int32, cand_feats [N, 16] float32)` for flattened segments."""
    N = int(ids_flat.numel())
    dev = ids_flat.device
    if N == 0:
        return (
            torch.empty((0, 6), dtype=torch.int32, device=dev),
            torch.empty((0, 16), dtype=torch.float32, device=dev),
        )
    if ids_flat.is_cuda:
        kerns = get_ppm_kernels()
        if kerns is not None:
            k_build, k_match = kerns
            ids_c = ids_flat.contiguous()
            cu_c = cu_seqlens.to(dtype=torch.int32).contiguous()
            can_c = canon_lut.to(device=dev, dtype=torch.int32).contiguous()
            esc_c = esc_lut.to(device=dev, dtype=torch.int32).contiguous()
            gut_c = is_gutter_lut.to(device=dev, dtype=torch.uint8).contiguous()
            gnl_c = gutter_nl_lut.to(device=dev, dtype=torch.int32).contiguous()
            n_segs = int(cu_c.numel()) - 1
            c_buf = torch.empty((N,), dtype=torch.int32, device=dev)
            prev_step = torch.empty((N,), dtype=torch.int32, device=dev)
            prev_pos = torch.empty((N,), dtype=torch.int32, device=dev)
            doc_start = torch.empty((N,), dtype=torch.int32, device=dev)
            cand_ids = torch.empty((N, 6), dtype=torch.int32, device=dev)
            cand_feats = torch.empty((N, 16), dtype=torch.float32, device=dev)
            if n_segs > 0:
                k_build(
                    (n_segs, 1, 1),
                    (32, 1, 1),
                    (ids_c, cu_c, can_c, gut_c, gnl_c, c_buf, prev_step, prev_pos, doc_start, int(vocab_size)),
                )
                n_blocks = (N + 255) // 256
                k_match(
                    (n_blocks, 1, 1),
                    (256, 1, 1),
                    (ids_c, c_buf, prev_step, prev_pos, doc_start, esc_c, cand_ids, cand_feats, int(N), int(vocab_size)),
                )
            else:
                cand_ids.fill_(-1)
                cand_feats.zero_()
            return cand_ids, cand_feats

    ids_np = ids_flat.detach().cpu().numpy().astype(np.int64, copy=False)
    cu_np = cu_seqlens.detach().cpu().numpy().astype(np.int32, copy=False)
    can_np = canon_lut.detach().cpu().numpy().astype(np.int32, copy=False)
    esc_np = esc_lut.detach().cpu().numpy().astype(np.int32, copy=False)
    gut_np = is_gutter_lut.detach().cpu().numpy().astype(np.uint8, copy=False)
    gnl_np = gutter_nl_lut.detach().cpu().numpy().astype(np.int32, copy=False)
    ci_np, cf_np = _causal_ppm_cpu(ids_np, cu_np, can_np, esc_np, gut_np, gnl_np, int(vocab_size))
    return torch.from_numpy(ci_np).to(dev), torch.from_numpy(cf_np).to(dev)


def get_dense_bf16_ce_kernel(vocab_size: int, has_cand: bool = False):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 HomoConj+CopyMix CE kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8 or vocab_size % CE_VEC_WIDTH != 0:
        return None
    dev_idx = torch.cuda.current_device()
    hc_flag = 1 if has_cand else 0
    key = (dev_idx, vocab_size, hc_flag)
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
        if smem_elems > 49152:
            min_blocks = 1
        elif major >= 9 and smem_elems <= 32768:
            min_blocks = 3
        else:
            min_blocks = 2
        decls = (
            f"constexpr int VOCAB_SIZE = {vocab_size};\n"
            f"constexpr int BLOCK_SIZE = {CE_BLOCK_SIZE};\n"
            f"constexpr int SMEM_ELEMS = {smem_elems};\n"
            f"constexpr int MIN_BLOCKS = {min_blocks};\n"
            f"constexpr int HAS_CAND = {hc_flag};\n"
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
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM HomoConj+CopyMix CE."""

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
        self.dummy_cand_ids = torch.empty((1,), dtype=torch.int32, device=device)
        self.dummy_cand_f = torch.empty((1,), dtype=torch.float32, device=device)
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj+CopyMix CE."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        cand_ids=None, cand_delta=None,
    ):
        V, D = W_bf16.shape
        N = h.shape[0]
        has_cand = (cand_ids is not None) and (cand_delta is not None)
        kern_info = get_dense_bf16_ce_kernel(V, has_cand=has_cand) if (h.is_cuda and h.dtype == torch.bfloat16) else None

        if w_work is not None:
            w_work.wait()
        inv_w = 1.0 / w_mean.clamp(min=min_denom)
        ws.inv_n_buf.copy_(inv_w)
        b_conj_val = float(beta_conj) if (conj_tgt is not None and float(beta_conj) > 0.0) else 0.0
        ws.beta_conj_buf.fill_(b_conj_val)

        chunk = ws.chunk
        gh = torch.empty_like(h)
        grad_cd = torch.empty_like(cand_delta, dtype=torch.float32) if has_cand else None
        if compute_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
            ws.gW_fp32.zero_()
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        a_nll = torch.zeros((), device=h.device, dtype=torch.float32)

        cids_c = cand_ids.contiguous() if has_cand else None
        cdel_c = cand_delta.float().contiguous() if has_cand else None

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
                        cids_c[i:i + m] if has_cand else ws.dummy_cand_ids,
                        cdel_c[i:i + m] if has_cand else ws.dummy_cand_f,
                        grad_cd[i:i + m] if has_cand else ws.dummy_cand_f,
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
                if has_cand:
                    ci_sl = cids_c[i:i + m].long()
                    cd_sl = cdel_c[i:i + m]
                    vmask = (ci_sl >= 0) & (ci_sl < V)
                    ci_safe = ci_sl.clamp(min=0, max=V - 1)
                    lf.scatter_add_(1, ci_safe, torch.where(vmask, cd_sl, torch.zeros_like(cd_sl)))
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
                if has_cand:
                    g_gat = g_f.gather(1, ci_safe)
                    grad_cd[i:i + m] = torch.where(vmask, g_gat, torch.zeros_like(g_gat))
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
        ctx.has_cand = has_cand
        ctx.cd_dtype = cand_delta.dtype if has_cand else torch.float32
        if has_cand:
            ctx.save_for_backward(gh, grad_cd)
        else:
            ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        if ctx.has_cand:
            gh, grad_cd = ctx.saved_tensors
            gcd_out = (grad_cd * go.float()).to(ctx.cd_dtype)
        else:
            (gh,) = ctx.saved_tensors
            gcd_out = None
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            None, gcd_out,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 HomoConj+CopyMix CE."""
    if get_dense_bf16_ce_kernel(vocab, has_cand=True) is None:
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

    # Build pairwise-distinct candidate IDs [N, 6]
    base_c = torch.randint(0, vocab // 6, (N, 6), generator=gen, device=device, dtype=torch.int32)
    cand_ids = base_c * 6 + torch.arange(6, device=device, dtype=torch.int32).view(1, 6)
    cand_ids[::5, 2:] = -1
    cand_delta_init = (torch.randn((N, 6), generator=gen, device=device, dtype=torch.float32) * 2.0)

    for use_cand in (False, True):
        for beta_conj in (0.0, 0.10):
            h1 = h.detach().clone().requires_grad_(True)
            cd1 = cand_delta_init.detach().clone().requires_grad_(True) if use_cand else None
            stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
            loss1 = FusedDenseBF16CE.apply(
                h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
                conj if beta_conj > 0.0 else None, beta_conj, True,
                cand_ids if use_cand else None, cd1,
            )
            loss1.backward()

            h2 = h.detach().float().clone().requires_grad_(True)
            W2 = W.detach().float().clone().requires_grad_(True)
            cd2 = cand_delta_init.detach().clone().requires_grad_(True) if use_cand else None
            logits2 = (h2 @ W2.t()).to(torch.bfloat16).float()
            if use_cand:
                vmask = (cand_ids >= 0) & (cand_ids < vocab)
                ci_safe = cand_ids.long().clamp(min=0, max=vocab - 1)
                logits2 = logits2.scatter_add(1, ci_safe, torch.where(vmask, cd2, torch.zeros_like(cd2)))
                logits2 = logits2.to(torch.bfloat16).float()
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
            if use_cand:
                gcd_rel = float((cd1.grad - cd2.grad).norm() / cd2.grad.norm().clamp(min=1e-8))
                if gcd_rel >= 2e-2:
                    return False
            if not (l_err < 2e-2 and a_err < 3e-1 and gh_rel < 3e-2 and gw_rel < 3e-2):
                return False
    return True
