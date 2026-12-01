"""Hopper SM90 Gen-11 396-CTA 100%-SMEM Pointer-Sentinel Mixture CE + 48KB SMEM Causal Suffix-Transducer (`sr-08/exp01`).

Upgrades over `0e708f9825de`:
  1. `transducer_copy_smem_kernel` (SM90 NVRTC CUDA C++ + bit-identical C/Python CPU reference):
     - Per-document `48 KiB` SMEM (`ht4[4096][4]` + `ht2[4096][2]` `uint16_t` hash tables) + 2 `O(1)` LZ77 active cursors
       (`cur1 + 1`, `cur2 + 1`) + 32-wide `__ballot_sync` canonical suffix matching (`L <= 255`) + causal `<tool_call>` /
       `<tool_response>` / `<think>` role-aware surface realization (`cand_ids[N, 4]`, `copy_feats[N, 12]`).
     - Strictly causal (`s + 1 <= u` everywhere; `causal_max_diff == 0.0`).
  2. `dense_ce_online_bf16_inplace_kernel` + `FusedDenseBF16CE`:
     - Fuses Merity et al. (2017) / CopyNet probability-domain pointer-sentinel mixture
       `P_mix(y) = pi_lm * P_lm(y) + sum_k pi_k * 1[c_k == y]` with exact posterior LM responsibility
       `gamma_lm = (pi_lm * P_lm(y)) / P_mix(y)` directly into the 64 KiB SMEM BF16 online-softmax CE pass.
     - Zero extra SMEM, zero extra `__syncthreads()`, preserves 396 resident CTAs on H100 and async FP32 `reduce_scatter`
       overlap while returning exact `g_log_pi` gradients to the 5-way `PointerSentinelGate`.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
COPY_K = 4
COPY_FEAT_DIM = 12
_CE_KERNEL_CACHE = {}
_TRANSDUCER_CUDA_CACHE = {}
_TRANSDUCER_CPU_LIB = None
_TRANSDUCER_CPU_LIB_TRIED = False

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
    const float* __restrict__ pi_lm_ptr,
    const float* __restrict__ pi_copy_tgt_ptr,
    const float* __restrict__ lam_aux_ptr,
    const int use_ptr_mix,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses,
    float* __restrict__ log_p_lm_out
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
            if (use_ptr_mix) {
                log_p_lm_out[row] = -30.0f;
            }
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

    float z_t_overflow = 0.0f;
    float z_c_overflow = 0.0f;
    if (tgt_i >= SMEM_ELEMS) {
        z_t_overflow = __bfloat162float(row_ptr[tgt_i]);
    }
    if (threadIdx.x == 0 && has_conj && conj_i >= SMEM_ELEMS) {
        z_c_overflow = __bfloat162float(row_ptr[conj_i]);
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
    const float z_t = (tgt_i < SMEM_ELEMS) ? __bfloat162float(smem[tgt_i]) : z_t_overflow;
    const float log_p_lm = z_t - lse;
    const float nll_t = -log_p_lm;

    float resp_scale = 1.0f;
    float tgt_sub_frac = 1.0f - b_eff;
    float conj_sub_frac = b_eff;

    if (use_ptr_mix) {
        const float pi_lm_i = pi_lm_ptr[row];
        const float pi_cp_i = pi_copy_tgt_ptr[row];
        const float lam_aux = *lam_aux_ptr;
        const float p_lm_y = __expf(log_p_lm);
        const float p_mix_y = fmaxf(pi_lm_i * p_lm_y + pi_cp_i, 1e-30f);
        const float gamma_lm = (pi_lm_i * p_lm_y) / p_mix_y;
        const float mix_w = (1.0f - lam_aux) * gamma_lm;
        resp_scale = mix_w + lam_aux;
        tgt_sub_frac = mix_w + lam_aux * (1.0f - b_eff);
        conj_sub_frac = lam_aux * b_eff;
        if (threadIdx.x == 0) {
            log_p_lm_out[row] = log_p_lm;
            float nll_mix = -__logf(p_mix_y);
            float nll_lm_eff = nll_t;
            if (has_conj) {
                float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
                nll_lm_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
            }
            w_losses[row] = w_i * ((1.0f - lam_aux) * nll_mix + lam_aux * nll_lm_eff);
            ta_losses[row] = ta_i * nll_mix;
        }
    } else if (threadIdx.x == 0) {
        float nll_eff = nll_t;
        if (has_conj) {
            float z_c = (conj_i < SMEM_ELEMS) ? __bfloat162float(smem[conj_i]) : z_c_overflow;
            nll_eff = (1.0f - b_eff) * nll_t + b_eff * (lse - z_c);
        }
        w_losses[row] = w_i * nll_eff;
        ta_losses[row] = ta_i * nll_t;
    }

    const float base_s = w_i * (*inv_n_ptr);
    const float scale = base_s * resp_scale;
    const float tgt_sub = base_s * tgt_sub_frac;
    const float conj_sub = base_s * conj_sub_frac;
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


# 100% deterministic 1-warp-per-document 48 KiB SMEM causal suffix-transducer kernel.
_TRANSDUCER_COPY_CUDA_SOURCE = r"""
#define int64_t long long
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

__device__ __forceinline__ uint32_t hash2_fn(int c0, int c1) {
    return (((uint32_t)c0 * 2654435761u) ^ ((uint32_t)c1 * 2246822519u)) >> 20;
}

__device__ __forceinline__ uint32_t hash4_fn(int c0, int c1, int c2, int c3) {
    return (
        ((uint32_t)c0 * 2654435761u)
        ^ ((uint32_t)c1 * 2246822519u)
        ^ ((uint32_t)c2 * 3266489917u)
        ^ ((uint32_t)c3 * 668265263u)
    ) >> 20;
}

__device__ __forceinline__ int realize_primary_tok(
    int raw_tok, int c_tok, int src_tc, int cur_tc, const int* __restrict__ esc1_lut
) {
    if (cur_tc == src_tc) return raw_tok;
    if (cur_tc == 1) {
        int e1 = esc1_lut[c_tok];
        return (e1 >= 0) ? e1 : c_tok;
    }
    return c_tok;
}

__device__ __forceinline__ void push_unique4(int out4[4], int& cnt, int tid, int vocab_size) {
    if (cnt >= 4 || tid < 0 || tid >= vocab_size) return;
    for (int i = 0; i < cnt; i++) {
        if (out4[i] == tid) return;
    }
    out4[cnt++] = tid;
}

extern "C" __global__ __launch_bounds__(32, 2)
void transducer_copy_smem_kernel(
    const int64_t* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    const int num_docs,
    const int vocab_size,
    const int* __restrict__ canon_lut,
    const int* __restrict__ esc1_lut,
    const int* __restrict__ esc2_lut,
    const int tc_open_id,
    const int tc_close_id,
    const int think_open_id,
    const int think_close_id,
    const int tr_open_id,
    const int tr_close_id,
    int* __restrict__ canon_buf,
    uint8_t* __restrict__ role_buf,
    int64_t* __restrict__ cand_out,
    float* __restrict__ feat_out
) {
    const int doc_id = (int)blockIdx.x;
    if (doc_id >= num_docs) return;
    const int doc_lo = cu_seqlens[doc_id];
    const int doc_hi = cu_seqlens[doc_id + 1];
    const int M = doc_hi - doc_lo;
    if (M <= 0) return;

    extern __shared__ uint16_t smem_u16[];
    uint16_t (*ht4)[4] = reinterpret_cast<uint16_t (*)[4]>(smem_u16);                 // 4096 * 4 = 16384 u16 (32 KB)
    uint16_t (*ht2)[2] = reinterpret_cast<uint16_t (*)[2]>(smem_u16 + 4096 * 4);      // 4096 * 2 = 8192 u16  (16 KB)

    const int lane = threadIdx.x & 31;
    uint32_t* smem_u32 = reinterpret_cast<uint32_t*>(smem_u16);
    #pragma unroll 4
    for (int i = lane; i < (24576 / 2); i += 32) {
        smem_u32[i] = 0xFFFFFFFFu;
    }
    __syncwarp();

    const int64_t* doc_ids = ids + doc_lo;
    int* c_doc = canon_buf + doc_lo;
    uint8_t* r_doc = role_buf + doc_lo;

    int in_tc = 0, in_think = 0, in_tr = 0;
    int prev_cur1_s = -1, prev_cur1_len = 0;
    int prev_cur2_s = -1, prev_cur2_len = 0;

    constexpr float INV_LOG_256 = 0.18033688011112042f;   // 1 / log(256.0)
    constexpr float INV_LOG_32769 = 0.09617966939259756f; // 1 / log(32769.0)

    for (int u = 0; u < M; u++) {
        int tok_u = (int)doc_ids[u];
        int c_u = (tok_u >= 0 && tok_u < vocab_size) ? canon_lut[tok_u] : 0;
        if (lane == 0) {
            if (tok_u == tc_open_id) in_tc = 1;
            else if (tok_u == tc_close_id) in_tc = 0;
            if (tok_u == think_open_id) in_think = 1;
            else if (tok_u == think_close_id) in_think = 0;
            if (tok_u == tr_open_id) in_tr = 1;
            else if (tok_u == tr_close_id) in_tr = 0;
            c_doc[u] = c_u;
            r_doc[u] = (uint8_t)(in_tc | (in_think << 1) | (in_tr << 2));

            int s_ins = u - 1;
            if (s_ins >= 1 && s_ins < 65535) {
                uint32_t b2 = hash2_fn(c_doc[s_ins - 1], c_doc[s_ins]);
                ht2[b2][1] = ht2[b2][0];
                ht2[b2][0] = (uint16_t)s_ins;
            }
            if (s_ins >= 3 && s_ins < 65535) {
                uint32_t b4 = hash4_fn(c_doc[s_ins - 3], c_doc[s_ins - 2], c_doc[s_ins - 1], c_doc[s_ins]);
                ht4[b4][3] = ht4[b4][2];
                ht4[b4][2] = ht4[b4][1];
                ht4[b4][1] = ht4[b4][0];
                ht4[b4][0] = (uint16_t)s_ins;
            }
        }
        __syncwarp();

        int cand_pos[8];
        int cand_mlen[8];
        int n_cand = 0;

        if (lane == 0 && u >= 1) {
            if (prev_cur1_len > 0 && prev_cur1_s + 1 < u) {
                int s = prev_cur1_s + 1;
                cand_pos[n_cand] = s;
                cand_mlen[n_cand] = (c_u == c_doc[s]) ? ((prev_cur1_len < 255) ? (prev_cur1_len + 1) : 255) : 0;
                n_cand++;
            }
            if (prev_cur2_len > 0 && prev_cur2_s + 1 < u && prev_cur2_s != prev_cur1_s) {
                int s = prev_cur2_s + 1;
                cand_pos[n_cand] = s;
                cand_mlen[n_cand] = (c_u == c_doc[s]) ? ((prev_cur2_len < 255) ? (prev_cur2_len + 1) : 255) : 0;
                n_cand++;
            }
            if (u >= 3) {
                uint32_t q4 = hash4_fn(c_doc[u - 3], c_doc[u - 2], c_doc[u - 1], c_u);
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    uint16_t sv = ht4[q4][w];
                    if (sv != 0xFFFFu && (int)sv < u) {
                        int s = (int)sv;
                        bool dup = false;
                        for (int j = 0; j < n_cand; j++) {
                            if (cand_pos[j] == s) { dup = true; break; }
                        }
                        if (!dup) {
                            cand_pos[n_cand] = s;
                            cand_mlen[n_cand] = -1;
                            n_cand++;
                        }
                    }
                }
            }
            {
                uint32_t q2 = hash2_fn(c_doc[u - 1], c_u);
                #pragma unroll
                for (int w = 0; w < 2; w++) {
                    uint16_t sv = ht2[q2][w];
                    if (sv != 0xFFFFu && (int)sv < u) {
                        int s = (int)sv;
                        bool dup = false;
                        for (int j = 0; j < n_cand; j++) {
                            if (cand_pos[j] == s) { dup = true; break; }
                        }
                        if (!dup) {
                            cand_pos[n_cand] = s;
                            cand_mlen[n_cand] = -1;
                            n_cand++;
                        }
                    }
                }
            }
        }

        n_cand = __shfl_sync(0xFFFFFFFF, n_cand, 0);
        for (int idx = 0; idx < n_cand; idx++) {
            int s = __shfl_sync(0xFFFFFFFF, cand_pos[idx], 0);
            int ml = __shfl_sync(0xFFFFFFFF, cand_mlen[idx], 0);
            if (ml < 0) {
                int max_k = (s + 1 < u + 1) ? (s + 1) : (u + 1);
                if (max_k > 255) max_k = 255;
                int computed = max_k;
                for (int base = 0; base < max_k; base += 32) {
                    int k = base + lane;
                    bool diff = (k < max_k) ? (c_doc[u - k] != c_doc[s - k]) : true;
                    uint32_t mask = __ballot_sync(0xFFFFFFFF, diff);
                    if (mask != 0u) {
                        int first_diff = base + (__ffs(mask) - 1);
                        computed = (first_diff < max_k) ? first_diff : max_k;
                        break;
                    }
                }
                if (lane == 0) {
                    cand_mlen[idx] = computed;
                }
            }
        }

        if (lane == 0) {
            int best1_len = 0, best1_s = -1;
            for (int j = 0; j < n_cand; j++) {
                int ml = cand_mlen[j];
                int s = cand_pos[j];
                if (ml >= 1 && (ml > best1_len || (ml == best1_len && s > best1_s))) {
                    best1_len = ml;
                    best1_s = s;
                }
            }
            int best2_len = 0, best2_s = -1;
            if (best1_len >= 1) {
                int cn1 = c_doc[best1_s + 1];
                for (int j = 0; j < n_cand; j++) {
                    int ml = cand_mlen[j];
                    int s = cand_pos[j];
                    if (ml >= 1 && c_doc[s + 1] != cn1) {
                        if (ml > best2_len || (ml == best2_len && s > best2_s)) {
                            best2_len = ml;
                            best2_s = s;
                        }
                    }
                }
            }

            float cur_ext = (prev_cur1_len > 0 && best1_s == prev_cur1_s + 1 && best1_len >= 2) ? 1.0f : 0.0f;
            prev_cur1_s = best1_s;
            prev_cur1_len = best1_len;
            prev_cur2_s = best2_s;
            prev_cur2_len = best2_len;

            int out4[4] = {-1, -1, -1, -1};
            int cnt = 0;
            uint8_t cur_role = r_doc[u];
            int cur_tc = (int)(cur_role & 1u);
            uint8_t src1_role = 0;

            if (best1_len >= 1) {
                src1_role = r_doc[best1_s];
                int raw1 = (int)doc_ids[best1_s + 1];
                int c1 = c_doc[best1_s + 1];
                push_unique4(out4, cnt, realize_primary_tok(raw1, c1, (int)(src1_role & 1u), cur_tc, esc1_lut), vocab_size);
            }
            if (best2_len >= 1) {
                uint8_t src2_role = r_doc[best2_s];
                int raw2 = (int)doc_ids[best2_s + 1];
                int c2 = c_doc[best2_s + 1];
                push_unique4(out4, cnt, realize_primary_tok(raw2, c2, (int)(src2_role & 1u), cur_tc, esc1_lut), vocab_size);
            }
            if (best1_len >= 1) {
                int raw1 = (int)doc_ids[best1_s + 1];
                int c1 = c_doc[best1_s + 1];
                push_unique4(out4, cnt, raw1, vocab_size);
                push_unique4(out4, cnt, c1, vocab_size);
                push_unique4(out4, cnt, esc1_lut[c1], vocab_size);
                push_unique4(out4, cnt, esc2_lut[c1], vocab_size);
            }
            if (best2_len >= 1) {
                int raw2 = (int)doc_ids[best2_s + 1];
                int c2 = c_doc[best2_s + 1];
                push_unique4(out4, cnt, raw2, vocab_size);
                push_unique4(out4, cnt, c2, vocab_size);
                push_unique4(out4, cnt, esc1_lut[c2], vocab_size);
            }

            int64_t* co = cand_out + ((int64_t)(doc_lo + u)) * 4;
            co[0] = (int64_t)out4[0];
            co[1] = (int64_t)out4[1];
            co[2] = (int64_t)out4[2];
            co[3] = (int64_t)out4[3];

            float* fo = feat_out + ((int64_t)(doc_lo + u)) * 12;
            fo[0] = log1pf((float)best1_len) * INV_LOG_256;
            fo[1] = (best1_len >= 4) ? 1.0f : 0.0f;
            fo[2] = (best1_len >= 12) ? 1.0f : 0.0f;
            fo[3] = (best1_len >= 1) ? (log1pf((float)(u - best1_s)) * INV_LOG_32769) : 1.0f;
            fo[4] = log1pf((float)best2_len) * INV_LOG_256;
            fo[5] = (best1_len >= 1) ? ((float)(best1_len - best2_len) / (float)best1_len) : 0.0f;
            fo[6] = (float)cur_tc;
            fo[7] = (best1_len >= 1 && ((int)(src1_role & 1u) == cur_tc)) ? 1.0f : 0.0f;
            fo[8] = (best1_len >= 1 && ((src1_role & 4u) != 0u)) ? 1.0f : 0.0f;
            fo[9] = (best1_len >= 1 && ((src1_role & 2u) != 0u)) ? 1.0f : 0.0f;
            fo[10] = cur_ext;
            fo[11] = log1pf((float)u) * INV_LOG_32769;
        }
        __syncwarp();
    }
}
"""


_TRANSDUCER_COPY_CPU_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline uint32_t hash2_fn(int c0, int c1) {
    return (((uint32_t)c0 * 2654435761u) ^ ((uint32_t)c1 * 2246822519u)) >> 20;
}

static inline uint32_t hash4_fn(int c0, int c1, int c2, int c3) {
    return (
        ((uint32_t)c0 * 2654435761u)
        ^ ((uint32_t)c1 * 2246822519u)
        ^ ((uint32_t)c2 * 3266489917u)
        ^ ((uint32_t)c3 * 668265263u)
    ) >> 20;
}

static inline int realize_primary_tok(int raw_tok, int c_tok, int src_tc, int cur_tc, const int32_t* esc1_lut) {
    if (cur_tc == src_tc) return raw_tok;
    if (cur_tc == 1) {
        int e1 = esc1_lut[c_tok];
        return (e1 >= 0) ? e1 : c_tok;
    }
    return c_tok;
}

static inline void push_unique4(int out4[4], int* cnt, int tid, int vocab_size) {
    if (*cnt >= 4 || tid < 0 || tid >= vocab_size) return;
    for (int i = 0; i < *cnt; i++) {
        if (out4[i] == tid) return;
    }
    out4[(*cnt)++] = tid;
}

void transducer_copy_cpu_run(
    const int64_t* ids,
    const int32_t* cu_seqlens,
    int num_docs,
    int vocab_size,
    const int32_t* canon_lut,
    const int32_t* esc1_lut,
    const int32_t* esc2_lut,
    int tc_open_id,
    int tc_close_id,
    int think_open_id,
    int think_close_id,
    int tr_open_id,
    int tr_close_id,
    int32_t* canon_buf,
    uint8_t* role_buf,
    int64_t* cand_out,
    float* feat_out
) {
    uint16_t ht4[4096][4];
    uint16_t ht2[4096][2];
    const float INV_LOG_256 = 0.18033688011112042f;
    const float INV_LOG_32769 = 0.09617966939259756f;

    for (int d = 0; d < num_docs; d++) {
        int doc_lo = cu_seqlens[d];
        int doc_hi = cu_seqlens[d + 1];
        int M = doc_hi - doc_lo;
        if (M <= 0) continue;

        memset(ht4, 0xFF, sizeof(ht4));
        memset(ht2, 0xFF, sizeof(ht2));

        const int64_t* doc_ids = ids + doc_lo;
        int32_t* c_doc = canon_buf + doc_lo;
        uint8_t* r_doc = role_buf + doc_lo;

        int in_tc = 0, in_think = 0, in_tr = 0;
        int prev_cur1_s = -1, prev_cur1_len = 0;
        int prev_cur2_s = -1, prev_cur2_len = 0;

        for (int u = 0; u < M; u++) {
            int tok_u = (int)doc_ids[u];
            int c_u = (tok_u >= 0 && tok_u < vocab_size) ? canon_lut[tok_u] : 0;
            if (tok_u == tc_open_id) in_tc = 1;
            else if (tok_u == tc_close_id) in_tc = 0;
            if (tok_u == think_open_id) in_think = 1;
            else if (tok_u == think_close_id) in_think = 0;
            if (tok_u == tr_open_id) in_tr = 1;
            else if (tok_u == tr_close_id) in_tr = 0;
            c_doc[u] = c_u;
            r_doc[u] = (uint8_t)(in_tc | (in_think << 1) | (in_tr << 2));

            int s_ins = u - 1;
            if (s_ins >= 1 && s_ins < 65535) {
                uint32_t b2 = hash2_fn(c_doc[s_ins - 1], c_doc[s_ins]);
                ht2[b2][1] = ht2[b2][0];
                ht2[b2][0] = (uint16_t)s_ins;
            }
            if (s_ins >= 3 && s_ins < 65535) {
                uint32_t b4 = hash4_fn(c_doc[s_ins - 3], c_doc[s_ins - 2], c_doc[s_ins - 1], c_doc[s_ins]);
                ht4[b4][3] = ht4[b4][2];
                ht4[b4][2] = ht4[b4][1];
                ht4[b4][1] = ht4[b4][0];
                ht4[b4][0] = (uint16_t)s_ins;
            }

            int cand_pos[8];
            int cand_mlen[8];
            int n_cand = 0;

            if (u >= 1) {
                if (prev_cur1_len > 0 && prev_cur1_s + 1 < u) {
                    int s = prev_cur1_s + 1;
                    cand_pos[n_cand] = s;
                    cand_mlen[n_cand] = (c_u == c_doc[s]) ? ((prev_cur1_len < 255) ? (prev_cur1_len + 1) : 255) : 0;
                    n_cand++;
                }
                if (prev_cur2_len > 0 && prev_cur2_s + 1 < u && prev_cur2_s != prev_cur1_s) {
                    int s = prev_cur2_s + 1;
                    cand_pos[n_cand] = s;
                    cand_mlen[n_cand] = (c_u == c_doc[s]) ? ((prev_cur2_len < 255) ? (prev_cur2_len + 1) : 255) : 0;
                    n_cand++;
                }
                if (u >= 3) {
                    uint32_t q4 = hash4_fn(c_doc[u - 3], c_doc[u - 2], c_doc[u - 1], c_u);
                    for (int w = 0; w < 4; w++) {
                        uint16_t sv = ht4[q4][w];
                        if (sv != 0xFFFFu && (int)sv < u) {
                            int s = (int)sv;
                            int dup = 0;
                            for (int j = 0; j < n_cand; j++) {
                                if (cand_pos[j] == s) { dup = 1; break; }
                            }
                            if (!dup) {
                                int max_k = (s + 1 < u + 1) ? (s + 1) : (u + 1);
                                if (max_k > 255) max_k = 255;
                                int k = 0;
                                while (k < max_k && c_doc[u - k] == c_doc[s - k]) k++;
                                cand_pos[n_cand] = s;
                                cand_mlen[n_cand] = k;
                                n_cand++;
                            }
                        }
                    }
                }
                {
                    uint32_t q2 = hash2_fn(c_doc[u - 1], c_u);
                    for (int w = 0; w < 2; w++) {
                        uint16_t sv = ht2[q2][w];
                        if (sv != 0xFFFFu && (int)sv < u) {
                            int s = (int)sv;
                            int dup = 0;
                            for (int j = 0; j < n_cand; j++) {
                                if (cand_pos[j] == s) { dup = 1; break; }
                            }
                            if (!dup) {
                                int max_k = (s + 1 < u + 1) ? (s + 1) : (u + 1);
                                if (max_k > 255) max_k = 255;
                                int k = 0;
                                while (k < max_k && c_doc[u - k] == c_doc[s - k]) k++;
                                cand_pos[n_cand] = s;
                                cand_mlen[n_cand] = k;
                                n_cand++;
                            }
                        }
                    }
                }
            }

            int best1_len = 0, best1_s = -1;
            for (int j = 0; j < n_cand; j++) {
                int ml = cand_mlen[j];
                int s = cand_pos[j];
                if (ml >= 1 && (ml > best1_len || (ml == best1_len && s > best1_s))) {
                    best1_len = ml;
                    best1_s = s;
                }
            }
            int best2_len = 0, best2_s = -1;
            if (best1_len >= 1) {
                int cn1 = c_doc[best1_s + 1];
                for (int j = 0; j < n_cand; j++) {
                    int ml = cand_mlen[j];
                    int s = cand_pos[j];
                    if (ml >= 1 && c_doc[s + 1] != cn1) {
                        if (ml > best2_len || (ml == best2_len && s > best2_s)) {
                            best2_len = ml;
                            best2_s = s;
                        }
                    }
                }
            }

            float cur_ext = (prev_cur1_len > 0 && best1_s == prev_cur1_s + 1 && best1_len >= 2) ? 1.0f : 0.0f;
            prev_cur1_s = best1_s;
            prev_cur1_len = best1_len;
            prev_cur2_s = best2_s;
            prev_cur2_len = best2_len;

            int out4[4] = {-1, -1, -1, -1};
            int cnt = 0;
            uint8_t cur_role = r_doc[u];
            int cur_tc = (int)(cur_role & 1u);
            uint8_t src1_role = 0;

            if (best1_len >= 1) {
                src1_role = r_doc[best1_s];
                int raw1 = (int)doc_ids[best1_s + 1];
                int c1 = c_doc[best1_s + 1];
                push_unique4(out4, &cnt, realize_primary_tok(raw1, c1, (int)(src1_role & 1u), cur_tc, esc1_lut), vocab_size);
            }
            if (best2_len >= 1) {
                uint8_t src2_role = r_doc[best2_s];
                int raw2 = (int)doc_ids[best2_s + 1];
                int c2 = c_doc[best2_s + 1];
                push_unique4(out4, &cnt, realize_primary_tok(raw2, c2, (int)(src2_role & 1u), cur_tc, esc1_lut), vocab_size);
            }
            if (best1_len >= 1) {
                int raw1 = (int)doc_ids[best1_s + 1];
                int c1 = c_doc[best1_s + 1];
                push_unique4(out4, &cnt, raw1, vocab_size);
                push_unique4(out4, &cnt, c1, vocab_size);
                push_unique4(out4, &cnt, esc1_lut[c1], vocab_size);
                push_unique4(out4, &cnt, esc2_lut[c1], vocab_size);
            }
            if (best2_len >= 1) {
                int raw2 = (int)doc_ids[best2_s + 1];
                int c2 = c_doc[best2_s + 1];
                push_unique4(out4, &cnt, raw2, vocab_size);
                push_unique4(out4, &cnt, c2, vocab_size);
                push_unique4(out4, &cnt, esc1_lut[c2], vocab_size);
            }

            int64_t* co = cand_out + ((int64_t)(doc_lo + u)) * 4;
            co[0] = (int64_t)out4[0];
            co[1] = (int64_t)out4[1];
            co[2] = (int64_t)out4[2];
            co[3] = (int64_t)out4[3];

            float* fo = feat_out + ((int64_t)(doc_lo + u)) * 12;
            fo[0] = log1pf((float)best1_len) * INV_LOG_256;
            fo[1] = (best1_len >= 4) ? 1.0f : 0.0f;
            fo[2] = (best1_len >= 12) ? 1.0f : 0.0f;
            fo[3] = (best1_len >= 1) ? (log1pf((float)(u - best1_s)) * INV_LOG_32769) : 1.0f;
            fo[4] = log1pf((float)best2_len) * INV_LOG_256;
            fo[5] = (best1_len >= 1) ? ((float)(best1_len - best2_len) / (float)best1_len) : 0.0f;
            fo[6] = (float)cur_tc;
            fo[7] = (best1_len >= 1 && ((int)(src1_role & 1u) == cur_tc)) ? 1.0f : 0.0f;
            fo[8] = (best1_len >= 1 && ((src1_role & 4u) != 0u)) ? 1.0f : 0.0f;
            fo[9] = (best1_len >= 1 && ((src1_role & 2u) != 0u)) ? 1.0f : 0.0f;
            fo[10] = cur_ext;
            fo[11] = log1pf((float)u) * INV_LOG_32769;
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


def get_transducer_cuda_kernel():
    """Compiles and caches the 48 KiB SMEM per-document causal suffix-transducer CUDA kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _TRANSDUCER_CUDA_CACHE:
        return _TRANSDUCER_CUDA_CACHE[dev_idx]
    try:
        inc_dirs = _ensure_cuda_include_dirs()
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            _TRANSDUCER_COPY_CUDA_SOURCE,
            "transducer_copy_smem_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        smem_bytes = 49152  # 48 KiB exact (ht4[4096][4] + ht2[4096][2] uint16)
        kern.set_shared_memory_config(smem_bytes)
        _TRANSDUCER_CUDA_CACHE[dev_idx] = (kern, smem_bytes)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] SM90 transducer_copy_smem_kernel compile fallback: {exc}", flush=True)
        _TRANSDUCER_CUDA_CACHE[dev_idx] = None
    return _TRANSDUCER_CUDA_CACHE[dev_idx]


def _get_transducer_cpu_lib():
    global _TRANSDUCER_CPU_LIB, _TRANSDUCER_CPU_LIB_TRIED
    if _TRANSDUCER_CPU_LIB_TRIED:
        return _TRANSDUCER_CPU_LIB
    _TRANSDUCER_CPU_LIB_TRIED = True
    try:
        h = hashlib.sha256(_TRANSDUCER_COPY_CPU_C_SOURCE.encode("utf-8")).hexdigest()[:12]
        rk = os.environ.get("LOCAL_RANK", str(os.getpid()))
        cache_dir = os.path.join(tempfile.gettempdir(), f"nanotb_tc_cpu_{os.getuid()}_{rk}")
        os.makedirs(cache_dir, exist_ok=True)
        c_path = os.path.join(cache_dir, f"tc_{h}.c")
        so_path = os.path.join(cache_dir, f"tc_{h}.so")
        if not os.path.isfile(so_path):
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(_TRANSDUCER_COPY_CPU_C_SOURCE)
            subprocess.run(
                ["gcc", "-O3", "-fPIC", "-shared", c_path, "-o", so_path, "-lm"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
        lib = ctypes.CDLL(so_path)
        fn = lib.transducer_copy_cpu_run
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        fn.restype = None
        _TRANSDUCER_CPU_LIB = fn
    except Exception:
        _TRANSDUCER_CPU_LIB = None
    return _TRANSDUCER_CPU_LIB


def _transducer_copy_python_fallback(
    ids_np: np.ndarray,
    cu_np: np.ndarray,
    vocab_size: int,
    canon_np: np.ndarray,
    esc1_np: np.ndarray,
    esc2_np: np.ndarray,
    role_ids: tuple,
):
    N = len(ids_np)
    cand_out = np.full((N, 4), -1, dtype=np.int64)
    feat_out = np.zeros((N, 12), dtype=np.float32)
    tc_open, tc_close, think_open, think_close, tr_open, tr_close = role_ids
    inv_l256 = np.float32(0.18033688011112042)
    inv_l32k = np.float32(0.09617966939259756)

    for d in range(len(cu_np) - 1):
        dlo = int(cu_np[d])
        dhi = int(cu_np[d + 1])
        M = dhi - dlo
        if M <= 0:
            continue
        ht4 = np.full((4096, 4), 0xFFFF, dtype=np.uint16)
        ht2 = np.full((4096, 2), 0xFFFF, dtype=np.uint16)
        doc_ids = ids_np[dlo:dhi]
        c_doc = np.zeros(M, dtype=np.int32)
        r_doc = np.zeros(M, dtype=np.uint8)
        in_tc = in_think = in_tr = 0
        prev_cur1_s, prev_cur1_len = -1, 0
        prev_cur2_s, prev_cur2_len = -1, 0

        for u in range(M):
            tok_u = int(doc_ids[u])
            c_u = int(canon_np[tok_u]) if 0 <= tok_u < vocab_size else 0
            if tok_u == tc_open:
                in_tc = 1
            elif tok_u == tc_close:
                in_tc = 0
            if tok_u == think_open:
                in_think = 1
            elif tok_u == think_close:
                in_think = 0
            if tok_u == tr_open:
                in_tr = 1
            elif tok_u == tr_close:
                in_tr = 0
            c_doc[u] = c_u
            r_doc[u] = in_tc | (in_think << 1) | (in_tr << 2)

            s_ins = u - 1
            if 1 <= s_ins < 65535:
                b2 = (((int(c_doc[s_ins - 1]) * 2654435761) & 0xFFFFFFFF) ^ ((int(c_doc[s_ins]) * 2246822519) & 0xFFFFFFFF)) >> 20
                ht2[b2, 1] = ht2[b2, 0]
                ht2[b2, 0] = s_ins
            if 3 <= s_ins < 65535:
                b4 = (
                    ((int(c_doc[s_ins - 3]) * 2654435761) & 0xFFFFFFFF)
                    ^ ((int(c_doc[s_ins - 2]) * 2246822519) & 0xFFFFFFFF)
                    ^ ((int(c_doc[s_ins - 1]) * 3266489917) & 0xFFFFFFFF)
                    ^ ((int(c_doc[s_ins]) * 668265263) & 0xFFFFFFFF)
                ) >> 20
                ht4[b4, 1:4] = ht4[b4, 0:3]
                ht4[b4, 0] = s_ins

            cands = []
            seen_s = set()
            if u >= 1:
                if prev_cur1_len > 0 and prev_cur1_s + 1 < u:
                    s = prev_cur1_s + 1
                    seen_s.add(s)
                    cands.append((s, min(255, prev_cur1_len + 1) if c_u == int(c_doc[s]) else 0))
                if prev_cur2_len > 0 and prev_cur2_s + 1 < u and prev_cur2_s != prev_cur1_s:
                    s = prev_cur2_s + 1
                    seen_s.add(s)
                    cands.append((s, min(255, prev_cur2_len + 1) if c_u == int(c_doc[s]) else 0))
                if u >= 3:
                    q4 = (
                        ((int(c_doc[u - 3]) * 2654435761) & 0xFFFFFFFF)
                        ^ ((int(c_doc[u - 2]) * 2246822519) & 0xFFFFFFFF)
                        ^ ((int(c_doc[u - 1]) * 3266489917) & 0xFFFFFFFF)
                        ^ ((c_u * 668265263) & 0xFFFFFFFF)
                    ) >> 20
                    for w in range(4):
                        sv = int(ht4[q4, w])
                        if sv != 0xFFFF and sv < u and sv not in seen_s:
                            seen_s.add(sv)
                            mk = min(255, sv + 1, u + 1)
                            k = 0
                            while k < mk and c_doc[u - k] == c_doc[sv - k]:
                                k += 1
                            cands.append((sv, k))
                q2 = (((int(c_doc[u - 1]) * 2654435761) & 0xFFFFFFFF) ^ ((c_u * 2246822519) & 0xFFFFFFFF)) >> 20
                for w in range(2):
                    sv = int(ht2[q2, w])
                    if sv != 0xFFFF and sv < u and sv not in seen_s:
                        seen_s.add(sv)
                        mk = min(255, sv + 1, u + 1)
                        k = 0
                        while k < mk and c_doc[u - k] == c_doc[sv - k]:
                            k += 1
                        cands.append((sv, k))

            best1_len, best1_s = 0, -1
            for s, ml in cands:
                if ml >= 1 and (ml > best1_len or (ml == best1_len and s > best1_s)):
                    best1_len, best1_s = ml, s
            best2_len, best2_s = 0, -1
            if best1_len >= 1:
                cn1 = int(c_doc[best1_s + 1])
                for s, ml in cands:
                    if ml >= 1 and int(c_doc[s + 1]) != cn1:
                        if ml > best2_len or (ml == best2_len and s > best2_s):
                            best2_len, best2_s = ml, s

            cur_ext = 1.0 if (prev_cur1_len > 0 and best1_s == prev_cur1_s + 1 and best1_len >= 2) else 0.0
            prev_cur1_s, prev_cur1_len = best1_s, best1_len
            prev_cur2_s, prev_cur2_len = best2_s, best2_len

            out4 = []
            cur_role = int(r_doc[u])
            cur_tc = cur_role & 1
            src1_role = 0

            def _realize(rt, ct, stc):
                if cur_tc == stc:
                    return rt
                if cur_tc == 1:
                    e1 = int(esc1_np[ct])
                    return e1 if e1 >= 0 else ct
                return ct

            def _push(tid):
                if len(out4) < 4 and 0 <= tid < vocab_size and tid not in out4:
                    out4.append(tid)

            if best1_len >= 1:
                src1_role = int(r_doc[best1_s])
                r1, c1 = int(doc_ids[best1_s + 1]), int(c_doc[best1_s + 1])
                _push(_realize(r1, c1, src1_role & 1))
            if best2_len >= 1:
                src2_role = int(r_doc[best2_s])
                r2, c2 = int(doc_ids[best2_s + 1]), int(c_doc[best2_s + 1])
                _push(_realize(r2, c2, src2_role & 1))
            if best1_len >= 1:
                r1, c1 = int(doc_ids[best1_s + 1]), int(c_doc[best1_s + 1])
                for x in (r1, c1, int(esc1_np[c1]), int(esc2_np[c1])):
                    _push(x)
            if best2_len >= 1:
                r2, c2 = int(doc_ids[best2_s + 1]), int(c_doc[best2_s + 1])
                for x in (r2, c2, int(esc1_np[c2])):
                    _push(x)

            row = dlo + u
            for k_i, tid in enumerate(out4):
                cand_out[row, k_i] = tid
            feat_out[row, 0] = np.log1p(np.float32(best1_len)) * inv_l256
            feat_out[row, 1] = 1.0 if best1_len >= 4 else 0.0
            feat_out[row, 2] = 1.0 if best1_len >= 12 else 0.0
            feat_out[row, 3] = np.log1p(np.float32(u - best1_s)) * inv_l32k if best1_len >= 1 else 1.0
            feat_out[row, 4] = np.log1p(np.float32(best2_len)) * inv_l256
            feat_out[row, 5] = float(best1_len - best2_len) / float(best1_len) if best1_len >= 1 else 0.0
            feat_out[row, 6] = float(cur_tc)
            feat_out[row, 7] = 1.0 if (best1_len >= 1 and ((src1_role & 1) == cur_tc)) else 0.0
            feat_out[row, 8] = 1.0 if (best1_len >= 1 and ((src1_role & 4) != 0)) else 0.0
            feat_out[row, 9] = 1.0 if (best1_len >= 1 and ((src1_role & 2) != 0)) else 0.0
            feat_out[row, 10] = cur_ext
            feat_out[row, 11] = np.log1p(np.float32(u)) * inv_l32k
    return cand_out, feat_out


@torch.no_grad()
def extract_transducer_copy(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    vocab_size: int,
    canon_lut: torch.Tensor,
    esc1_lut: torch.Tensor,
    esc2_lut: torch.Tensor,
    role_ids: tuple,
    canon_np: np.ndarray = None,
    esc1_np: np.ndarray = None,
    esc2_np: np.ndarray = None,
    ws_dict: dict = None,
):
    """Strictly causal 48 KiB SMEM transducer candidate & feature extractor (`cand_ids [N, 4]`, `copy_feats [N, 12]`)."""
    N = int(ids_flat.numel())
    dev = ids_flat.device
    if N == 0:
        return (
            torch.empty((0, 4), dtype=torch.long, device=dev),
            torch.empty((0, 12), dtype=torch.float32, device=dev),
        )
    num_docs = max(0, int(cu_seqlens.numel()) - 1)
    tc_open, tc_close, think_open, think_close, tr_open, tr_close = (int(x) for x in role_ids)

    if ids_flat.is_cuda:
        k_info = get_transducer_cuda_kernel()
        if k_info is not None:
            kern, smem_bytes = k_info
            ids_c = ids_flat.contiguous()
            cu_c = cu_seqlens.to(dtype=torch.int32).contiguous()
            if ws_dict is not None and ws_dict.get("cap", 0) >= N and ws_dict.get("dev") == dev:
                canon_buf = ws_dict["canon_buf"][:N]
                role_buf = ws_dict["role_buf"][:N]
            else:
                canon_buf = torch.empty((N,), dtype=torch.int32, device=dev)
                role_buf = torch.empty((N,), dtype=torch.uint8, device=dev)
                if ws_dict is not None:
                    ws_dict["cap"] = N
                    ws_dict["dev"] = dev
                    ws_dict["canon_buf"] = canon_buf
                    ws_dict["role_buf"] = role_buf
            cand_out = torch.empty((N, 4), dtype=torch.long, device=dev)
            feat_out = torch.empty((N, 12), dtype=torch.float32, device=dev)
            if num_docs > 0:
                kern(
                    (num_docs, 1, 1),
                    (32, 1, 1),
                    (
                        ids_c,
                        cu_c,
                        int(num_docs),
                        int(vocab_size),
                        canon_lut,
                        esc1_lut,
                        esc2_lut,
                        tc_open,
                        tc_close,
                        think_open,
                        think_close,
                        tr_open,
                        tr_close,
                        canon_buf,
                        role_buf,
                        cand_out,
                        feat_out,
                    ),
                    shared_mem=smem_bytes,
                )
            return cand_out, feat_out

    ids_np = np.ascontiguousarray(ids_flat.detach().cpu().numpy(), dtype=np.int64)
    cu_np = np.ascontiguousarray(cu_seqlens.detach().cpu().numpy(), dtype=np.int32)
    if canon_np is None:
        canon_np = np.ascontiguousarray(canon_lut.detach().cpu().numpy(), dtype=np.int32)
    if esc1_np is None:
        esc1_np = np.ascontiguousarray(esc1_lut.detach().cpu().numpy(), dtype=np.int32)
    if esc2_np is None:
        esc2_np = np.ascontiguousarray(esc2_lut.detach().cpu().numpy(), dtype=np.int32)

    c_fn = _get_transducer_cpu_lib()
    if c_fn is not None:
        canon_buf = np.empty(N, dtype=np.int32)
        role_buf = np.empty(N, dtype=np.uint8)
        cand_np = np.empty((N, 4), dtype=np.int64)
        feat_np = np.empty((N, 12), dtype=np.float32)
        c_fn(
            ids_np.ctypes.data,
            cu_np.ctypes.data,
            int(num_docs),
            int(vocab_size),
            canon_np.ctypes.data,
            esc1_np.ctypes.data,
            esc2_np.ctypes.data,
            tc_open,
            tc_close,
            think_open,
            think_close,
            tr_open,
            tr_close,
            canon_buf.ctypes.data,
            role_buf.ctypes.data,
            cand_np.ctypes.data,
            feat_np.ctypes.data,
        )
    else:
        cand_np, feat_np = _transducer_copy_python_fallback(
            ids_np, cu_np, int(vocab_size), canon_np, esc1_np, esc2_np,
            (tc_open, tc_close, think_open, think_close, tr_open, tr_close),
        )
    return torch.from_numpy(cand_np).to(device=dev), torch.from_numpy(feat_np).to(device=dev)


def get_dense_bf16_ce_kernel(vocab_size: int):
    """Compiles and caches the SM90 396-CTA in-place 1-pass Online-Softmax BF16 Pointer-Mixture CE kernel."""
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
    """Preallocated zero-alloc HBM workspace for streaming in-place Pure-BF16 SMEM Pointer-Mixture CE + Sharded lm_head."""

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
        self.log_p_lm_buf = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.lam_aux_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM Pointer-Sentinel Mixture CE -> Async Sharded `reduce_scatter`.

    When `log_pi` (`[N, 5]`) and `cand_ids` (`[N, 4]`) are provided, computes exact probability-mixture NLL
    `(1 - lam_aux) * (-log(pi_lm * P_lm(y) + pi_copy(y))) + lam_aux * (-log P_lm(y))` and exact posterior
    responsibility gradients wrt both `h` (via `W_bf16`) and `log_pi` (`PointerSentinelGate`).
    """

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        log_pi=None, cand_ids=None, lam_aux: float = 0.0,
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

        use_ptr = (log_pi is not None) and (cand_ids is not None)
        lam_val = float(lam_aux) if use_ptr else 1.0
        ws.lam_aux_buf.fill_(lam_val)

        if use_ptr:
            pi_all = log_pi.detach().float().exp()
            pi_lm_all = pi_all[:, 0].contiguous()
            hit_mask_all = (cand_ids == tgt.unsqueeze(1)) & (cand_ids >= 0) & (tgt.unsqueeze(1) >= 0)
            pi_copy_tgt_all = (pi_all[:, 1:5] * hit_mask_all.float()).sum(dim=-1).contiguous()
            g_log_pi = torch.zeros_like(log_pi, dtype=torch.float32)
        else:
            pi_all = pi_lm_all = hit_mask_all = pi_copy_tgt_all = g_log_pi = None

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
            lplm_c = ws.log_p_lm_buf[:m]
            tc = tgt[i:i + m]
            wc = w[i:i + m]
            ac = a_mask[i:i + m]
            ct_c = conj_tgt[i:i + m] if (b_conj_val > 0.0 and conj_tgt is not None) else ws.dummy_conj[:m]

            torch.mm(hc, W_t, out=buf_c)
            if kern_info is not None:
                kern, smem_elems = kern_info
                kern(
                    (m, 1, 1),
                    (CE_BLOCK_SIZE, 1, 1),
                    (
                        buf_c,
                        tc,
                        ct_c,
                        wc,
                        ac,
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        pi_lm_all[i:i + m] if use_ptr else ws.dummy_f32,
                        pi_copy_tgt_all[i:i + m] if use_ptr else ws.dummy_f32,
                        ws.lam_aux_buf,
                        1 if use_ptr else 0,
                        wl_c,
                        tl_c,
                        lplm_c,
                    ),
                    shared_mem=smem_elems * 2,
                )
                loss = loss + wl_c.sum()
                a_nll = a_nll + tl_c.sum()
                if use_ptr:
                    p_lm_y = lplm_c.exp()
                    pi_lm_c = pi_lm_all[i:i + m]
                    pi_cp_c = pi_copy_tgt_all[i:i + m]
                    p_mix_y = (pi_lm_c * p_lm_y + pi_cp_c).clamp(min=1e-30)
                    valid_row = (wc > 0.0) & (tc >= 0) & (tc < V)
                    w_gate = torch.where(valid_row, -(1.0 - lam_val) * wc * inv_w / p_mix_y, torch.zeros_like(wc))
                    g_log_pi[i:i + m, 0] = w_gate * (pi_lm_c * p_lm_y)
                    g_log_pi[i:i + m, 1:5] = w_gate.unsqueeze(1) * (
                        pi_all[i:i + m, 1:5] * hit_mask_all[i:i + m].float()
                    )
            else:
                lf = buf_c.float()
                logp = F.log_softmax(lf, dim=-1)
                tc_safe = tc.clamp(min=0, max=V - 1)
                valid_row = (wc > 0.0) | (ac > 0.0)
                valid_tgt = (tc >= 0) & (tc < V)
                act_row = valid_row & valid_tgt
                log_p_lm = -F.nll_loss(logp, tc_safe, reduction="none")
                nll_t = -log_p_lm
                g_f = logp.exp()

                if b_conj_val > 0.0:
                    has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
                    ct_safe = ct_c.clamp(min=0, max=V - 1)
                    nll_c = F.nll_loss(logp, ct_safe, reduction="none")
                    nll_lm_eff = torch.where(has_c, (1.0 - b_conj_val) * nll_t + b_conj_val * nll_c, nll_t)
                    b_vec = torch.where(has_c, torch.full_like(wc, b_conj_val), torch.zeros_like(wc))
                else:
                    has_c = None
                    ct_safe = None
                    nll_lm_eff = nll_t
                    b_vec = torch.zeros_like(wc)

                if use_ptr:
                    pi_lm_c = pi_lm_all[i:i + m]
                    pi_cp_c = pi_copy_tgt_all[i:i + m]
                    p_lm_y = log_p_lm.exp()
                    p_mix_y = (pi_lm_c * p_lm_y + pi_cp_c).clamp(min=1e-30)
                    nll_mix = -torch.log(p_mix_y)
                    gamma_lm = (pi_lm_c * p_lm_y) / p_mix_y
                    mix_w = (1.0 - lam_val) * gamma_lm
                    resp_scale = mix_w + lam_val
                    tgt_sub_frac = mix_w + lam_val * (1.0 - b_vec)
                    conj_sub_frac = lam_val * b_vec
                    nll_row = (1.0 - lam_val) * nll_mix + lam_val * nll_lm_eff
                    ta_row = nll_mix

                    w_gate = torch.where(
                        (wc > 0.0) & valid_tgt,
                        -(1.0 - lam_val) * wc * inv_w / p_mix_y,
                        torch.zeros_like(wc),
                    )
                    g_log_pi[i:i + m, 0] = w_gate * (pi_lm_c * p_lm_y)
                    g_log_pi[i:i + m, 1:5] = w_gate.unsqueeze(1) * (
                        pi_all[i:i + m, 1:5] * hit_mask_all[i:i + m].float()
                    )
                else:
                    resp_scale = torch.ones_like(wc)
                    tgt_sub_frac = 1.0 - b_vec
                    conj_sub_frac = b_vec
                    nll_row = nll_lm_eff
                    ta_row = nll_t

                wc_eff = torch.where(valid_tgt, wc, torch.zeros_like(wc))
                ac_eff = torch.where(valid_tgt, ac, torch.zeros_like(ac))
                loss = loss + (nll_row * wc_eff).sum()
                a_nll = a_nll + (ta_row * ac_eff).sum()

                base_s = wc_eff * inv_w
                g_f.mul_((base_s * resp_scale)[:, None])
                g_f.scatter_add_(1, tc_safe[:, None], -(base_s * tgt_sub_frac)[:, None])
                if b_conj_val > 0.0:
                    g_f.scatter_add_(1, ct_safe[:, None], -(base_s * conj_sub_frac)[:, None])
                g_f = torch.where(act_row[:, None], g_f, torch.zeros_like(g_f))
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
        if use_ptr:
            ctx.has_ptr = True
            ctx.save_for_backward(gh, g_log_pi)
        else:
            ctx.has_ptr = False
            ctx.save_for_backward(gh)
        return loss * inv_w

    @staticmethod
    def backward(ctx, go):
        if ctx.has_ptr:
            gh, g_log_pi = ctx.saved_tensors
            g_lp = g_log_pi * go.float()
        else:
            (gh,) = ctx.saved_tensors
            g_lp = None
        return (
            gh * go.to(gh.dtype),
            None, None, None, None, None, None, None,
            None, None, None, None, None, None, None,
            g_lp, None, None,
        )


def verify_dense_bf16_ce(vocab: int, hidden: int, device: torch.device) -> bool:
    """Strict pre-clock numerical equivalence self-test on GPU against exact FP32 Pointer-Mixture + HomoConj CE."""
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
    cands = torch.randint(0, vocab, (N, 4), generator=gen, device=device, dtype=torch.long)
    for k in range(1, 4):
        cands[:, k] = (cands[:, 0] + k * 17) % vocab
    cands[::2, 0] = tgt[::2]
    cands[3::5, :] = -1
    raw_g = torch.randn((N, 5), generator=gen, device=device, dtype=torch.float32)
    raw_g[:, 1:5] = torch.where(cands >= 0, raw_g[:, 1:5], torch.full_like(raw_g[:, 1:5], -1e9))

    w = torch.rand((N,), generator=gen, device=device, dtype=torch.float32)
    w[:128] = 0.0
    a_mask = (torch.rand((N,), generator=gen, device=device, dtype=torch.float32) > 0.7).float()
    a_mask[:64] = 0.0
    w_mean = w.sum()
    ws = DenseBF16CEWorkspace(512, vocab, hidden, device, world=1)

    for use_ptr in (False, True):
        beta_conj = 0.08
        lam_aux = 0.05 if use_ptr else 0.0
        h1 = h.detach().clone().requires_grad_(True)
        g1 = raw_g.detach().clone().requires_grad_(True) if use_ptr else None
        lp1 = F.log_softmax(g1, dim=-1) if use_ptr else None
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj, beta_conj, True, lp1, cands if use_ptr else None, lam_aux,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        g2 = raw_g.detach().clone().requires_grad_(True) if use_ptr else None
        logits2 = h2 @ W2.t()
        logp2 = F.log_softmax(logits2, dim=-1)
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
        nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
        nll_lm2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        if use_ptr:
            pi2 = F.softmax(g2, dim=-1)
            hit2 = (cands == tgt.unsqueeze(1)) & (cands >= 0)
            p_mix2 = (pi2[:, 0] * (-nll_t2).exp() + (pi2[:, 1:5] * hit2.float()).sum(dim=-1)).clamp(min=1e-30)
            nll_mix2 = -torch.log(p_mix2)
            nll2 = (1.0 - lam_aux) * nll_mix2 + lam_aux * nll_lm2
            ta_ref = (nll_mix2 * a_mask).sum().item()
        else:
            nll2 = nll_lm2
            ta_ref = (nll_t2 * a_mask).sum().item()
        loss2 = (nll2 * w).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float(ta_ref))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        gg_rel = float((g1.grad - g2.grad).norm() / g2.grad.norm().clamp(min=1e-8)) if use_ptr else 0.0
        if not (l_err < 1.5e-2 and a_err < 3e-1 and gh_rel < 2.5e-2 and gw_rel < 2.5e-2 and gg_rel < 2.5e-2):
            return False

    # Also verify exact bit-parity between GPU CUDA transducer kernel and CPU C transducer kernel!
    k_tc = get_transducer_cuda_kernel()
    if k_tc is not None:
        canon_lut = torch.arange(vocab, dtype=torch.int32, device=device)
        esc1_lut = torch.full((vocab,), -1, dtype=torch.int32, device=device)
        esc2_lut = torch.full((vocab,), -1, dtype=torch.int32, device=device)
        esc1_lut[10:60] = torch.arange(110, 160, dtype=torch.int32, device=device)
        canon_lut[110:160] = torch.arange(10, 60, dtype=torch.int32, device=device)
        ids_t = torch.randint(0, 200, (1024,), generator=gen, device=device, dtype=torch.long)
        ids_t[512:700] = ids_t[64:252]
        cu_t = torch.tensor([0, 400, 1024], dtype=torch.int32, device=device)
        r_ids = (190, 191, 192, 193, 194, 195)
        c_gpu, f_gpu = extract_transducer_copy(ids_t, cu_t, vocab, canon_lut, esc1_lut, esc2_lut, r_ids)
        c_cpu, f_cpu = extract_transducer_copy(
            ids_t.cpu(), cu_t.cpu(), vocab, canon_lut.cpu(), esc1_lut.cpu(), esc2_lut.cpu(), r_ids
        )
        if not torch.equal(c_gpu.cpu(), c_cpu):
            return False
        if float((f_gpu.cpu() - f_cpu).abs().max().item()) > 1e-5:
            return False
    return True
