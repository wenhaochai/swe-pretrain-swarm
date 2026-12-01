"""Gen-10 Hopper SM90 396-CTA Pure-BF16 In-Place Online-Softmax HomoConj-CE + Async `lm_head` `reduce_scatter`
+ Strictly Causal O(T) NVRTC/CPU Multi-View Transduced Suffix-Cursor Matcher (`sr-24/exp01`).

1. Compiles `dense_ce_online_bf16_inplace_kernel` via NVRTC (`torch.cuda._compile_kernel`, zero `nvcc`/`gcc` needed):
   - `__launch_bounds__(256, 3)` -> 3 CTAs/SM * 132 SMs = 396 concurrent CTAs across H100.
   - Stages entire `V=32768` BF16 row (`64 KB`) in SMEM with 1-pass Online-Softmax + `HomoConj-CE` + `TF-MTP`.
   - Overlaps `lm_head` FP32 `reduce_scatter_tensor` 100% with trunk backward.
2. Compiles strictly causal two-pass hash-chained Multi-View Transduced Suffix-Cursor Matcher via NVRTC:
   - Pass 1 records `first_raw[t], first_esc[t]` strictly BEFORE inserting `t` into `head_raw, head_esc`,
     guaranteeing zero dependence on `ids[t+1:]` (`causal_max_diff == 0.0`).
   - Pass 2 walks up to `MAX_CHAIN=48` predecessors in `[doc_start[t]+3, t-1]` across both exact surface tokens
     and RFC-8259 / `cat -n` gutter-transduced tokens (`to_esc_lut`), emitting bit-identical
     `(best_len, best_cand, cnt_same, cnt_tot)` on GPU and CPU.
"""
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

CE_BLOCK_SIZE = 256
CE_VEC_WIDTH = 8
_CE_KERNEL_CACHE = {}
_SUFFIX_KERNEL_CACHE = {}
SUFFIX_HASH_SIZE = 65536
SUFFIX_MAX_CHAIN = 48
SUFFIX_MAX_LEN = 64

_DENSE_CE_ONLINE_BF16_INPLACE_SOURCE = r"""
#include <cuda_bf16.h>

extern "C" __global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void dense_ce_online_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ buf,
    const long long* __restrict__ targets,
    const long long* __restrict__ conj_targets,
    const float* __restrict__ weights,
    const float* __restrict__ copy_odds,
    const float* __restrict__ args_mask,
    const float* __restrict__ inv_norm_ptr,
    const float* __restrict__ beta_conj_ptr,
    const float* __restrict__ resp_cfg_ptr,
    float* __restrict__ w_losses,
    float* __restrict__ ta_losses
) {
    extern __shared__ __align__(16) __nv_bfloat16 s_row[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    constexpr int NUM_WARPS = BLOCK_SIZE >> 5;

    __nv_bfloat16* row_ptr = buf + static_cast<long long>(row) * VOCAB_SIZE;
    const long long tgt = targets[row];
    const long long raw_conj = conj_targets[row];
    const float w = weights[row];
    const float am = args_mask[row];
    const float beta_c = *beta_conj_ptr;
    const bool has_conj = (beta_c > 0.0f) && (raw_conj >= 0) && (raw_conj < VOCAB_SIZE) && (raw_conj != tgt);

    if (w == 0.0f && am == 0.0f) {
        for (int c = tid * 8; c < VOCAB_SIZE; c += BLOCK_SIZE * 8) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(row_ptr + c) = z;
        }
        if (tid == 0) {
            w_losses[row] = 0.0f;
            ta_losses[row] = 0.0f;
        }
        return;
    }

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float tgt_logit = 0.0f;
    float conj_logit = 0.0f;

    for (int c = tid * 8; c < VOCAB_SIZE; c += BLOCK_SIZE * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(row_ptr + c);
        if (c < SMEM_ELEMS) {
            *reinterpret_cast<uint4*>(s_row + c) = v;
        }
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(p2[k]);
            int idx0 = c + (k << 1);
            int idx1 = idx0 + 1;

            if (f2.x > local_max) {
                local_sum = local_sum * __expf(local_max - f2.x) + 1.0f;
                local_max = f2.x;
            } else {
                local_sum += __expf(f2.x - local_max);
            }
            if (f2.y > local_max) {
                local_sum = local_sum * __expf(local_max - f2.y) + 1.0f;
                local_max = f2.y;
            } else {
                local_sum += __expf(f2.y - local_max);
            }

            if (idx0 == tgt) tgt_logit = f2.x;
            if (idx1 == tgt) tgt_logit = f2.y;
            if (has_conj) {
                if (idx0 == raw_conj) conj_logit = f2.x;
                if (idx1 == raw_conj) conj_logit = f2.y;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_max = __shfl_xor_sync(0xffffffff, local_max, offset);
        float other_sum = __shfl_xor_sync(0xffffffff, local_sum, offset);
        if (other_max > local_max) {
            local_sum = local_sum * __expf(local_max - other_max) + other_sum;
            local_max = other_max;
        } else {
            local_sum += other_sum * __expf(other_max - local_max);
        }
        tgt_logit += __shfl_xor_sync(0xffffffff, tgt_logit, offset);
        if (has_conj) {
            conj_logit += __shfl_xor_sync(0xffffffff, conj_logit, offset);
        }
    }

    __shared__ float s_max[NUM_WARPS];
    __shared__ float s_sum[NUM_WARPS];
    __shared__ float s_tgt[NUM_WARPS];
    __shared__ float s_conj[NUM_WARPS];
    if (lane == 0) {
        s_max[warp_id] = local_max;
        s_sum[warp_id] = local_sum;
        s_tgt[warp_id] = tgt_logit;
        s_conj[warp_id] = conj_logit;
    }
    __syncthreads();

    __shared__ float s_row_max;
    __shared__ float s_inv_sum;
    __shared__ float s_scale;
    if (warp_id == 0) {
        float m = (lane < NUM_WARPS) ? s_max[lane] : -1e30f;
        float s = (lane < NUM_WARPS) ? s_sum[lane] : 0.0f;
        float tl = (lane < NUM_WARPS) ? s_tgt[lane] : 0.0f;
        float cl = (lane < NUM_WARPS) ? s_conj[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float om = __shfl_xor_sync(0xffffffff, m, offset);
            float os = __shfl_xor_sync(0xffffffff, s, offset);
            if (om > m) {
                s = s * __expf(m - om) + os;
                m = om;
            } else {
                s += os * __expf(om - m);
            }
            tl += __shfl_xor_sync(0xffffffff, tl, offset);
            cl += __shfl_xor_sync(0xffffffff, cl, offset);
        }
        if (lane == 0) {
            s_row_max = m;
            s_inv_sum = 1.0f / s;
            float lse = m + __logf(s);
            float nll_tgt = lse - tl;
            float nll_eff = has_conj ? ((1.0f - beta_c) * nll_tgt + beta_c * (lse - cl)) : nll_tgt;
            float r_fl = resp_cfg_ptr[0];
            float r_up = resp_cfg_ptr[1];
            float r_w = 1.0f;
            if (r_fl < 0.9999f) {
                float odds = copy_odds[row];
                if (odds > 0.0f) {
                    float p_tgt = __expf(-nll_tgt);
                    r_w = r_fl + (r_up - r_fl) * (p_tgt / (p_tgt + odds + 1e-12f));
                } else {
                    r_w = r_up;
                }
            }
            float w_eff = w * r_w;
            w_losses[row] = nll_eff * w_eff;
            ta_losses[row] = nll_tgt * am;
            s_scale = w_eff * (*inv_norm_ptr);
        }
    }
    __syncthreads();

    const float scale = s_scale;
    if (scale == 0.0f) {
        for (int c = tid * 8; c < VOCAB_SIZE; c += BLOCK_SIZE * 8) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(row_ptr + c) = z;
        }
        return;
    }

    const float row_max = s_row_max;
    const float inv_sum = s_inv_sum;
    const float tgt_sub = has_conj ? (1.0f - beta_c) : 1.0f;

    for (int c = tid * 8; c < VOCAB_SIZE; c += BLOCK_SIZE * 8) {
        uint4 v = (c < SMEM_ELEMS)
            ? *reinterpret_cast<const uint4*>(s_row + c)
            : *reinterpret_cast<const uint4*>(row_ptr + c);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint4 out_v;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f2 = __bfloat1622float2(p2[k]);
            int idx0 = c + (k << 1);
            int idx1 = idx0 + 1;
            float p0 = __expf(f2.x - row_max) * inv_sum;
            float p1 = __expf(f2.y - row_max) * inv_sum;
            if (idx0 == tgt) p0 -= tgt_sub;
            if (idx1 == tgt) p1 -= tgt_sub;
            if (has_conj) {
                if (idx0 == raw_conj) p0 -= beta_c;
                if (idx1 == raw_conj) p1 -= beta_c;
            }
            o2[k] = __floats2bfloat162_rn(p0 * scale, p1 * scale);
        }
        *reinterpret_cast<uint4*>(row_ptr + c) = out_v;
    }
}
"""


_CAUSAL_SUFFIX_MATCH_SOURCE = r"""
__device__ __forceinline__ unsigned int hash64_16(unsigned long long k) {
    return static_cast<unsigned int>((k * 11400714819323198485ULL) >> 48);
}

__device__ __forceinline__ unsigned long long pack4(int a, int b, int c, int d) {
    return (static_cast<unsigned long long>(static_cast<unsigned short>(a)) << 48)
         | (static_cast<unsigned long long>(static_cast<unsigned short>(b)) << 32)
         | (static_cast<unsigned long long>(static_cast<unsigned short>(c)) << 16)
         | static_cast<unsigned long long>(static_cast<unsigned short>(d));
}

extern "C" __global__ void build_causal_suffix_chains_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ esc_ids,
    const int* __restrict__ doc_start,
    int* __restrict__ head_raw,
    int* __restrict__ head_esc,
    int* __restrict__ first_raw,
    int* __restrict__ first_esc,
    int* __restrict__ prev_raw,
    int* __restrict__ prev_esc,
    int T
) {
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    const int base = b * T;
    int* __restrict__ hr = head_raw + static_cast<long long>(b) * 65536LL;
    int* __restrict__ he = head_esc + static_cast<long long>(b) * 65536LL;
    for (int t = base; t < base + T; ++t) {
        int ds = doc_start[t];
        if (t - ds < 3) {
            first_raw[t] = -1;
            first_esc[t] = -1;
            prev_raw[t] = -1;
            prev_esc[t] = -1;
            continue;
        }
        unsigned long long q_raw = pack4(ids[t - 3], ids[t - 2], ids[t - 1], ids[t]);
        unsigned int h_q = hash64_16(q_raw);
        // Record strictly BEFORE inserting position t -> zero future dependency!
        first_raw[t] = hr[h_q];
        first_esc[t] = he[h_q];

        prev_raw[t] = hr[h_q];
        hr[h_q] = t;

        unsigned long long k_esc = pack4(esc_ids[t - 3], esc_ids[t - 2], esc_ids[t - 1], esc_ids[t]);
        unsigned int h_e = hash64_16(k_esc);
        prev_esc[t] = he[h_e];
        he[h_e] = t;
    }
}

extern "C" __global__ void match_causal_suffix_kernel(
    const int* __restrict__ ids,
    const int* __restrict__ esc_ids,
    const int* __restrict__ doc_start,
    const int* __restrict__ first_raw,
    const int* __restrict__ first_esc,
    const int* __restrict__ prev_raw,
    const int* __restrict__ prev_esc,
    int* __restrict__ out_len,
    int* __restrict__ out_cand,
    int* __restrict__ out_same,
    int* __restrict__ out_tot,
    int T
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int ds = doc_start[t];
    int min_j = ds + 3;
    if (t < min_j + 1) {
        out_len[t] = 0;
        out_cand[t] = 0;
        out_same[t] = 0;
        out_tot[t] = 0;
        return;
    }

    int hit_len[96];
    int hit_cand[96];
    int n_hits = 0;
    int best_len = 0;
    int best_j = -1;
    int best_cand = 0;

    int jr = first_raw[t];
    int je = first_esc[t];
    int sr = 0;
    int se = 0;

    // Merge-walk both descending chains in strictly decreasing j order so duplicate j is visited once!
    while ((jr >= min_j && sr < MAX_CHAIN) || (je >= min_j && se < MAX_CHAIN)) {
        int use_r = (jr >= min_j && sr < MAX_CHAIN) ? jr : -1;
        int use_e = (je >= min_j && se < MAX_CHAIN) ? je : -1;
        int j = (use_r >= use_e) ? use_r : use_e;
        if (j < min_j) break;

        bool from_r = (j == use_r);
        bool from_e = (j == use_e);
        if (from_r) {
            jr = prev_raw[jr];
            ++sr;
        }
        if (from_e) {
            je = prev_esc[je];
            ++se;
        }

        int max_k = j - ds + 1;
        if (max_k > MAX_LEN) max_k = MAX_LEN;

        int ell_r = 0;
        if (from_r) {
            if (ids[j] == ids[t] && ids[j - 1] == ids[t - 1] && ids[j - 2] == ids[t - 2] && ids[j - 3] == ids[t - 3]) {
                ell_r = 4;
                while (ell_r < max_k && ids[j - ell_r] == ids[t - ell_r]) {
                    ++ell_r;
                }
            }
        }
        int ell_e = 0;
        if (from_e) {
            if (esc_ids[j] == ids[t] && esc_ids[j - 1] == ids[t - 1] && esc_ids[j - 2] == ids[t - 2] && esc_ids[j - 3] == ids[t - 3]) {
                ell_e = 4;
                while (ell_e < max_k && esc_ids[j - ell_e] == ids[t - ell_e]) {
                    ++ell_e;
                }
            }
        }

        int ell = 0;
        int cand = 0;
        if (ell_e > ell_r) {
            ell = ell_e;
            cand = esc_ids[j + 1];
        } else if (ell_r >= 4) {
            ell = ell_r;
            cand = ids[j + 1];
        }

        if (ell >= 4) {
            if (ell > best_len || (ell == best_len && j > best_j)) {
                best_len = ell;
                best_j = j;
                best_cand = cand;
            }
            if (n_hits < 96) {
                hit_len[n_hits] = ell;
                hit_cand[n_hits] = cand;
                ++n_hits;
            }
        }
    }

    if (best_len < 4) {
        out_len[t] = 0;
        out_cand[t] = 0;
        out_same[t] = 0;
        out_tot[t] = 0;
        return;
    }

    int thresh = (best_len < 8) ? best_len : 8;
    int cnt_tot = 0;
    int cnt_same = 0;
    for (int i = 0; i < n_hits; ++i) {
        if (hit_len[i] >= thresh) {
            ++cnt_tot;
            if (hit_cand[i] == best_cand) {
                ++cnt_same;
            }
        }
    }
    out_len[t] = best_len;
    out_cand[t] = best_cand;
    out_same[t] = cnt_same;
    out_tot[t] = cnt_tot;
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


def get_causal_suffix_kernels():
    """Compiles and caches the NVRTC strictly causal two-pass multi-view suffix-cursor kernels."""
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _SUFFIX_KERNEL_CACHE:
        return _SUFFIX_KERNEL_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability()
        cc = "90" if major >= 9 else f"{major}0"
        inc_dirs = _ensure_cuda_include_dirs()
        decls = (
            f"constexpr int MAX_CHAIN = {SUFFIX_MAX_CHAIN};\n"
            f"constexpr int MAX_LEN = {SUFFIX_MAX_LEN};\n"
        )
        src = decls + _CAUSAL_SUFFIX_MATCH_SOURCE
        k_build = torch.cuda._compile_kernel(
            src,
            "build_causal_suffix_chains_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo"],
        )
        k_match = torch.cuda._compile_kernel(
            src,
            "match_causal_suffix_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo"],
        )
        _SUFFIX_KERNEL_CACHE[dev_idx] = (k_build, k_match)
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] NVRTC causal suffix kernel fallback to CPU: {exc}", flush=True)
        _SUFFIX_KERNEL_CACHE[dev_idx] = None
    return _SUFFIX_KERNEL_CACHE[dev_idx]


def causal_trans_suffix_match_cpu(ids_np: np.ndarray, esc_np: np.ndarray, doc_start_np: np.ndarray):
    """Bit-exact pure-Python O(T) reference matching `build_causal_suffix_chains_kernel` + `match_causal_suffix_kernel`."""
    T = int(len(ids_np))
    out_len = np.zeros(T, dtype=np.int32)
    out_cand = np.zeros(T, dtype=np.int32)
    out_same = np.zeros(T, dtype=np.int32)
    out_tot = np.zeros(T, dtype=np.int32)
    if T < 5:
        return out_len, out_cand, out_same, out_tot

    head_raw = np.full(SUFFIX_HASH_SIZE, -1, dtype=np.int32)
    head_esc = np.full(SUFFIX_HASH_SIZE, -1, dtype=np.int32)
    first_raw = np.full(T, -1, dtype=np.int32)
    first_esc = np.full(T, -1, dtype=np.int32)
    prev_raw = np.full(T, -1, dtype=np.int32)
    prev_esc = np.full(T, -1, dtype=np.int32)

    ids_l = [int(x) & 0xFFFF for x in ids_np]
    esc_l = [int(x) & 0xFFFF for x in esc_np]
    ds_l = [int(x) for x in doc_start_np]
    MUL = 11400714819323198485
    MASK64 = 0xFFFFFFFFFFFFFFFF

    for t in range(T):
        ds = ds_l[t]
        if t - ds < 3:
            continue
        q_raw = (ids_l[t - 3] << 48) | (ids_l[t - 2] << 32) | (ids_l[t - 1] << 16) | ids_l[t]
        h_q = ((q_raw * MUL) & MASK64) >> 48
        first_raw[t] = head_raw[h_q]
        first_esc[t] = head_esc[h_q]
        prev_raw[t] = head_raw[h_q]
        head_raw[h_q] = t

        k_esc = (esc_l[t - 3] << 48) | (esc_l[t - 2] << 32) | (esc_l[t - 1] << 16) | esc_l[t]
        h_e = ((k_esc * MUL) & MASK64) >> 48
        prev_esc[t] = head_esc[h_e]
        head_esc[h_e] = t

    ids_full = [int(x) for x in ids_np]
    esc_full = [int(x) for x in esc_np]
    for t in range(T):
        ds = ds_l[t]
        min_j = ds + 3
        if t < min_j + 1:
            continue
        jr = int(first_raw[t])
        je = int(first_esc[t])
        sr = 0
        se = 0
        best_len = 0
        best_j = -1
        best_cand = 0
        hits = []
        while (jr >= min_j and sr < SUFFIX_MAX_CHAIN) or (je >= min_j and se < SUFFIX_MAX_CHAIN):
            use_r = jr if (jr >= min_j and sr < SUFFIX_MAX_CHAIN) else -1
            use_e = je if (je >= min_j and se < SUFFIX_MAX_CHAIN) else -1
            j = use_r if use_r >= use_e else use_e
            if j < min_j:
                break
            from_r = (j == use_r)
            from_e = (j == use_e)
            if from_r:
                jr = int(prev_raw[jr])
                sr += 1
            if from_e:
                je = int(prev_esc[je])
                se += 1
            max_k = min(SUFFIX_MAX_LEN, j - ds + 1)
            ell_r = 0
            if from_r and ids_full[j] == ids_full[t] and ids_full[j - 1] == ids_full[t - 1] and ids_full[j - 2] == ids_full[t - 2] and ids_full[j - 3] == ids_full[t - 3]:
                ell_r = 4
                while ell_r < max_k and ids_full[j - ell_r] == ids_full[t - ell_r]:
                    ell_r += 1
            ell_e = 0
            if from_e and esc_full[j] == ids_full[t] and esc_full[j - 1] == ids_full[t - 1] and esc_full[j - 2] == ids_full[t - 2] and esc_full[j - 3] == ids_full[t - 3]:
                ell_e = 4
                while ell_e < max_k and esc_full[j - ell_e] == ids_full[t - ell_e]:
                    ell_e += 1
            ell = 0
            cand = 0
            if ell_e > ell_r:
                ell = ell_e
                cand = esc_full[j + 1]
            elif ell_r >= 4:
                ell = ell_r
                cand = ids_full[j + 1]
            if ell >= 4:
                if ell > best_len or (ell == best_len and j > best_j):
                    best_len = ell
                    best_j = j
                    best_cand = cand
                if len(hits) < 96:
                    hits.append((ell, cand))
        if best_len < 4:
            continue
        thresh = min(best_len, 8)
        cnt_tot = 0
        cnt_same = 0
        for hl, hc in hits:
            if hl >= thresh:
                cnt_tot += 1
                if hc == best_cand:
                    cnt_same += 1
        out_len[t] = best_len
        out_cand[t] = best_cand
        out_same[t] = cnt_same
        out_tot[t] = cnt_tot
    return out_len, out_cand, out_same, out_tot


def causal_trans_suffix_match(
    ids_1d: torch.Tensor,
    esc_1d: torch.Tensor,
    doc_start_1d: torch.Tensor,
):
    """Computes strictly causal multi-view longest suffix match `(best_len, best_cand, cnt_same, cnt_tot)` on `[T]`."""
    T = int(ids_1d.numel())
    dev = ids_1d.device
    if T < 5:
        z = torch.zeros((T,), dtype=torch.int32, device=dev)
        return z, z.clone(), z.clone(), z.clone()

    k_pair = get_causal_suffix_kernels() if dev.type == "cuda" else None
    if k_pair is not None:
        k_build, k_match = k_pair
        ids_i32 = ids_1d.to(dtype=torch.int32).contiguous()
        esc_i32 = esc_1d.to(dtype=torch.int32).contiguous()
        ds_i32 = doc_start_1d.to(dtype=torch.int32).contiguous()
        head_raw = torch.full((SUFFIX_HASH_SIZE,), -1, dtype=torch.int32, device=dev)
        head_esc = torch.full((SUFFIX_HASH_SIZE,), -1, dtype=torch.int32, device=dev)
        first_raw = torch.empty((T,), dtype=torch.int32, device=dev)
        first_esc = torch.empty((T,), dtype=torch.int32, device=dev)
        prev_raw = torch.empty((T,), dtype=torch.int32, device=dev)
        prev_esc = torch.empty((T,), dtype=torch.int32, device=dev)
        out_len = torch.empty((T,), dtype=torch.int32, device=dev)
        out_cand = torch.empty((T,), dtype=torch.int32, device=dev)
        out_same = torch.empty((T,), dtype=torch.int32, device=dev)
        out_tot = torch.empty((T,), dtype=torch.int32, device=dev)

        k_build(
            (1, 1, 1),
            (1, 1, 1),
            (ids_i32, esc_i32, ds_i32, head_raw, head_esc, first_raw, first_esc, prev_raw, prev_esc, int(T)),
        )
        blk = 128
        grid = ((T + blk - 1) // blk, 1, 1)
        k_match(
            grid,
            (blk, 1, 1),
            (ids_i32, esc_i32, ds_i32, first_raw, first_esc, prev_raw, prev_esc,
             out_len, out_cand, out_same, out_tot, int(T)),
        )
        return out_len, out_cand, out_same, out_tot

    ol, oc, os_arr, ot_arr = causal_trans_suffix_match_cpu(
        ids_1d.detach().cpu().numpy(),
        esc_1d.detach().cpu().numpy(),
        doc_start_1d.detach().cpu().numpy(),
    )
    return (
        torch.from_numpy(ol).to(dev),
        torch.from_numpy(oc).to(dev),
        torch.from_numpy(os_arr).to(dev),
        torch.from_numpy(ot_arr).to(dev),
    )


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
        act_dt = torch.bfloat16 if (device.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else torch.float32
        self.buf_bf16 = torch.empty((chunk, vocab), dtype=act_dt, device=device)
        self.w_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.ta_losses = torch.empty((chunk,), dtype=torch.float32, device=device)
        self.inv_n_buf = torch.empty((), dtype=torch.float32, device=device)
        self.beta_conj_buf = torch.zeros((), dtype=torch.float32, device=device)
        self.resp_cfg_buf = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
        self.dummy_conj = torch.full((chunk,), -1, dtype=torch.long, device=device)
        self.dummy_odds = torch.zeros((chunk,), dtype=torch.float32, device=device)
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
    """Streaming In-Place Pure-BF16 396-CTA 100%-SMEM 1-Pass Online-Softmax HomoConj-CE -> Async Sharded `reduce_scatter`."""

    @staticmethod
    def forward(
        ctx, h, W_bf16, tgt, w, a_mask, w_mean, w_work, min_denom: float,
        ws: DenseBF16CEWorkspace, g_head_sh, head_works_list, args_stats_out,
        conj_tgt=None, beta_conj: float = 0.0, compute_wgrad: bool = True,
        copy_odds=None, resp_floor: float = 1.0, resp_up: float = 1.0,
        accum_wgrad: bool = False, sync_wgrad: bool = True,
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
        r_fl_val = float(resp_floor) if (copy_odds is not None and float(resp_floor) < 0.9999) else 1.0
        r_up_val = float(resp_up) if r_fl_val < 0.9999 else 1.0
        ws.resp_cfg_buf[0] = r_fl_val
        ws.resp_cfg_buf[1] = r_up_val

        chunk = ws.chunk
        gh = torch.empty_like(h)
        if compute_wgrad and not accum_wgrad and (not ws.use_mm_fp32_out or kern_info is None or N == 0):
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
            od_c = copy_odds[i:i + m] if (r_fl_val < 0.9999 and copy_odds is not None) else ws.dummy_odds[:m]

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
                        od_c,
                        a_mask[i:i + m],
                        ws.inv_n_buf,
                        ws.beta_conj_buf,
                        ws.resp_cfg_buf,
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
                if r_fl_val < 0.9999:
                    p_t = (-nll_t).exp()
                    r_w = torch.where(
                        od_c > 0.0,
                        r_fl_val + (r_up_val - r_fl_val) * (p_t / (p_t + od_c + 1e-12)),
                        torch.full_like(p_t, r_up_val),
                    )
                    wc_eff = wc * r_w
                else:
                    wc_eff = wc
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
                loss = loss + (nll_eff * wc_eff).sum()
                a_nll = a_nll + (nll_t * ac).sum()
                g_f.mul_((wc_eff * inv_w)[:, None])
                buf_c.copy_(g_f.to(buf_c.dtype))

            torch.mm(buf_c, W_bf16, out=gh[i:i + m])

            if compute_wgrad:
                if ws.use_mm_fp32_out and kern_info is not None:
                    if i == 0 and not accum_wgrad:
                        torch.mm(buf_c.t(), hc, out=ws.gW_fp32, out_dtype=torch.float32)
                    elif ws.use_addmm_fp32_out:
                        torch.addmm(ws.gW_fp32, buf_c.t(), hc, out=ws.gW_fp32)
                    else:
                        torch.mm(buf_c.t(), hc, out=ws.gW_chunk, out_dtype=torch.float32)
                        ws.gW_fp32.add_(ws.gW_chunk)
                else:
                    ws.gW_fp32.add_(torch.mm(buf_c.t(), hc).float())

        if compute_wgrad and sync_wgrad:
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
            if accum_wgrad:
                args_stats_out[0] = args_stats_out[0] + a_nll.detach()
                args_stats_out[1] = args_stats_out[1] + a_mask.sum().detach()
            else:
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
            None, None, None, None, None,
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

    odds = torch.zeros((N,), device=device, dtype=torch.float32)
    odds[::4] = 2.5
    odds[1::5] = 0.8

    for beta_conj, r_fl, r_up in ((0.0, 1.0, 1.0), (0.10, 1.0, 1.0), (0.08, 0.35, 1.15)):
        h1 = h.detach().clone().requires_grad_(True)
        stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss1 = FusedDenseBF16CE.apply(
            h1, W, tgt, w, a_mask, w_mean, None, 1.0, ws, None, None, stats,
            conj if beta_conj > 0.0 else None, beta_conj, True,
            odds if r_fl < 0.9999 else None, r_fl, r_up, False, True,
        )
        loss1.backward()

        h2 = h.detach().float().clone().requires_grad_(True)
        W2 = W.detach().float().clone().requires_grad_(True)
        logits2 = h2 @ W2.t()
        logp2 = F.log_softmax(logits2, dim=-1)
        nll_t2 = F.nll_loss(logp2, tgt, reduction="none")
        if r_fl < 0.9999:
            p_t2 = (-nll_t2.detach()).exp()
            rw2 = torch.where(odds > 0.0, r_fl + (r_up - r_fl) * (p_t2 / (p_t2 + odds + 1e-12)), torch.full_like(p_t2, r_up))
            w_eff2 = w * rw2
        else:
            w_eff2 = w
        if beta_conj > 0.0:
            has_c = (conj >= 0) & (conj < vocab) & (conj != tgt)
            nll_c2 = F.nll_loss(logp2, conj.clamp(min=0, max=vocab - 1), reduction="none")
            nll2 = torch.where(has_c, (1.0 - beta_conj) * nll_t2 + beta_conj * nll_c2, nll_t2)
        else:
            nll2 = nll_t2
        loss2 = (nll2 * w_eff2).sum() / w_mean.clamp(min=1.0)
        loss2.backward()

        l_err = abs(float(loss1.item()) - float(loss2.item()))
        a_err = abs(float(stats[0].item()) - float((nll_t2 * a_mask).sum().item()))
        gh_rel = float((h1.grad.float() - h2.grad).norm() / h2.grad.norm().clamp(min=1e-8))
        gw_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (l_err < 1e-2 and a_err < 2e-1 and gh_rel < 2e-2 and gw_rel < 2e-2):
            return False

        # Verify 2-microbatch accumulation (`accum_wgrad=True` on mb=1) matches single-batch `gW_fp32` & `stats`
        h_a = h[:N // 2].detach().clone().requires_grad_(True)
        h_b = h[N // 2:].detach().clone().requires_grad_(True)
        stats_mb = [torch.zeros((), device=device), torch.zeros((), device=device)]
        la = FusedDenseBF16CE.apply(
            h_a, W, tgt[:N // 2], w[:N // 2], a_mask[:N // 2], w_mean, None, 1.0, ws, None, None, stats_mb,
            conj[:N // 2] if beta_conj > 0.0 else None, beta_conj, True,
            odds[:N // 2] if r_fl < 0.9999 else None, r_fl, r_up, False, False,
        )
        la.backward()
        lb = FusedDenseBF16CE.apply(
            h_b, W, tgt[N // 2:], w[N // 2:], a_mask[N // 2:], w_mean, None, 1.0, ws, None, None, stats_mb,
            conj[N // 2:] if beta_conj > 0.0 else None, beta_conj, True,
            odds[N // 2:] if r_fl < 0.9999 else None, r_fl, r_up, True, True,
        )
        lb.backward()
        gw_mb_rel = float((ws.gW_fp32 - W2.grad).norm() / W2.grad.norm().clamp(min=1e-8))
        if not (abs(float((la + lb).item()) - float(loss2.item())) < 1e-2 and gw_mb_rel < 2e-2):
            return False
    return True


@torch.no_grad()
def compute_batch_copy_odds(
    x: torch.Tensor,
    y: torch.Tensor,
    to_esc_lut: torch.Tensor,
    bos_id: int = 32757,
    max_pi: float = 0.80,
    doc_keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal O(B*T) batched copy-prior odds `pi_t / (1 - pi_t)` for Suffix-Responsibility EM CE.

    Returns `odds` of shape `[B * T]` (`float32` on `x.device`), equal to `> 0` ONLY on tokens where
    the causal longest suffix cursor (`len >= 4`) predicts `cand == y` (`0.0` on all novel synthesis &
    edited/diverging tokens so synthesis-specialist training focuses full capacity there).
    """
    B, T = x.shape
    dev = x.device
    N = B * T
    if T < 5:
        return torch.zeros((N,), dtype=torch.float32, device=dev)

    ids_i32 = x.reshape(N).to(dtype=torch.int32).contiguous()
    esc_i32 = to_esc_lut[x.reshape(N).clamp(0, to_esc_lut.numel() - 1)].to(dtype=torch.int32).contiguous()
    idx_row = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, T)
    base_row = (torch.arange(B, device=dev, dtype=torch.int32) * T).unsqueeze(1)
    if doc_keep is not None:
        is_bos = (~doc_keep.view(B, T)) | (x == int(bos_id))
    else:
        is_bos = (x == int(bos_id))
    is_bos[:, 0] = True
    ds_local = torch.where(is_bos, idx_row, torch.zeros_like(idx_row)).cummax(dim=1).values
    ds_i32 = (base_row + ds_local).reshape(N).contiguous()

    k_pair = get_causal_suffix_kernels() if dev.type == "cuda" else None
    if k_pair is not None:
        k_build, k_match = k_pair
        head_raw = torch.full((B * SUFFIX_HASH_SIZE,), -1, dtype=torch.int32, device=dev)
        head_esc = torch.full((B * SUFFIX_HASH_SIZE,), -1, dtype=torch.int32, device=dev)
        first_raw = torch.empty((N,), dtype=torch.int32, device=dev)
        first_esc = torch.empty((N,), dtype=torch.int32, device=dev)
        prev_raw = torch.empty((N,), dtype=torch.int32, device=dev)
        prev_esc = torch.empty((N,), dtype=torch.int32, device=dev)
        out_len = torch.empty((N,), dtype=torch.int32, device=dev)
        out_cand = torch.empty((N,), dtype=torch.int32, device=dev)
        out_same = torch.empty((N,), dtype=torch.int32, device=dev)
        out_tot = torch.empty((N,), dtype=torch.int32, device=dev)

        k_build(
            (int(B), 1, 1),
            (1, 1, 1),
            (ids_i32, esc_i32, ds_i32, head_raw, head_esc, first_raw, first_esc, prev_raw, prev_esc, int(T)),
        )
        blk = 128
        grid = ((N + blk - 1) // blk, 1, 1)
        k_match(
            grid,
            (blk, 1, 1),
            (ids_i32, esc_i32, ds_i32, first_raw, first_esc, prev_raw, prev_esc,
             out_len, out_cand, out_same, out_tot, int(N)),
        )
    else:
        ol_l, oc_l, os_l, ot_l = [], [], [], []
        x_np = x.detach().cpu().numpy()
        esc_np = esc_i32.view(B, T).detach().cpu().numpy()
        ds_np = ds_local.detach().cpu().numpy()
        for b in range(B):
            ol, oc, os_arr, ot_arr = causal_trans_suffix_match_cpu(x_np[b], esc_np[b], ds_np[b])
            ol_l.append(ol)
            oc_l.append(oc)
            os_l.append(os_arr)
            ot_l.append(ot_arr)
        out_len = torch.from_numpy(np.concatenate(ol_l)).to(dev)
        out_cand = torch.from_numpy(np.concatenate(oc_l)).to(dev)
        out_same = torch.from_numpy(np.concatenate(os_l)).to(dev)
        out_tot = torch.from_numpy(np.concatenate(ot_l)).to(dev)

    y_flat = y.reshape(N)
    hit = (out_len >= 4) & (out_cand.to(y_flat.dtype) == y_flat)
    agree = out_same.float() / out_tot.clamp(min=1).float()
    len_ramp = ((out_len.float() - 3.0) / 13.0).clamp(0.0, 1.0)
    pi = torch.where(hit, (agree * len_ramp * float(max_pi)).clamp(0.0, float(max_pi)), torch.zeros_like(agree))
    return pi / (1.0 - pi).clamp(min=1e-4)
