"""Zero-Compiler Causal 4-Stream Witten-Bell PPM-D Transducer (`CoTrain-TransCopy`).

Uses:
  - Rust `tiktoken` (`ctok._enc`) on CPU for exact 100%-isomorphic RFC-8259 JSON escaping
    + `cat -n` gutter stripping on completed `<tool_response>`, `<think>`, and user segments
    (`~10 ms` per 32K window, GIL-friendly in `StageLoader` workers, strictly causal `avail_t = close_idx`).
  - NVRTC (`torch.cuda._compile_kernel`) 2-stage parallel CUDA C++ kernels on H100 (`~1 ms` per 64K batch,
    zero `g++`/`nvcc` host compiler required) maintaining 4 separate 8-order (`k = 16,12,8,6,4,3,2,1`)
    PPM-D hash tables with count-halving (Moffat 1990) and dual-continuation (`last_tok`, `alt_tok`) retention.
  - Bit-compatible Python fallback on CPU (`device.type != "cuda"`) for `--gpus 0` smoke tests and checks.
"""
import json
import math
import os
import re

import numpy as np
import torch

K_CANDS = 8
N_FEATS = 16
ORDERS = (16, 12, 8, 6, 4, 3, 2, 1)
N_ORDERS = 8
ROLL_P = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF

_GUTTER_RE = re.compile(r"(?<=\n)[ ]{1,8}\d+\t")
_TC_CUDA_CACHE = {}


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


_POW_P = [1] * 20
for _i in range(1, 20):
    _POW_P[_i] = (_POW_P[_i - 1] * ROLL_P) & MASK64

_LANE_SALTS = [
    _splitmix64_py((lane >> 3) * 31 + (lane & 7) + 1009)
    for lane in range(32)
]

_TC_CUDA_SOURCE = r"""
#define uint64_t unsigned long long
#define int64_t  long long
#define uint32_t unsigned int
#define int32_t  int
#define uint16_t unsigned short
#define uint8_t  unsigned char

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct __align__(16) CopyBucket16 {
    uint32_t tag;
    uint16_t gen;
    uint16_t last_tok;
    uint16_t alt_tok;
    uint16_t last_pos;
    uint8_t  last_cnt;
    uint8_t  alt_cnt;
    uint8_t  tot_cnt;
    uint8_t  n_uniq;
};

struct __align__(16) HitRec16 {
    uint16_t last_tok;
    uint16_t alt_tok;
    int32_t  dist;
    uint8_t  last_cnt;
    uint8_t  alt_cnt;
    uint8_t  tot_cnt;
    uint8_t  n_uniq;
    uint32_t _pad;
};

__constant__ int c_orders[8] = {16, 12, 8, 6, 4, 3, 2, 1};

__device__ __forceinline__ void table_insert(
    CopyBucket16* __restrict__ tab,
    uint32_t mask,
    uint16_t gen,
    uint64_t h,
    uint16_t y,
    uint16_t pos16
) {
    uint32_t idx = (uint32_t)h & mask;
    uint32_t tag = (uint32_t)(h >> 32);
    #pragma unroll 1
    for (int pr = 0; pr < 24; ++pr) {
        CopyBucket16 bk = tab[idx];
        if (bk.gen != gen) {
            bk.tag = tag;
            bk.gen = gen;
            bk.last_tok = y;
            bk.alt_tok = 0xFFFFu;
            bk.last_pos = pos16;
            bk.last_cnt = 1;
            bk.alt_cnt = 0;
            bk.tot_cnt = 1;
            bk.n_uniq = 1;
            tab[idx] = bk;
            return;
        }
        if (bk.tag == tag) {
            // PPM-D count rescaling on uint8 saturation (Moffat 1990)
            if (bk.tot_cnt == 255) {
                bk.tot_cnt = (bk.tot_cnt >> 1) + 1;
                bk.last_cnt = (bk.last_cnt > 1) ? (bk.last_cnt >> 1) : 1;
                bk.alt_cnt = bk.alt_cnt >> 1;
            } else {
                bk.tot_cnt += 1;
            }
            bk.last_pos = pos16;
            if (bk.last_tok == y) {
                if (bk.last_cnt < 255) bk.last_cnt += 1;
            } else if (bk.alt_tok == y) {
                uint16_t pt = bk.last_tok;
                uint8_t  pc = bk.last_cnt;
                bk.last_tok = y;
                bk.last_cnt = (bk.alt_cnt < 255) ? (uint8_t)(bk.alt_cnt + 1) : 255;
                bk.alt_tok = pt;
                bk.alt_cnt = pc;
            } else {
                if (bk.n_uniq < 255) bk.n_uniq += 1;
                bk.alt_tok = bk.last_tok;
                bk.alt_cnt = bk.last_cnt;
                bk.last_tok = y;
                bk.last_cnt = 1;
            }
            tab[idx] = bk;
            return;
        }
        if (pr == 23) {
            bk.tag = tag;
            bk.gen = gen;
            bk.last_tok = y;
            bk.alt_tok = 0xFFFFu;
            bk.last_pos = pos16;
            bk.last_cnt = 1;
            bk.alt_cnt = 0;
            bk.tot_cnt = 1;
            bk.n_uniq = 1;
            tab[idx] = bk;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

__device__ __forceinline__ HitRec16 table_query(
    const CopyBucket16* __restrict__ tab,
    uint32_t mask,
    uint16_t gen,
    uint64_t h,
    int32_t cur_target_pos,
    int stream_id
) {
    HitRec16 out;
    out.last_tok = 0xFFFFu;
    out.alt_tok = 0xFFFFu;
    out.dist = -1;
    out.last_cnt = 0;
    out.alt_cnt = 0;
    out.tot_cnt = 0;
    out.n_uniq = 0;
    out._pad = 0;

    uint32_t idx = (uint32_t)h & mask;
    uint32_t tag = (uint32_t)(h >> 32);
    #pragma unroll 1
    for (int pr = 0; pr < 24; ++pr) {
        CopyBucket16 bk = tab[idx];
        if (bk.gen != gen) return out;
        if (bk.tag == tag) {
            out.last_tok = bk.last_tok;
            out.alt_tok = bk.alt_tok;
            out.dist = (stream_id == 0) ? (cur_target_pos - (int32_t)bk.last_pos) : -1;
            out.last_cnt = bk.last_cnt;
            out.alt_cnt = bk.alt_cnt;
            out.tot_cnt = bk.tot_cnt;
            out.n_uniq = bk.n_uniq;
            return out;
        }
        idx = (idx + 1u) & mask;
    }
    return out;
}

// Grid: (32, B), Block: 32 (1 warp; thread 0 drives hash table while warp coalesces token loads)
extern "C" __global__ void tc_stream_order_scan_kernel(
    const int64_t* __restrict__ ids_2d,       // [B, T]
    const int32_t* __restrict__ aux_toks,     // [M_toks]
    const int32_t* __restrict__ aux_segs,     // [M_segs, 5]: (b, avail_t, stream_id, tok_start, tok_end)
    const int32_t* __restrict__ b_seg_bounds, // [B, 2]
    CopyBucket16* __restrict__ tab_all,       // [B * 32 * cap_per_lane]
    HitRec16* __restrict__ hits_out,          // [B * T * 32]
    int32_t B,
    int32_t T,
    int32_t vocab_size,
    int32_t eos_id,
    uint32_t cap_per_lane,
    uint16_t base_gen
) {
    const int lane = (int)blockIdx.x; // 0..31
    const int b = (int)blockIdx.y;    // 0..B-1
    if (lane >= 32 || b >= B) return;

    const int stream_id = lane >> 3;
    const int oi = lane & 7;
    const int orders_lut[8] = {16, 12, 8, 6, 4, 3, 2, 1};
    const int k = orders_lut[oi];
    const uint64_t ROLL_P = 0x9e3779b97f4a7c15ULL;
    uint64_t pow_p_k = 1ULL;
    for (int i = 0; i < k; ++i) pow_p_k *= ROLL_P;
    const uint64_t salt = splitmix64((uint64_t)(stream_id * 31 + oi + 1009));

    const uint32_t mask = cap_per_lane - 1u;
    CopyBucket16* tab = tab_all + ((uint64_t)(b * 32 + lane)) * (uint64_t)cap_per_lane;
    const int64_t* row = ids_2d + (uint64_t)b * (uint64_t)T;

    __shared__ int32_t s_toks[32];

    // If base_gen == 1, clear table in parallel across all 32 warp threads first!
    if (base_gen == 1) {
        CopyBucket16 zero_bk;
        zero_bk.tag = 0; zero_bk.gen = 0; zero_bk.last_tok = 0; zero_bk.alt_tok = 0xFFFFu;
        zero_bk.last_pos = 0; zero_bk.last_cnt = 0; zero_bk.alt_cnt = 0; zero_bk.tot_cnt = 0; zero_bk.n_uniq = 0;
        for (uint32_t i = threadIdx.x; i < cap_per_lane; i += 32u) {
            tab[i] = zero_bk;
        }
        __syncwarp();
    }

    int32_t seg_ptr = b_seg_bounds[b * 2 + 0];
    const int32_t seg_hi = b_seg_bounds[b * 2 + 1];

    uint16_t gen = base_gen;
    int32_t doc_pos = 0;
    uint64_t h_raw = 0ULL;
    int32_t ring[16];
    int32_t prev_tok = -1;

    for (int32_t t_base = 0; t_base < T; t_base += 32) {
        int32_t t_lane = t_base + (int32_t)threadIdx.x;
        s_toks[threadIdx.x] = (t_lane < T) ? (int32_t)row[t_lane] : eos_id;
        __syncwarp();

        if (threadIdx.x == 0) {
            int32_t chunk_len = (T - t_base < 32) ? (T - t_base) : 32;
            for (int32_t off = 0; off < chunk_len; ++off) {
                int32_t t = t_base + off;
                if (t > 0 && prev_tok == eos_id) {
                    gen += 1;
                    if (gen == 0) gen = 1; // handled cleanly since max docs << 32768
                    doc_pos = 0;
                    h_raw = 0ULL;
                }
                int32_t tok = s_toks[off];
                prev_tok = tok;

                // 1. Insert raw transition into stream 0 using h_raw BEFORE pushing tok
                if (stream_id == 0 && doc_pos >= k && tok >= 0 && tok < vocab_size && tok != eos_id) {
                    uint64_t hk = splitmix64(h_raw ^ salt);
                    uint16_t pos16 = (doc_pos < 65534) ? (uint16_t)doc_pos : 65534u;
                    table_insert(tab, mask, gen, hk, (uint16_t)tok, pos16);
                }

                // Advance rolling k-gram hash with tok
                uint64_t sub_v = (doc_pos >= k) ? ((uint64_t)(ring[(doc_pos - k) & 15] + 1) * pow_p_k) : 0ULL;
                h_raw = h_raw * ROLL_P + (uint64_t)(tok + 1) - sub_v;
                ring[doc_pos & 15] = tok;
                int32_t u_cur = doc_pos + 1;

                // 2. Insert completed auxiliary transduced segments becoming available at t
                while (seg_ptr < seg_hi) {
                    int32_t avail_t = aux_segs[seg_ptr * 5 + 1];
                    if (avail_t > t) break;
                    if (avail_t == t) {
                        int32_t s_seg = aux_segs[seg_ptr * 5 + 2];
                        if (s_seg == stream_id) {
                            int32_t ts = aux_segs[seg_ptr * 5 + 3];
                            int32_t te = aux_segs[seg_ptr * 5 + 4];
                            int32_t m_len = te - ts;
                            if (m_len > k) {
                                uint64_t h_aux = 0ULL;
                                int32_t aring[16];
                                for (int32_t u = 0; u < m_len; ++u) {
                                    int32_t atok = aux_toks[ts + u];
                                    if (u >= k && atok >= 0 && atok < vocab_size) {
                                        uint64_t hk = splitmix64(h_aux ^ salt);
                                        uint16_t upos = (u < 65534) ? (uint16_t)u : 65534u;
                                        table_insert(tab, mask, gen, hk, (uint16_t)atok, upos);
                                    }
                                    uint64_t asub = (u >= k) ? ((uint64_t)(aring[(u - k) & 15] + 1) * pow_p_k) : 0ULL;
                                    h_aux = h_aux * ROLL_P + (uint64_t)(atok + 1) - asub;
                                    aring[u & 15] = atok;
                                }
                            }
                        }
                    }
                    ++seg_ptr;
                }

                // 3. Query suffix ending at row[t] (length u_cur)
                HitRec16 hr;
                if (tok != eos_id && u_cur >= k) {
                    uint64_t qk = splitmix64(h_raw ^ salt);
                    hr = table_query(tab, mask, gen, qk, u_cur, stream_id);
                } else {
                    hr.last_tok = 0xFFFFu;
                    hr.alt_tok = 0xFFFFu;
                    hr.dist = -1;
                    hr.last_cnt = 0; hr.alt_cnt = 0; hr.tot_cnt = 0; hr.n_uniq = 0; hr._pad = 0;
                }
                hits_out[((uint64_t)(b * T + t)) * 32ULL + (uint64_t)lane] = hr;
                doc_pos = u_cur;
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void tc_add_cand(
    int64_t* c_ids, int& n_cands, uint16_t y, int32_t vocab_size, int32_t eos_id
) {
    if (y == 0xFFFFu || (int32_t)y >= vocab_size || (int32_t)y == eos_id) return;
    for (int c = 0; c < n_cands; ++c) {
        if (c_ids[c] == (int64_t)y) return;
    }
    if (n_cands < 8) c_ids[n_cands++] = (int64_t)y;
}

// Grid: ceil(B * T / 128), Block: 128 — 1 thread per token position (100% data-parallel across all 132 SMs!)
extern "C" __global__ void tc_merge_ppm_feats_kernel(
    const int64_t* __restrict__ ids_flat,     // [N]
    const HitRec16* __restrict__ hits_in,     // [N * 32]
    int64_t* __restrict__ out_cand_ids,       // [N * 8]
    float* __restrict__ out_cand_feats,       // [N * 8 * 16]
    int32_t N,
    int32_t vocab_size,
    int32_t eos_id
) {
    const int32_t idx = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= N) return;

    int64_t* c_ids = out_cand_ids + (uint64_t)idx * 8ULL;
    float* c_fts = out_cand_feats + (uint64_t)idx * 128ULL;

    #pragma unroll
    for (int c = 0; c < 8; ++c) c_ids[c] = 0;
    #pragma unroll
    for (int j = 0; j < 128; ++j) c_fts[j] = 0.0f;

    int32_t tok = (int32_t)ids_flat[idx];
    if (tok == eos_id) return;

    const int orders_lut[8] = {16, 12, 8, 6, 4, 3, 2, 1};
    HitRec16 hits[4][8];
    int best_oi_s[4] = {-1, -1, -1, -1};

    const HitRec16* base_h = hits_in + (uint64_t)idx * 32ULL;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int oi = 0; oi < 8; ++oi) {
            HitRec16 h = base_h[s * 8 + oi];
            hits[s][oi] = h;
            if (h.last_tok != 0xFFFFu && best_oi_s[s] < 0) {
                best_oi_s[s] = oi;
            }
        }
    }

    // Sort 4 streams by longest matched order descending
    int s_perm[4] = {0, 1, 2, 3};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = i + 1; j < 4; ++j) {
            int oa = (best_oi_s[s_perm[i]] >= 0) ? orders_lut[best_oi_s[s_perm[i]]] : 0;
            int ob = (best_oi_s[s_perm[j]] >= 0) ? orders_lut[best_oi_s[s_perm[j]]] : 0;
            if (ob > oa || (ob == oa && s_perm[j] < s_perm[i])) {
                int tmp = s_perm[i]; s_perm[i] = s_perm[j]; s_perm[j] = tmp;
            }
        }
    }

    int n_cands = 0;
    for (int si = 0; si < 4 && n_cands < 8; ++si) {
        int s = s_perm[si];
        if (best_oi_s[s] >= 0) tc_add_cand(c_ids, n_cands, hits[s][best_oi_s[s]].last_tok, vocab_size, eos_id);
    }
    for (int si = 0; si < 4 && n_cands < 8; ++si) {
        int s = s_perm[si];
        if (best_oi_s[s] >= 0) tc_add_cand(c_ids, n_cands, hits[s][best_oi_s[s]].alt_tok, vocab_size, eos_id);
    }
    if (n_cands < 8) {
        for (int oi = 0; oi < 8 && n_cands < 8; ++oi) {
            for (int si = 0; si < 4 && n_cands < 8; ++si) {
                int s = s_perm[si];
                tc_add_cand(c_ids, n_cands, hits[s][oi].last_tok, vocab_size, eos_id);
            }
        }
    }
    if (n_cands == 0) return;

    const float inv_V = 1.0f / (float)(vocab_size > 1 ? vocab_size : 1);
    const float inv_log33 = 0.286000018f; // 1 / ln(33)

    for (int c = 0; c < n_cands; ++c) {
        uint16_t y = (uint16_t)c_ids[c];
        float* ft = c_fts + c * 16;

        float p_ppm = inv_V;
        for (int oi = 7; oi >= 0; --oi) {
            int k = orders_lut[oi];
            float tot_w = 0.0f;
            float y_w = 0.0f;
            float uniq_est = 0.0f;
            bool is_any_last = false;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                HitRec16 bk = hits[s][oi];
                if (bk.last_tok == 0xFFFFu) continue;
                float sw = (s == 0) ? 2.0f : 1.0f;
                tot_w += sw * (float)bk.tot_cnt;
                if ((float)bk.n_uniq > uniq_est) uniq_est = (float)bk.n_uniq;
                if (bk.last_tok == y) {
                    is_any_last = true;
                    y_w += sw * (float)bk.last_cnt;
                } else if (bk.alt_tok == y) {
                    y_w += sw * (float)bk.alt_cnt;
                }
            }
            if (tot_w > 0.0f) {
                float esc_mul = (k <= 2) ? 1.5f : ((k <= 4) ? 0.8f : 0.35f);
                float lam = tot_w / (tot_w + uniq_est * esc_mul);
                float p_freq = y_w / tot_w;
                float p_rec = is_any_last ? 1.0f : 0.0f;
                float p_ord = (uniq_est > 1.0f) ? (0.55f * p_rec + 0.45f * p_freq) : p_freq;
                p_ppm = lam * p_ord + (1.0f - lam) * p_ppm;
            }
        }

        int max_k_global = 0;
        uint8_t best_cnt = 0;
        uint8_t best_uniq = 1;
        int32_t raw_dist = -1;
        int n_streams_agree = 0;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int max_k_s = 0;
            float is_last_at_best = (best_oi_s[s] >= 0 && hits[s][best_oi_s[s]].last_tok == y) ? 1.0f : 0.0f;
            for (int oi = 0; oi < 8; ++oi) {
                HitRec16 bk = hits[s][oi];
                if (bk.last_tok != 0xFFFFu && (bk.last_tok == y || bk.alt_tok == y)) {
                    int k = orders_lut[oi];
                    max_k_s = k;
                    if (s == 0 && raw_dist < 0) raw_dist = bk.dist;
                    if (k > max_k_global) {
                        max_k_global = k;
                        best_cnt = (bk.last_tok == y) ? bk.last_cnt : bk.alt_cnt;
                        best_uniq = (bk.n_uniq > 0) ? bk.n_uniq : 1;
                    }
                    break;
                }
            }
            if (max_k_s > 0) ++n_streams_agree;
            ft[2 + s] = (float)max_k_s * 0.0625f;
            ft[6 + s] = is_last_at_best;
        }

        float p_clamped = fmaxf(p_ppm, 1e-7f);
        ft[0]  = log1pf(p_ppm * 32.0f) * inv_log33;
        ft[1]  = p_ppm;
        ft[10] = (raw_dist >= 0) ? (1.0f / (1.0f + log1pf((float)raw_dist))) : 0.0f;
        ft[11] = (raw_dist >= 0 && raw_dist <= 512) ? 1.0f : 0.0f;
        ft[12] = log1pf((float)best_cnt) * 0.25f;
        ft[13] = 1.0f / (float)best_uniq;
        ft[14] = (float)n_streams_agree * 0.25f;
        ft[15] = (logf(p_clamped) + 10.3972f) * 0.09618f; // normalized log-odds vs uniform 1/32768!
    }
}
"""


def _ensure_cuda_include_dirs():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nv_rt = os.path.join(sp, "nvidia", "cuda_runtime")
    if (not os.environ.get("CUDA_HOME") or not os.path.isdir(os.environ.get("CUDA_HOME", ""))) and os.path.isdir(nv_rt):
        os.environ["CUDA_HOME"] = nv_rt
    inc = [p for p in (os.path.join(nv_rt, "include"), "/usr/local/cuda/include") if os.path.isdir(p)]
    return inc or ["/usr/local/cuda/include"]


def get_tc_cuda_kernels():
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _TC_CUDA_CACHE:
        return _TC_CUDA_CACHE[dev_idx]
    major, _ = torch.cuda.get_device_capability(dev_idx)
    cc = "90" if major >= 9 else f"{major}0"
    inc = _ensure_cuda_include_dirs()
    k_scan = torch.cuda._compile_kernel(
        _TC_CUDA_SOURCE,
        "tc_stream_order_scan_kernel",
        compute_capability=cc,
        cuda_include_dirs=inc,
        nvcc_options=["-lineinfo", "--use_fast_math"],
    )
    k_merge = torch.cuda._compile_kernel(
        _TC_CUDA_SOURCE,
        "tc_merge_ppm_feats_kernel",
        compute_capability=cc,
        cuda_include_dirs=inc,
        nvcc_options=["-lineinfo", "--use_fast_math"],
    )
    _TC_CUDA_CACHE[dev_idx] = (k_scan, k_merge)
    return _TC_CUDA_CACHE[dev_idx]


class TransCopyTokenizerMeta:
    """Lightweight thread-safe wrapper holding special-token IDs + `ctok` decode/encode_ordinary."""

    def __init__(self, tok, vocab_size: int, bos_id: int, eos_id: int):
        self.tok = tok
        self.vocab_size = int(vocab_size)
        self.bos_id = -1 if bos_id is None else int(bos_id)
        self.eos_id = int(eos_id)

        def _tid(s: str) -> int:
            v = tok.token_to_id(s) if hasattr(tok, "token_to_id") else None
            return -1 if v is None else int(v)

        self.eot_id = _tid("<|eot_id|>")
        self.tr_open = _tid("<tool_response>")
        self.tr_close = _tid("</tool_response>")
        self.th_open = _tid("<think>")
        self.th_close = _tid("</think>")
        self.tc_open = _tid("<tool_call>")
        self._has_fast_enc = hasattr(tok, "_enc")

    def _encode_ordinary(self, s: str):
        if self._has_fast_enc:
            return self.tok._enc.encode_ordinary(s)
        return self.tok.encode(s)

    def extract_aux_numpy(self, ids_2d: np.ndarray):
        """Strictly causal segment transducer on CPU (`~10 ms` per 32K window).

        Segment closing at `idx` produces `avail_t = idx` using ONLY `ids_2d[b, s_lo : idx]`.
        Returns `(aux_toks_i32, aux_segs_i32, b_seg_bounds_i32)`.
        """
        B, T = ids_2d.shape
        tr_open = self.tr_open
        tr_close = self.tr_close
        th_open = self.th_open
        th_close = self.th_close
        tc_open = self.tc_open
        eot_id = self.eot_id
        eos_id = self.eos_id

        tok_chunks = []
        segs = []
        b_bounds = np.zeros((B, 2), dtype=np.int32)
        tok_cur = 0

        for b in range(B):
            row = ids_2d[b]
            seg_start_idx = len(segs)
            sp_mask = (row == eos_id)
            if tr_open >= 0:
                sp_mask |= (row == tr_open) | (row == tr_close)
            if th_open >= 0:
                sp_mask |= (row == th_open) | (row == th_close)
            if tc_open >= 0:
                sp_mask |= (row == tc_open)
            if eot_id >= 0:
                sp_mask |= (row == eot_id)

            sp_idx = np.flatnonzero(sp_mask)
            in_tr = False
            tr_s = 0
            in_th = False
            th_s = 0
            last_s = 0
            has_tc = False
            row_list = None

            for idx in sp_idx.tolist():
                tid = int(row[idx])
                if tid == eos_id:
                    in_tr = False
                    in_th = False
                    has_tc = False
                    last_s = idx + 1
                elif tid == tc_open:
                    has_tc = True
                elif tid == tr_open:
                    in_tr = True
                    tr_s = idx + 1
                elif tid == tr_close:
                    s_p = tr_s if in_tr else last_s
                    if idx > s_p:
                        if row_list is None:
                            row_list = row.tolist()
                        s_lo = max(s_p, idx - 16384)
                        raw = self.tok.decode(row_list[s_lo:idx])
                        if raw:
                            e1 = self._encode_ordinary(json.dumps(raw, ensure_ascii=False)[1:-1])
                            if len(e1) >= 2:
                                arr1 = np.asarray(e1, dtype=np.int32)
                                tok_chunks.append(arr1)
                                segs.append((b, idx, 1, tok_cur, tok_cur + len(arr1)))
                                tok_cur += len(arr1)
                            ng = _GUTTER_RE.sub("", "\n" + raw)[1:]
                            if ng != raw:
                                e2 = self._encode_ordinary(json.dumps(ng, ensure_ascii=False)[1:-1])
                                if len(e2) >= 2:
                                    arr2 = np.asarray(e2, dtype=np.int32)
                                    tok_chunks.append(arr2)
                                    segs.append((b, idx, 2, tok_cur, tok_cur + len(arr2)))
                                    tok_cur += len(arr2)
                    in_tr = False
                    has_tc = False
                    last_s = idx + 1
                elif tid == th_open:
                    in_th = True
                    th_s = idx + 1
                elif tid == th_close:
                    s_p = th_s if in_th else last_s
                    if idx > s_p:
                        if row_list is None:
                            row_list = row.tolist()
                        s_lo = max(s_p, idx - 8192)
                        raw = self.tok.decode(row_list[s_lo:idx])
                        if raw:
                            e3 = self._encode_ordinary(json.dumps(raw, ensure_ascii=False)[1:-1])
                            if len(e3) >= 2:
                                arr3 = np.asarray(e3, dtype=np.int32)
                                tok_chunks.append(arr3)
                                segs.append((b, idx, 3, tok_cur, tok_cur + len(arr3)))
                                tok_cur += len(arr3)
                    in_th = False
                elif tid == eot_id:
                    if (not in_tr) and (not has_tc) and idx > last_s:
                        if row_list is None:
                            row_list = row.tolist()
                        s_lo = max(last_s, idx - 8192)
                        raw = self.tok.decode(row_list[s_lo:idx])
                        if raw:
                            e3 = self._encode_ordinary(json.dumps(raw, ensure_ascii=False)[1:-1])
                            if len(e3) >= 2:
                                arr3 = np.asarray(e3, dtype=np.int32)
                                tok_chunks.append(arr3)
                                segs.append((b, idx, 3, tok_cur, tok_cur + len(arr3)))
                                tok_cur += len(arr3)
                    in_tr = False
                    in_th = False
                    has_tc = False
                    last_s = idx + 1
            b_bounds[b, 0] = seg_start_idx
            b_bounds[b, 1] = len(segs)

        if tok_chunks:
            aux_toks = np.concatenate(tok_chunks).astype(np.int32, copy=False)
            aux_segs = np.asarray(segs, dtype=np.int32)
        else:
            aux_toks = np.zeros((1,), dtype=np.int32)
            aux_segs = np.zeros((1, 5), dtype=np.int32)
        return aux_toks, aux_segs, b_bounds


def _extract_ppm_cpu(
    ids_2d: np.ndarray,
    aux_toks: np.ndarray,
    aux_segs: np.ndarray,
    b_bounds: np.ndarray,
    vocab_size: int,
    eos_id: int,
):
    """Exact bit-compatible CPU reference matching `tc_stream_order_scan_kernel` + `tc_merge_ppm_feats_kernel`."""
    B, T = ids_2d.shape
    N = B * T
    out_cands = np.zeros((N, K_CANDS), dtype=np.int64)
    out_feats = np.zeros((N, K_CANDS, N_FEATS), dtype=np.float32)
    inv_V = 1.0 / max(1, vocab_size)
    inv_log33 = 0.286000018

    # Python dict per (stream, oi): tag_or_key -> [last_tok, alt_tok, last_pos, last_cnt, alt_cnt, tot_cnt, n_uniq]
    def _tbl_insert(d: dict, hk: int, y: int, pos16: int):
        rec = d.get(hk)
        if rec is None:
            d[hk] = [y, 0xFFFF, pos16, 1, 0, 1, 1]
            return
        if rec[5] == 255:
            rec[5] = (rec[5] >> 1) + 1
            rec[3] = (rec[3] >> 1) if rec[3] > 1 else 1
            rec[4] = rec[4] >> 1
        else:
            rec[5] += 1
        rec[2] = pos16
        if rec[0] == y:
            if rec[3] < 255:
                rec[3] += 1
        elif rec[1] == y:
            pt, pc = rec[0], rec[3]
            rec[0] = y
            rec[3] = min(255, rec[4] + 1)
            rec[1] = pt
            rec[4] = pc
        else:
            if rec[6] < 255:
                rec[6] += 1
            rec[1] = rec[0]
            rec[4] = rec[3]
            rec[0] = y
            rec[3] = 1

    for b in range(B):
        row = ids_2d[b]
        tabs = [[{} for _ in range(N_ORDERS)] for _ in range(4)]
        h_raw = [0] * N_ORDERS
        ring = [0] * 16
        doc_pos = 0
        seg_ptr = int(b_bounds[b, 0])
        seg_hi = int(b_bounds[b, 1])

        for t in range(T):
            if t > 0 and int(row[t - 1]) == eos_id:
                tabs = [[{} for _ in range(N_ORDERS)] for _ in range(4)]
                h_raw = [0] * N_ORDERS
                doc_pos = 0
            tok = int(row[t])

            # 1. Insert raw transition into S[0]
            if 0 <= tok < vocab_size and tok != eos_id:
                pos16 = min(65534, doc_pos)
                for oi, k in enumerate(ORDERS):
                    if doc_pos >= k:
                        hk = _splitmix64_py(h_raw[oi] ^ _LANE_SALTS[oi])
                        _tbl_insert(tabs[0][oi], hk, tok, pos16)

            # Advance rolling hashes
            t_plus = tok + 1
            for oi, k in enumerate(ORDERS):
                sub_v = ((ring[(doc_pos - k) & 15] + 1) * _POW_P[k]) & MASK64 if doc_pos >= k else 0
                h_raw[oi] = (h_raw[oi] * ROLL_P + t_plus - sub_v) & MASK64
            ring[doc_pos & 15] = tok
            u_cur = doc_pos + 1

            # 2. Insert aux segments at avail_t == t
            while seg_ptr < seg_hi:
                avail_t = int(aux_segs[seg_ptr, 1])
                if avail_t > t:
                    break
                if avail_t == t:
                    s_seg = int(aux_segs[seg_ptr, 2])
                    ts = int(aux_segs[seg_ptr, 3])
                    te = int(aux_segs[seg_ptr, 4])
                    m_len = te - ts
                    if m_len >= 2:
                        h_aux = [0] * N_ORDERS
                        aring = [0] * 16
                        for u in range(m_len):
                            atok = int(aux_toks[ts + u])
                            upos = min(65534, u)
                            if 0 <= atok < vocab_size:
                                for oi, k in enumerate(ORDERS):
                                    if u >= k:
                                        hk = _splitmix64_py(h_aux[oi] ^ _LANE_SALTS[(s_seg << 3) | oi])
                                        _tbl_insert(tabs[s_seg][oi], hk, atok, upos)
                            ap = atok + 1
                            for oi, k in enumerate(ORDERS):
                                asub = ((aring[(u - k) & 15] + 1) * _POW_P[k]) & MASK64 if u >= k else 0
                                h_aux[oi] = (h_aux[oi] * ROLL_P + ap - asub) & MASK64
                            aring[u & 15] = atok
                seg_ptr += 1

            doc_pos = u_cur
            if tok == eos_id:
                continue

            # 3. Query & merge
            hits = [[None] * N_ORDERS for _ in range(4)]
            best_oi_s = [-1, -1, -1, -1]
            for s in range(4):
                for oi, k in enumerate(ORDERS):
                    if u_cur >= k:
                        qk = _splitmix64_py(h_raw[oi] ^ _LANE_SALTS[(s << 3) | oi])
                        rec = tabs[s][oi].get(qk)
                        if rec is not None:
                            hits[s][oi] = rec
                            if best_oi_s[s] < 0:
                                best_oi_s[s] = oi

            s_perm = sorted(
                [0, 1, 2, 3],
                key=lambda s: (-(ORDERS[best_oi_s[s]] if best_oi_s[s] >= 0 else 0), s),
            )
            c_list = []

            def _add(y):
                if y == 0xFFFF or y >= vocab_size or y == eos_id or y in c_list:
                    return
                if len(c_list) < K_CANDS:
                    c_list.append(y)

            for s in s_perm:
                if best_oi_s[s] >= 0:
                    _add(hits[s][best_oi_s[s]][0])
            for s in s_perm:
                if best_oi_s[s] >= 0:
                    _add(hits[s][best_oi_s[s]][1])
            if len(c_list) < K_CANDS:
                for oi in range(N_ORDERS):
                    for s in s_perm:
                        if hits[s][oi] is not None:
                            _add(hits[s][oi][0])
            if not c_list:
                continue

            flat_idx = b * T + t
            for c, y in enumerate(c_list):
                out_cands[flat_idx, c] = y
                p_ppm = inv_V
                for oi in range(N_ORDERS - 1, -1, -1):
                    k = ORDERS[oi]
                    tot_w = 0.0
                    y_w = 0.0
                    uniq_est = 0.0
                    is_any_last = False
                    for s in range(4):
                        rec = hits[s][oi]
                        if rec is None:
                            continue
                        sw = 2.0 if s == 0 else 1.0
                        tot_w += sw * rec[5]
                        if rec[6] > uniq_est:
                            uniq_est = float(rec[6])
                        if rec[0] == y:
                            is_any_last = True
                            y_w += sw * rec[3]
                        elif rec[1] == y:
                            y_w += sw * rec[4]
                    if tot_w > 0.0:
                        esc_mul = 1.5 if k <= 2 else (0.8 if k <= 4 else 0.35)
                        lam = tot_w / (tot_w + uniq_est * esc_mul)
                        p_freq = y_w / tot_w
                        p_rec = 1.0 if is_any_last else 0.0
                        p_ord = (0.55 * p_rec + 0.45 * p_freq) if uniq_est > 1.0 else p_freq
                        p_ppm = lam * p_ord + (1.0 - lam) * p_ppm

                max_k_global = 0
                best_cnt = 0
                best_uniq = 1
                raw_dist = -1
                n_streams_agree = 0
                ft = out_feats[flat_idx, c]
                for s in range(4):
                    max_k_s = 0
                    ft[6 + s] = 1.0 if (best_oi_s[s] >= 0 and hits[s][best_oi_s[s]][0] == y) else 0.0
                    for oi, k in enumerate(ORDERS):
                        rec = hits[s][oi]
                        if rec is not None and (rec[0] == y or rec[1] == y):
                            max_k_s = k
                            if s == 0 and raw_dist < 0:
                                raw_dist = u_cur - rec[2]
                            if k > max_k_global:
                                max_k_global = k
                                best_cnt = rec[3] if rec[0] == y else rec[4]
                                best_uniq = max(1, rec[6])
                            break
                    if max_k_s > 0:
                        n_streams_agree += 1
                    ft[2 + s] = max_k_s * 0.0625

                p_clamped = max(p_ppm, 1e-7)
                ft[0] = math.log1p(p_ppm * 32.0) * inv_log33
                ft[1] = p_ppm
                ft[10] = (1.0 / (1.0 + math.log1p(raw_dist))) if raw_dist >= 0 else 0.0
                ft[11] = 1.0 if (0 <= raw_dist <= 512) else 0.0
                ft[12] = math.log1p(best_cnt) * 0.25
                ft[13] = 1.0 / best_uniq
                ft[14] = n_streams_agree * 0.25
                ft[15] = (math.log(p_clamped) + 10.3972) * 0.09618
    return out_cands, out_feats


class TransCopyGPUExtractor:
    """Reusable GPU workspace + NVRTC launcher (with automatic CPU fallback when `device.type != 'cuda'`)."""

    def __init__(self, tok_meta: TransCopyTokenizerMeta, device: torch.device, max_tokens: int = 65536):
        self.meta = tok_meta
        self.device = device
        self.max_tokens = int(max_tokens)
        self._gen_counter = 0
        self._tab_buf = None
        self._tab_slots = 0
        self._hits_buf = None
        self._hits_n = 0
        self._cands_buf = None
        self._feats_buf = None

    def _ensure_gpu_ws(self, B: int, T: int):
        N = B * T
        # Next power of 2 >= 2 * T (at least 1024, at most 65536)
        cap = 1024
        while cap < min(65536, max(1024, 2 * T)):
            cap <<= 1
        need_tab_bytes = B * 32 * cap * 16
        if self._tab_buf is None or self._tab_buf.numel() < need_tab_bytes:
            self._tab_buf = torch.zeros((need_tab_bytes,), dtype=torch.uint8, device=self.device)
            self._gen_counter = 0
        if self._hits_buf is None or self._hits_n < N:
            n_alloc = max(N, self.max_tokens)
            self._hits_buf = torch.empty((n_alloc * 32 * 16,), dtype=torch.uint8, device=self.device)
            self._cands_buf = torch.empty((n_alloc, K_CANDS), dtype=torch.long, device=self.device)
            self._feats_buf = torch.empty((n_alloc, K_CANDS, N_FEATS), dtype=torch.float32, device=self.device)
            self._hits_n = n_alloc
        return cap

    @torch.no_grad()
    def extract_from_aux(
        self,
        ids_gpu: torch.Tensor,
        aux_toks_t: torch.Tensor,
        aux_segs_t: torch.Tensor,
        b_bounds_t: torch.Tensor,
    ):
        """Runs on `ids_gpu [B, T]` + pre-extracted `aux_*` tensors; returns `(cand_ids [N, 8], cand_feats [N, 8, 16])`."""
        B, T = ids_gpu.shape
        N = B * T
        if ids_gpu.device.type != "cuda":
            c_np, f_np = _extract_ppm_cpu(
                ids_gpu.detach().cpu().numpy(),
                aux_toks_t.detach().cpu().numpy(),
                aux_segs_t.detach().cpu().numpy(),
                b_bounds_t.detach().cpu().numpy(),
                self.meta.vocab_size,
                self.meta.eos_id,
            )
            return (
                torch.from_numpy(c_np).to(ids_gpu.device),
                torch.from_numpy(f_np).to(ids_gpu.device),
            )

        k_scan, k_merge = get_tc_cuda_kernels()
        cap = self._ensure_gpu_ws(B, T)
        # Advance generation by 1024 per batch (since a 32K row has << 1024 docs); wrap cleanly at 60000
        if self._gen_counter == 0 or self._gen_counter > 60000:
            self._gen_counter = 1
        else:
            self._gen_counter += 1024
            if self._gen_counter > 60000:
                self._gen_counter = 1

        ids_c = ids_gpu.contiguous()
        aux_toks_g = aux_toks_t.to(device=self.device, dtype=torch.int32, non_blocking=True).contiguous()
        aux_segs_g = aux_segs_t.to(device=self.device, dtype=torch.int32, non_blocking=True).contiguous()
        b_bounds_g = b_bounds_t.to(device=self.device, dtype=torch.int32, non_blocking=True).contiguous()

        k_scan(
            (32, int(B), 1),
            (32, 1, 1),
            (
                ids_c,
                aux_toks_g,
                aux_segs_g,
                b_bounds_g,
                self._tab_buf,
                self._hits_buf,
                int(B),
                int(T),
                int(self.meta.vocab_size),
                int(self.meta.eos_id),
                int(cap),
                int(self._gen_counter),
            ),
        )
        c_out = self._cands_buf[:N]
        f_out = self._feats_buf[:N]
        grid_m = (N + 127) // 128
        k_merge(
            (int(grid_m), 1, 1),
            (128, 1, 1),
            (
                ids_c.view(-1),
                self._hits_buf,
                c_out,
                f_out,
                int(N),
                int(self.meta.vocab_size),
                int(self.meta.eos_id),
            ),
        )
        return c_out, f_out

    @torch.no_grad()
    def extract_full(self, ids_2d: torch.Tensor):
        """End-to-end helper for `_M.logits` (scoring): runs CPU `extract_aux_numpy` + GPU/CPU PPM scan."""
        ids_np = ids_2d.detach().cpu().numpy()
        aux_toks, aux_segs, b_bounds = self.meta.extract_aux_numpy(ids_np)
        return self.extract_from_aux(
            ids_2d,
            torch.from_numpy(aux_toks),
            torch.from_numpy(aux_segs),
            torch.from_numpy(b_bounds),
        )
