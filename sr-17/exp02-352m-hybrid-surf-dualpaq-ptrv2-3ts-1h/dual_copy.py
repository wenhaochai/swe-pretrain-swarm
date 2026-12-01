"""
Causal 4-Stream + Shadow-Cursor Transducing Copy Scanner & Entropy-Calibrated PAQ Pointer-Generator Head.

Implements:
  1. Strictly causal boundary-triggered transducer (`extract_causal_transduced_batch`):
     - Completed `<tool_response>...</tool_response>` and `user...<|eot_id|>` blocks -> `cat -n` gutter strip
       + RFC-8259 JSON string escape -> `TRANS_TU` token tape (`kind = 1`).
     - Completed `<think>...</think>` blocks -> RFC-8259 JSON string escape -> `TRANS_TH` token tape (`kind = 2`).
     - Batch-encoded in one GIL-released Rust `CopyTikTok._enc.encode_ordinary_batch` call (~1 ms per 32K batch).
     - Purely backward-looking header state machine (`<|start_header_id|> ... <|end_header_id|>`) and `avail_pos = close_tag_idx`
       guarantee bitwise prefix invariance (`max_diff == 0.0`) under arbitrary future token perturbations.
  2. Warp-synchronous 44 KiB SMEM CUDA C++ kernel (`dual_stream_ppm_cursor_kernel` via NVRTC) + bit-identical
     CPU scanner:
     - Launches 1 CTA (32 threads = 1 warp) per contiguous document segment `[cu[s], cu[s+1])` (`<|end_of_text|>` isolated).
     - Stores 2-most-recent `uint16` tape positions in 4-gram & 2-gram SMEM hash tables across `RAW`, `TRANS_TU`,
       `TRANS_TH`, plus canonical 3-gram (`CANON`) and 6 1-edit-tolerant `SHADOW_CURSOR` slots (`sub`/`ins`/`del`).
     - Extends matches backward up to `L = 64` tokens (`PPM*` / `LZP` unbounded context) and emits `K = 8`
       deduplicated candidate token IDs + `32` continuous BF16/FP32 gate features (`4` per candidate).
  3. `DualStreamPAQHead`:
     - Entropy-calibrated neural + statistical PAQ context mixer combining `h_t`, `<Q_ptr h_t, K_ptr E[c_k]>`,
       SMEM-extracted `(row_lse - row_max, z_cand - row_lse)`, delimiter/byte-length token metadata, and 32 stream features.
     - Exact log-space sparse logit boost `z_tilde[c_k] = lse + logaddexp(z_cand[k] - lse, log_pi[k] - log_pi_lm)`
       whose `log_softmax` equals `log(pi_lm * P_lm(v) + sum_k pi_k * 1[v == c_k])` across all `V` tokens with `O(K)` writes,
       and exact posterior LM responsibility `gamma_lm` for single-pass SMEM fused cross-entropy backward.
"""

from __future__ import annotations

import math
import os
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cuda_kernels as CK

K_CANDS = 8
N_CAND_FEATS = 32  # 4 features per candidate slot k in 0..7
MAX_MATCH_EXT = 64
MAX_TAPE_TOKS = 65000  # Fits in uint16 (< 0xFFFF sentinel)

GUTTER_BYTES_RE = re.compile(rb"(?:^|(?<=[\r\n]))[ \t]*\d{1,6}\t")

_SCANNER_KERNEL_CACHE = {}

_DUAL_STREAM_SCANNER_CUDA_SRC = r"""
#include <cuda_bf16.h>

typedef unsigned short u16;
typedef unsigned int u32;

constexpr u16 EMPTY_POS = 0xFFFF;
constexpr int MAX_EXT = 64;
constexpr int NUM_CURSORS = 6;

__device__ __forceinline__ u32 hash2(int a, int b, u32 mask) {
    u32 h = (u32)(a + 1) * 2654435761u ^ ((u32)(b + 1) * 2246822519u);
    return (h ^ (h >> 15)) & mask;
}

__device__ __forceinline__ u32 hash3(int a, int b, int c, u32 mask) {
    u32 h = (u32)(a + 1) * 2654435761u ^ ((u32)(b + 1) * 2246822519u) ^ ((u32)(c + 1) * 3266489917u);
    return (h ^ (h >> 15)) & mask;
}

__device__ __forceinline__ u32 hash4(int a, int b, int c, int d, u32 mask) {
    u32 h = (u32)(a + 1) * 2654435761u ^ ((u32)(b + 1) * 2246822519u)
          ^ ((u32)(c + 1) * 3266489917u) ^ ((u32)(d + 1) * 668265263u);
    return (h ^ (h >> 16)) & mask;
}

__device__ __forceinline__ void ht_push2(u32* __restrict__ tbl, u32 idx, u16 pos_after_ctx, const int* __restrict__ tape) {
    u32 old = tbl[idx];
    u16 p0 = (u16)(old & 0xFFFFu);
    if (p0 != EMPTY_POS && tape[(int)p0] == tape[(int)pos_after_ctx]) {
        tbl[idx] = (old & 0xFFFF0000u) | (u32)pos_after_ctx;
    } else {
        tbl[idx] = ((u32)p0 << 16) | (u32)pos_after_ctx;
    }
}

__device__ __forceinline__ float fast_log2_feat(int ml, const float* __restrict__ lut) {
    return (ml <= 65) ? lut[ml] : (log2f(1.0f + (float)ml) * (1.0f / 6.0f));
}

extern "C" __global__ __launch_bounds__(32, 2)
void dual_stream_ppm_cursor_kernel(
    const long long* __restrict__ ids_flat,      // [N]
    const int* __restrict__ cu_seqlens,          // [S + 1]
    const int* __restrict__ seg_blk_off,         // [S + 1]
    const int* __restrict__ blk_avail,           // [B_tot]
    const int* __restrict__ blk_kind,            // [B_tot] (1 = TU, 2 = TH)
    const int* __restrict__ blk_start,           // [B_tot] local offset inside segment's tu/th tape
    const int* __restrict__ blk_end,             // [B_tot]
    const int* __restrict__ tu_seg_off,          // [S + 1]
    const int* __restrict__ tu_flat,             // [TU_tot]
    const int* __restrict__ th_seg_off,          // [S + 1]
    const int* __restrict__ th_flat,             // [TH_tot]
    const int* __restrict__ canon_lut,           // [V]
    const int* __restrict__ phi_lut,             // [V]
    int* __restrict__ out_cands,                 // [N, 8]
    __nv_bfloat16* __restrict__ out_feats        // [N, 32]
) {
    // Static SMEM = 45,968 bytes (< 48 KiB default SMEM limit, ZERO .local register spills!)
    __shared__ u32 ht_raw_4[2048];
    __shared__ u32 ht_raw_2[2048];
    __shared__ u32 ht_tu_4[2048];
    __shared__ u32 ht_tu_2[2048];
    __shared__ u32 ht_th_4[1024];
    __shared__ u32 ht_th_2[1024];
    __shared__ u16 ht_can_3[2048];

    __shared__ int s_raw_win[MAX_EXT];
    __shared__ int s_ids_tile[32];
    __shared__ int cur_kind[8];
    __shared__ int cur_idx[8];
    __shared__ int cur_rlen[8];
    __shared__ int cur_ed[8];
    __shared__ int s_nk[8];
    __shared__ int s_ni[8];
    __shared__ int s_nr[8];
    __shared__ int s_ne[8];
    __shared__ float s_log2_lut[68];

    const int lane = threadIdx.x & 31;
    const int seg_id = blockIdx.x;
    const int g_start = cu_seqlens[seg_id];
    const int g_end = cu_seqlens[seg_id + 1];
    const int seg_len = g_end - g_start;
    if (seg_len <= 0) return;

    const int* __restrict__ tu_tape = tu_flat + tu_seg_off[seg_id];
    const int* __restrict__ th_tape = th_flat + th_seg_off[seg_id];
    const int b_end_idx = seg_blk_off[seg_id + 1];

    for (int i = lane; i < 2048; i += 32) {
        ht_raw_4[i] = 0xFFFFFFFFu;
        ht_raw_2[i] = 0xFFFFFFFFu;
        ht_tu_4[i] = 0xFFFFFFFFu;
        ht_tu_2[i] = 0xFFFFFFFFu;
        ht_can_3[i] = EMPTY_POS;
    }
    for (int i = lane; i < 1024; i += 32) {
        ht_th_4[i] = 0xFFFFFFFFu;
        ht_th_2[i] = 0xFFFFFFFFu;
    }
    for (int i = lane; i < 66; i += 32) {
        s_log2_lut[i] = log2f(1.0f + (float)i) * (1.0f / 6.0f);
    }
    if (lane < 8) {
        cur_kind[lane] = 0;
        cur_idx[lane] = 0;
        cur_rlen[lane] = 0;
        cur_ed[lane] = 0;
    }
    __syncwarp();

    int tu_cur_len = 0;
    int th_cur_len = 0;
    int bp = seg_blk_off[seg_id];

    // Shift-register rolling token & canonical window across all 32 warp lanes
    int c0 = -1, c1 = -1, c2 = -1, c3 = -1, c4 = -1;
    int can0 = -1, can1 = -1, can2 = -1, can3 = -1;

    for (int pos = 0; pos < seg_len; pos++) {
        const int gpos = g_start + pos;
        if ((pos & 31) == 0) {
            int rem = seg_len - pos;
            if (lane < rem) {
                s_ids_tile[lane] = (int)ids_flat[gpos + lane];
            }
            __syncwarp();
        }
        const int obs = s_ids_tile[pos & 31];
        c4 = c3; c3 = c2; c2 = c1; c1 = c0; c0 = obs;
        can3 = can2; can2 = can1; can1 = can0; can0 = canon_lut[obs];

        // 1 & 2. Disjoint SMEM updates in parallel across lanes 0..3 (ZERO .local stack spills!)
        if (lane == 0) {
            s_raw_win[pos & (MAX_EXT - 1)] = obs;
            if (pos >= 2 && pos < 65534) {
                u32 idx2 = hash2(c2, c1, 2047u);
                u32 old2 = ht_raw_2[idx2];
                u16 p0 = (u16)(old2 & 0xFFFFu);
                if (p0 != EMPTY_POS && (int)ids_flat[g_start + (int)p0] == obs) {
                    ht_raw_2[idx2] = (old2 & 0xFFFF0000u) | (u32)pos;
                } else {
                    ht_raw_2[idx2] = ((u32)p0 << 16) | (u32)pos;
                }
            }
        } else if (lane == 1) {
            if (pos >= 3 && pos < 65534) {
                ht_can_3[hash3(can3, can2, can1, 2047u)] = (u16)pos;
            }
        } else if (lane == 2) {
            if (pos >= 4 && pos < 65534) {
                u32 idx4 = hash4(c4, c3, c2, c1, 2047u);
                u32 old4 = ht_raw_4[idx4];
                u16 p0 = (u16)(old4 & 0xFFFFu);
                if (p0 != EMPTY_POS && (int)ids_flat[g_start + (int)p0] == obs) {
                    ht_raw_4[idx4] = (old4 & 0xFFFF0000u) | (u32)pos;
                } else {
                    ht_raw_4[idx4] = ((u32)p0 << 16) | (u32)pos;
                }
            }
        } else if (lane == 3) {
            int n_cnt = 0;
            for (int c = 0; c < NUM_CURSORS; c++) {
                int ck = cur_kind[c];
                if (ck == 0) continue;
                int ci = cur_idx[c];
                int cr = cur_rlen[c];
                int ce = cur_ed[c];
                const int* tp = (ck == 1) ? tu_tape : th_tape;
                int tlen = (ck == 1) ? tu_cur_len : th_cur_len;
                if (ci < tlen) {
                    if (tp[ci] == obs) {
                        if (n_cnt < NUM_CURSORS) {
                            s_nk[n_cnt] = ck; s_ni[n_cnt] = ci + 1; s_nr[n_cnt] = cr + 1; s_ne[n_cnt] = 0; n_cnt++;
                        }
                    } else if (ce == 0 && cr >= 3) {
                        if (ci + 1 < tlen && n_cnt < NUM_CURSORS) {
                            s_nk[n_cnt] = ck; s_ni[n_cnt] = ci + 1; s_nr[n_cnt] = cr; s_ne[n_cnt] = 1; n_cnt++;
                        }
                        if (n_cnt < NUM_CURSORS) {
                            s_nk[n_cnt] = ck; s_ni[n_cnt] = ci; s_nr[n_cnt] = cr; s_ne[n_cnt] = 1; n_cnt++;
                        }
                        if (ci + 2 < tlen && tp[ci + 1] == obs && n_cnt < NUM_CURSORS) {
                            s_nk[n_cnt] = ck; s_ni[n_cnt] = ci + 2; s_nr[n_cnt] = cr + 1; s_ne[n_cnt] = 0; n_cnt++;
                        }
                    }
                }
            }
            for (int c = 0; c < NUM_CURSORS; c++) {
                if (c < n_cnt) {
                    cur_kind[c] = s_nk[c]; cur_idx[c] = s_ni[c]; cur_rlen[c] = s_nr[c]; cur_ed[c] = s_ne[c];
                } else {
                    cur_kind[c] = 0; cur_idx[c] = 0; cur_rlen[c] = 0; cur_ed[c] = 0;
                }
            }
        }

        // 3. Flush completed transduced blocks whose closing tag is AT `pos` (2-gram on lane 4, 4-gram on lane 5)
        while (bp < b_end_idx && blk_avail[bp] <= pos) {
            if (blk_avail[bp] == pos) {
                int bkind = blk_kind[bp];
                int bs = blk_start[bp];
                int be = blk_end[bp];
                int lim_be = (be < MAX_TAPE_LIM) ? be : MAX_TAPE_LIM;
                if (bkind == 1) {
                    if (lane == 4) {
                        for (int j = bs + 2; j < lim_be; j++) {
                            ht_push2(ht_tu_2, hash2(tu_tape[j - 2], tu_tape[j - 1], 2047u), (u16)j, tu_tape);
                        }
                    } else if (lane == 5) {
                        for (int j = bs + 4; j < lim_be; j++) {
                            ht_push2(ht_tu_4, hash4(tu_tape[j - 4], tu_tape[j - 3], tu_tape[j - 2], tu_tape[j - 1], 2047u), (u16)j, tu_tape);
                        }
                    }
                    if (lim_be > tu_cur_len) tu_cur_len = lim_be;
                } else if (bkind == 2) {
                    if (lane == 4) {
                        for (int j = bs + 2; j < lim_be; j++) {
                            ht_push2(ht_th_2, hash2(th_tape[j - 2], th_tape[j - 1], 1023u), (u16)j, th_tape);
                        }
                    } else if (lane == 5) {
                        for (int j = bs + 4; j < lim_be; j++) {
                            ht_push2(ht_th_4, hash4(th_tape[j - 4], th_tape[j - 3], th_tape[j - 2], th_tape[j - 1], 1023u), (u16)j, th_tape);
                        }
                    }
                    if (lim_be > th_cur_len) th_cur_len = lim_be;
                }
            }
            bp++;
        }
        __syncwarp();

        // 4. Parallel 20-slot proposal evaluation in registers across warp lanes 0..19
        int p_tok = -1;
        int p_ml = 0;
        int p_dist = 65535;
        int p_kind = 0;
        int conj_tok_18 = -1;

        if (pos >= 1) {
            const int max_back = (pos + 1 < MAX_EXT) ? (pos + 1) : MAX_EXT;
            if (lane < 12) {
                int stream_id = lane >> 2;          // 0=RAW, 1=TU, 2=TH
                bool is_4gram = ((lane & 2) == 0);
                bool is_alt = ((lane & 1) == 1);
                u16 cand_pos = EMPTY_POS;
                if (!is_4gram || pos >= 3) {
                    u32 packed = 0xFFFFFFFFu;
                    if (stream_id == 0) {
                        packed = is_4gram ? ht_raw_4[hash4(c3, c2, c1, c0, 2047u)] : ht_raw_2[hash2(c1, c0, 2047u)];
                    } else if (stream_id == 1) {
                        packed = is_4gram ? ht_tu_4[hash4(c3, c2, c1, c0, 2047u)] : ht_tu_2[hash2(c1, c0, 2047u)];
                    } else {
                        packed = is_4gram ? ht_th_4[hash4(c3, c2, c1, c0, 1023u)] : ht_th_2[hash2(c1, c0, 1023u)];
                    }
                    cand_pos = is_alt ? (u16)(packed >> 16) : (u16)(packed & 0xFFFFu);
                }

                if (cand_pos != EMPTY_POS) {
                    int p = (int)cand_pos;
                    if (stream_id == 0) {
                        if (p >= 2 && p <= pos && (int)ids_flat[g_start + p - 1] == c0 && (int)ids_flat[g_start + p - 2] == c1) {
                            int ml = 2;
                            int lim = (p < max_back) ? p : max_back;
                            while (ml < lim && (int)ids_flat[g_start + p - 1 - ml] == s_raw_win[(pos - ml) & (MAX_EXT - 1)]) {
                                ml++;
                            }
                            if (!is_4gram || ml >= 4) {
                                p_tok = (int)ids_flat[g_start + p];
                                p_ml = ml;
                                p_dist = pos + 1 - p;
                                p_kind = 0;
                            }
                        }
                    } else {
                        const int* tp = (stream_id == 1) ? tu_tape : th_tape;
                        int tlen = (stream_id == 1) ? tu_cur_len : th_cur_len;
                        if (p >= 2 && p < tlen && tp[p - 1] == c0 && tp[p - 2] == c1) {
                            int ml = 2;
                            int lim = (p < max_back) ? p : max_back;
                            while (ml < lim && tp[p - 1 - ml] == s_raw_win[(pos - ml) & (MAX_EXT - 1)]) {
                                ml++;
                            }
                            if (!is_4gram || ml >= 4) {
                                p_tok = tp[p];
                                p_ml = ml;
                                p_dist = tlen - p;
                                p_kind = stream_id;
                            }
                        }
                    }
                }
            } else if (lane < 12 + NUM_CURSORS) {
                int ci_slot = lane - 12;
                int ck = cur_kind[ci_slot];
                int ci = cur_idx[ci_slot];
                int cr = cur_rlen[ci_slot];
                int ce = cur_ed[ci_slot];
                if (ck != 0) {
                    const int* tp = (ck == 1) ? tu_tape : th_tape;
                    int tlen = (ck == 1) ? tu_cur_len : th_cur_len;
                    if (ci < tlen) {
                        p_tok = tp[ci];
                        p_ml = (ce == 0) ? cr : ((cr > 2) ? (cr - 1) : 2);
                        p_dist = tlen - ci;
                        p_kind = 3;
                    }
                }
            } else if (lane == 18 && pos >= 2) {
                u16 cp = ht_can_3[hash3(can2, can1, can0, 2047u)];
                if (cp != EMPTY_POS) {
                    int p = (int)cp;
                    if (p >= 3 && p <= pos
                        && canon_lut[(int)ids_flat[g_start + p - 1]] == can0
                        && canon_lut[(int)ids_flat[g_start + p - 2]] == can1
                        && canon_lut[(int)ids_flat[g_start + p - 3]] == can2) {
                        int raw_tok = (int)ids_flat[g_start + p];
                        p_tok = raw_tok;
                        p_ml = 3;
                        p_dist = pos + 1 - p;
                        p_kind = 4;
                        int cj = phi_lut[raw_tok];
                        if (cj >= 0 && cj != raw_tok) {
                            conj_tok_18 = cj;
                        }
                    }
                }
            }
        }

        // Broadcast lane 18 conjugate proposal to lane 19 in registers
        int cj_from_18 = __shfl_sync(0xFFFFFFFFu, conj_tok_18, 18);
        int dist_from_18 = __shfl_sync(0xFFFFFFFFu, p_dist, 18);
        if (lane == 19 && cj_from_18 >= 0) {
            p_tok = cj_from_18;
            p_ml = 3;
            p_dist = dist_from_18;
            p_kind = 4;
        }

        // Seed shadow cursor from primary TU (lanes 4, 6) or TH (lanes 8, 10) via warp shuffles
        int ml4  = __shfl_sync(0xFFFFFFFFu, p_ml, 4);
        int tok4 = __shfl_sync(0xFFFFFFFFu, p_tok, 4);
        int dst4 = __shfl_sync(0xFFFFFFFFu, p_dist, 4);
        int ml6  = __shfl_sync(0xFFFFFFFFu, p_ml, 6);
        int tok6 = __shfl_sync(0xFFFFFFFFu, p_tok, 6);
        int dst6 = __shfl_sync(0xFFFFFFFFu, p_dist, 6);
        int ml8  = __shfl_sync(0xFFFFFFFFu, p_ml, 8);
        int tok8 = __shfl_sync(0xFFFFFFFFu, p_tok, 8);
        int dst8 = __shfl_sync(0xFFFFFFFFu, p_dist, 8);
        int ml10 = __shfl_sync(0xFFFFFFFFu, p_ml, 10);
        int tok10 = __shfl_sync(0xFFFFFFFFu, p_tok, 10);
        int dst10 = __shfl_sync(0xFFFFFFFFu, p_dist, 10);
        if (lane == 3) {
            int s_ml0  = (ml4 >= 3) ? ml4 : ml6;
            int s_tok0 = (ml4 >= 3) ? tok4 : tok6;
            int s_dst0 = (ml4 >= 3) ? dst4 : dst6;
            if (s_ml0 >= 3 && s_tok0 >= 0) {
                int next_p = tu_cur_len - s_dst0;
                bool dup = false;
                int free_slot = -1;
                for (int c = 0; c < NUM_CURSORS; c++) {
                    if (cur_kind[c] == 1 && cur_idx[c] == next_p) { dup = true; break; }
                    if (cur_kind[c] == 0 && free_slot < 0) free_slot = c;
                }
                if (!dup && free_slot >= 0) {
                    cur_kind[free_slot] = 1; cur_idx[free_slot] = next_p; cur_rlen[free_slot] = s_ml0; cur_ed[free_slot] = 0;
                }
            }
            int s_ml1  = (ml8 >= 3) ? ml8 : ml10;
            int s_tok1 = (ml8 >= 3) ? tok8 : tok10;
            int s_dst1 = (ml8 >= 3) ? dst8 : dst10;
            if (s_ml1 >= 3 && s_tok1 >= 0) {
                int next_p = th_cur_len - s_dst1;
                bool dup = false;
                int free_slot = -1;
                for (int c = 0; c < NUM_CURSORS; c++) {
                    if (cur_kind[c] == 2 && cur_idx[c] == next_p) { dup = true; break; }
                    if (cur_kind[c] == 0 && free_slot < 0) free_slot = c;
                }
                if (!dup && free_slot >= 0) {
                    cur_kind[free_slot] = 2; cur_idx[free_slot] = next_p; cur_rlen[free_slot] = s_ml1; cur_ed[free_slot] = 0;
                }
            }
        }

        // 5. Warp-parallel register top-8 deduplicated ranking + feature aggregation (ZERO SMEM, ZERO syncwarp, ZERO log2f!)
        const int bonus = (p_kind == 1) ? 3 : ((p_kind == 0) ? 2 : ((p_kind == 2 || p_kind == 3) ? 1 : 0));
        const int base_key = ((p_ml * 4 + bonus) << 5) | (31 - lane);
        const u32 my_md = ((u32)p_ml << 16) | (u32)(p_dist & 0xFFFF);
        bool active = (p_tok >= 0);

        int my_sel_id = -1;
        float my_f0 = 0.0f, my_f1 = 0.0f, my_f2 = 0.0f, my_f3 = 0.0f;

        for (int k = 0; k < 8; k++) {
            int mx = active ? base_key : -1;
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            if (mx < 0) break;

            int win_lane = 31 - (mx & 31);
            int ctok = __shfl_sync(0xFFFFFFFFu, p_tok, win_lane);
            bool match = (p_tok == ctok);
            u32 m_mask = __ballot_sync(0xFFFFFFFFu, match);
            if (match) active = false;

            int ml_raw = 0, ml_tu = 0, ml_th_cur = 0, min_dist = 65535;
            for (u32 tm = m_mask; tm != 0u; tm &= (tm - 1u)) {
                int l = __ffs(tm) - 1;
                u32 md = __shfl_sync(0xFFFFFFFFu, my_md, l);
                int ml = (int)(md >> 16);
                int dist = (int)(md & 0xFFFFu);
                if (l < 4) {
                    if (ml > ml_raw) ml_raw = ml;
                } else if (l < 8) {
                    if (ml > ml_tu) ml_tu = ml;
                } else {
                    if (ml > ml_th_cur) ml_th_cur = ml;
                }
                if (dist < min_dist) min_dist = dist;
            }
            if (lane == k) {
                int n_agree = (int)((m_mask & 0x0000Fu) != 0u)
                            + (int)((m_mask & 0x000F0u) != 0u)
                            + (int)((m_mask & 0x00F00u) != 0u)
                            + (int)((m_mask & 0x3F000u) != 0u)
                            + (int)((m_mask & 0xC0000u) != 0u);
                my_sel_id = ctok;
                my_f0 = fast_log2_feat(ml_raw, s_log2_lut);
                my_f1 = fast_log2_feat(ml_tu, s_log2_lut);
                my_f2 = fast_log2_feat(ml_th_cur, s_log2_lut);
                my_f3 = 0.2f * (float)n_agree + 0.5f / (1.0f + (float)min_dist * (1.0f / 2048.0f));
            }
        }

        if (lane < 8) {
            out_cands[gpos * 8 + lane] = my_sel_id;
        }
        int src_k = lane >> 2;
        int sub_f = lane & 3;
        float f0 = __shfl_sync(0xFFFFFFFFu, my_f0, src_k);
        float f1 = __shfl_sync(0xFFFFFFFFu, my_f1, src_k);
        float f2 = __shfl_sync(0xFFFFFFFFu, my_f2, src_k);
        float f3 = __shfl_sync(0xFFFFFFFFu, my_f3, src_k);
        float fout = (sub_f == 0) ? f0 : ((sub_f == 1) ? f1 : ((sub_f == 2) ? f2 : f3));
        out_feats[gpos * 32 + lane] = __float2bfloat16(fout);
        __syncwarp();
    }
}
"""


def get_dual_stream_scanner_kernel():
    """Compiles and caches the warp-synchronous 44 KiB SMEM 4-stream + cursor NVRTC kernel."""
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _SCANNER_KERNEL_CACHE:
        return _SCANNER_KERNEL_CACHE[dev_idx]
    try:
        inc_dirs = CK._ensure_cuda_include_dirs()
        cc = "90" if major >= 9 else f"{major}0"
        decls = f"constexpr int MAX_TAPE_LIM = {MAX_TAPE_TOKS};\n"
        kern = torch.cuda._compile_kernel(
            decls + _DUAL_STREAM_SCANNER_CUDA_SRC,
            "dual_stream_ppm_cursor_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo"],
        )
        _SCANNER_KERNEL_CACHE[dev_idx] = kern
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] DualStream NVRTC scanner fallback to CPU: {exc}", flush=True)
        _SCANNER_KERNEL_CACHE[dev_idx] = None
    return _SCANNER_KERNEL_CACHE[dev_idx]


def rfc8259_escape_bytes_fast(raw_bytes: bytes) -> bytes:
    """Exact RFC-8259 JSON string body escaping (matching `json.dumps(s)[1:-1]` on UTF-8 bytes)."""
    out = raw_bytes.replace(b"\\", b"\\\\").replace(b'"', b'\\"')
    out = out.replace(b"\n", b"\\n").replace(b"\r", b"\\r").replace(b"\t", b"\\t")
    out = out.replace(b"\x08", b"\\b").replace(b"\x0c", b"\\f")
    return out


class DualStreamTables:
    """Precomputed lookup tables for causal dual-stream transduction and candidate token metadata."""

    def __init__(self, tok, vocab_size: int, canon_np: np.ndarray, phi_np: np.ndarray, bos_id: int, eos_id: int):
        self.tok = tok
        self.vocab_size = int(vocab_size)
        self.is_custom = hasattr(tok, "_enc") and hasattr(tok, "pb")
        self.bos_id = int(bos_id) if bos_id is not None else -1
        self.eos_id = int(eos_id)

        pb_list = [b""] * vocab_size
        is_delim = np.zeros(vocab_size, dtype=np.float32)
        byte_len_norm = np.zeros(vocab_size, dtype=np.float32)

        if self.is_custom:
            sp = dict(tok.special_tokens)
            sp_ids = set(sp.values())
            for i in range(min(vocab_size, len(tok.pb))):
                if i not in sp_ids:
                    b = tok.pb[i]
                    pb_list[i] = b
                    byte_len_norm[i] = min(1.0, len(b) / 8.0)
                    if b'"' in b or b"}" in b or b"\n" in b or b"\\n" in b:
                        is_delim[i] = 1.0
            self.tr_open = int(sp.get("<tool_response>", -2))
            self.tr_close = int(sp.get("</tool_response>", -2))
            self.th_open = int(sp.get("<think>", -2))
            self.th_close = int(sp.get("</think>", -2))
            self.sh_id = int(sp.get("<|start_header_id|>", -2))
            self.eh_id = int(sp.get("<|end_header_id|>", -2))
            self.eot_id = int(sp.get("<|eot_id|>", -2))
            self.user_toks = tuple(int(x) for x in tok._enc.encode_ordinary("user"))
            self.asst_toks = tuple(int(x) for x in tok._enc.encode_ordinary("assistant"))
        else:
            for i in range(vocab_size):
                try:
                    s = tok.decode([i], skip_special_tokens=True)
                    b = s.encode("utf-8", errors="ignore")
                except Exception:
                    b = b""
                pb_list[i] = b
                byte_len_norm[i] = min(1.0, len(b) / 8.0)
                if b'"' in b or b"}" in b or b"\n" in b or b"\\n" in b:
                    is_delim[i] = 1.0
            def _sid(tag):
                tid = tok.token_to_id(tag) if hasattr(tok, "token_to_id") else None
                return int(tid) if tid is not None else -2
            self.tr_open = _sid("<tool_response>")
            self.tr_close = _sid("</tool_response>")
            self.th_open = _sid("<think>")
            self.th_close = _sid("</think>")
            self.sh_id = _sid("<|start_header_id|>")
            self.eh_id = _sid("<|end_header_id|>")
            self.eot_id = _sid("<|eot_id|>")
            self.user_toks = tuple(int(x) for x in tok.encode("user", add_special_tokens=False).ids)
            self.asst_toks = tuple(int(x) for x in tok.encode("assistant", add_special_tokens=False).ids)

        self.pb_list = pb_list
        self.canon_np = np.asarray(canon_np, dtype=np.int32)
        self.phi_np = np.asarray(phi_np, dtype=np.int32)
        self.tok_meta_np = np.stack([is_delim, byte_len_norm], axis=-1)  # [V, 2]

        is_b = np.zeros(vocab_size + 1, dtype=bool)
        for tid in (self.bos_id, self.eos_id, self.tr_open, self.tr_close, self.th_open, self.th_close, self.sh_id, self.eh_id, self.eot_id):
            if 0 <= tid < vocab_size:
                is_b[tid] = True
        self.is_boundary_lut = is_b
        self._gpu_cache = {}

    def gpu_luts(self, device: torch.device):
        key = device
        if key not in self._gpu_cache:
            self._gpu_cache[key] = (
                torch.from_numpy(self.canon_np).to(device=device, dtype=torch.int32),
                torch.from_numpy(self.phi_np).to(device=device, dtype=torch.int32),
            )
        return self._gpu_cache[key]


def extract_causal_transduced_batch(ids_flat_np: np.ndarray, cu_np: np.ndarray, tbl: DualStreamTables):
    """
    Strictly causal, zero-lookahead completed-block extractor across all `S` document segments `[cu[s], cu[s+1])`.
    Every state transition at index `i` inspects ONLY `seg[0 : i + 1]`.
    """
    S = len(cu_np) - 1
    pb = tbl.pb_list
    is_b = tbl.is_boundary_lut
    bos_id, eos_id = tbl.bos_id, tbl.eos_id
    tr_open, tr_close = tbl.tr_open, tbl.tr_close
    th_open, th_close = tbl.th_open, tbl.th_close
    sh_id, eh_id, eot_id = tbl.sh_id, tbl.eh_id, tbl.eot_id
    u_toks, a_toks = tbl.user_toks, tbl.asst_toks
    u_len, a_len = len(u_toks), len(a_toks)

    raw_strs = []
    raw_meta = []  # (seg_idx, avail_pos, kind)

    for s in range(S):
        g0 = int(cu_np[s])
        g1 = int(cu_np[s + 1])
        if g1 - g0 < 3:
            continue
        seg = ids_flat_np[g0:g1]
        b_hits = np.flatnonzero(is_b[np.clip(seg, 0, tbl.vocab_size)])
        if len(b_hits) == 0:
            continue

        b_start = 0
        last_sh = -1
        role = 0  # 0=other, 1=user, 2=asst
        for idx_pos in b_hits:
            i = int(idx_pos)
            tid = int(seg[i])
            if tid == eos_id or tid == bos_id:
                b_start = i + 1
                last_sh = -1
                role = 0
            elif tid == sh_id:
                last_sh = i
            elif tid == eh_id:
                # Purely backward-looking check on seg[last_sh + 1 : i]
                if last_sh >= 0 and (i - last_sh - 1) == u_len and tuple(int(x) for x in seg[last_sh + 1 : i]) == u_toks:
                    role = 1
                elif last_sh >= 0 and (i - last_sh - 1) == a_len and tuple(int(x) for x in seg[last_sh + 1 : i]) == a_toks:
                    role = 2
                else:
                    role = 0
                b_start = i + 1
                last_sh = -1
            elif tid == tr_open or tid == th_open:
                b_start = i + 1
            elif tid == tr_close:
                if i > b_start:
                    rb = GUTTER_BYTES_RE.sub(b"", b"".join(pb[int(x)] for x in seg[b_start:i]))
                    esc = rfc8259_escape_bytes_fast(rb).decode("utf-8", errors="ignore")
                    if len(esc) >= 2:
                        raw_strs.append(esc)
                        raw_meta.append((s, i, 1))
                b_start = i + 1
            elif tid == th_close:
                if i > b_start:
                    rb = b"".join(pb[int(x)] for x in seg[b_start:i])
                    esc = rfc8259_escape_bytes_fast(rb).decode("utf-8", errors="ignore")
                    if len(esc) >= 2:
                        raw_strs.append(esc)
                        raw_meta.append((s, i, 2))
                b_start = i + 1
            elif tid == eot_id:
                if role == 1 and i > b_start:
                    rb = GUTTER_BYTES_RE.sub(b"", b"".join(pb[int(x)] for x in seg[b_start:i]))
                    esc = rfc8259_escape_bytes_fast(rb).decode("utf-8", errors="ignore")
                    if len(esc) >= 2:
                        raw_strs.append(esc)
                        raw_meta.append((s, i, 1))
                role = 0
                b_start = i + 1

    seg_blk_off = np.zeros(S + 1, dtype=np.int32)
    tu_seg_off = np.zeros(S + 1, dtype=np.int32)
    th_seg_off = np.zeros(S + 1, dtype=np.int32)

    if not raw_strs:
        z_i32 = np.zeros(1, dtype=np.int32)
        return seg_blk_off, z_i32, z_i32, z_i32, z_i32, tu_seg_off, z_i32, th_seg_off, z_i32

    if tbl.is_custom:
        enc_all = tbl.tok._enc.encode_ordinary_batch(raw_strs)
    else:
        enc_all = [x.ids for x in tbl.tok.encode_batch(raw_strs, add_special_tokens=False)]

    # Organize per segment in strictly ascending `avail_pos`
    per_seg_blks = [[] for _ in range(S)]
    tu_chunks = [[] for _ in range(S)]
    th_chunks = [[] for _ in range(S)]
    tu_lens = [0] * S
    th_lens = [0] * S

    for (s, avail, kind), bt in zip(raw_meta, enc_all):
        blen = len(bt)
        if blen < 2:
            continue
        if kind == 1:
            if tu_lens[s] >= MAX_TAPE_TOKS:
                continue
            if tu_lens[s] + blen > MAX_TAPE_TOKS:
                bt = bt[: MAX_TAPE_TOKS - tu_lens[s]]
                blen = len(bt)
            bs = tu_lens[s]
            be = bs + blen
            tu_lens[s] = be
            tu_chunks[s].append(np.asarray(bt, dtype=np.int32))
            per_seg_blks[s].append((avail, 1, bs, be))
        else:
            if th_lens[s] >= MAX_TAPE_TOKS:
                continue
            if th_lens[s] + blen > MAX_TAPE_TOKS:
                bt = bt[: MAX_TAPE_TOKS - th_lens[s]]
                blen = len(bt)
            bs = th_lens[s]
            be = bs + blen
            th_lens[s] = be
            th_chunks[s].append(np.asarray(bt, dtype=np.int32))
            per_seg_blks[s].append((avail, 2, bs, be))

    blk_avail_l, blk_kind_l, blk_start_l, blk_end_l = [], [], [], []
    flat_tu_l, flat_th_l = [], []
    for s in range(S):
        seg_blk_off[s + 1] = seg_blk_off[s] + len(per_seg_blks[s])
        tu_seg_off[s + 1] = tu_seg_off[s] + tu_lens[s]
        th_seg_off[s + 1] = th_seg_off[s] + th_lens[s]
        for avail, kind, bs, be in per_seg_blks[s]:
            blk_avail_l.append(avail)
            blk_kind_l.append(kind)
            blk_start_l.append(bs)
            blk_end_l.append(be)
        if tu_chunks[s]:
            flat_tu_l.extend(tu_chunks[s])
        if th_chunks[s]:
            flat_th_l.extend(th_chunks[s])

    z_i32 = np.zeros(1, dtype=np.int32)
    blk_avail = np.asarray(blk_avail_l, dtype=np.int32) if blk_avail_l else z_i32
    blk_kind = np.asarray(blk_kind_l, dtype=np.int32) if blk_kind_l else z_i32
    blk_start = np.asarray(blk_start_l, dtype=np.int32) if blk_start_l else z_i32
    blk_end = np.asarray(blk_end_l, dtype=np.int32) if blk_end_l else z_i32
    tu_flat = np.concatenate(flat_tu_l) if flat_tu_l else z_i32
    th_flat = np.concatenate(flat_th_l) if flat_th_l else z_i32
    return seg_blk_off, blk_avail, blk_kind, blk_start, blk_end, tu_seg_off, tu_flat, th_seg_off, th_flat


def _hash2_py(a: int, b: int, mask: int) -> int:
    h = (((a + 1) * 2654435761) ^ ((b + 1) * 2246822519)) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & mask)


def _hash3_py(a: int, b: int, c: int, mask: int) -> int:
    h = (((a + 1) * 2654435761) ^ ((b + 1) * 2246822519) ^ ((c + 1) * 3266489917)) & 0xFFFFFFFF
    return ((h ^ (h >> 15)) & mask)


def _hash4_py(a: int, b: int, c: int, d: int, mask: int) -> int:
    h = (
        ((a + 1) * 2654435761)
        ^ ((b + 1) * 2246822519)
        ^ ((c + 1) * 3266489917)
        ^ ((d + 1) * 668265263)
    ) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & mask)


def _cpu_scan_segments(
    ids_flat_np: np.ndarray,
    cu_np: np.ndarray,
    seg_blk_off: np.ndarray,
    blk_avail: np.ndarray,
    blk_kind: np.ndarray,
    blk_start: np.ndarray,
    blk_end: np.ndarray,
    tu_seg_off: np.ndarray,
    tu_flat: np.ndarray,
    th_seg_off: np.ndarray,
    th_flat: np.ndarray,
    canon_lut: np.ndarray,
    phi_lut: np.ndarray,
):
    """Bit-identical pure-Python/NumPy reference of `dual_stream_ppm_cursor_kernel` for CPU smoke & causality tests."""
    N = len(ids_flat_np)
    S = len(cu_np) - 1
    out_cands = np.full((N, 8), -1, dtype=np.int32)
    out_feats = np.zeros((N, 32), dtype=np.float32)

    EMPTY = 0xFFFF
    inv_6 = 1.0 / 6.0

    for seg_id in range(S):
        g_start = int(cu_np[seg_id])
        g_end = int(cu_np[seg_id + 1])
        seg_len = g_end - g_start
        if seg_len <= 0:
            continue
        seg = ids_flat_np[g_start:g_end].tolist()
        tu_tape = tu_flat[int(tu_seg_off[seg_id]) : int(tu_seg_off[seg_id + 1])].tolist()
        th_tape = th_flat[int(th_seg_off[seg_id]) : int(th_seg_off[seg_id + 1])].tolist()
        bp = int(seg_blk_off[seg_id])
        b_end_idx = int(seg_blk_off[seg_id + 1])

        ht_raw_4 = [0xFFFFFFFF] * 2048
        ht_raw_2 = [0xFFFFFFFF] * 2048
        ht_tu_4 = [0xFFFFFFFF] * 2048
        ht_tu_2 = [0xFFFFFFFF] * 2048
        ht_th_4 = [0xFFFFFFFF] * 1024
        ht_th_2 = [0xFFFFFFFF] * 1024
        ht_can_3 = [EMPTY] * 2048

        cursors = []  # (ck, ci, cr, ce) up to 6
        tu_cur_len = 0
        th_cur_len = 0

        for pos in range(seg_len):
            gpos = g_start + pos
            obs = int(seg[pos])

            # 1. Insert newly observed `obs`
            if 2 <= pos < 65534:
                r1, r2 = int(seg[pos - 1]), int(seg[pos - 2])
                idx2 = _hash2_py(r2, r1, 2047)
                old2 = ht_raw_2[idx2]
                p0 = old2 & 0xFFFF
                if p0 != EMPTY and seg[p0] == obs:
                    ht_raw_2[idx2] = (old2 & 0xFFFF0000) | pos
                else:
                    ht_raw_2[idx2] = (p0 << 16) | pos
                if pos >= 3:
                    r3 = int(seg[pos - 3])
                    ht_can_3[_hash3_py(int(canon_lut[r3]), int(canon_lut[r2]), int(canon_lut[r1]), 2047)] = pos
                    if pos >= 4:
                        r4 = int(seg[pos - 4])
                        idx4 = _hash4_py(r4, r3, r2, r1, 2047)
                        old4 = ht_raw_4[idx4]
                        p0 = old4 & 0xFFFF
                        if p0 != EMPTY and seg[p0] == obs:
                            ht_raw_4[idx4] = (old4 & 0xFFFF0000) | pos
                        else:
                            ht_raw_4[idx4] = (p0 << 16) | pos

            # 2. Advance shadow cursors
            new_c = []
            for ck, ci, cr, ce in cursors:
                tp = tu_tape if ck == 1 else th_tape
                tlen = tu_cur_len if ck == 1 else th_cur_len
                if ci < tlen:
                    if tp[ci] == obs:
                        if len(new_c) < 6:
                            new_c.append((ck, ci + 1, cr + 1, 0))
                    elif ce == 0 and cr >= 3:
                        if ci + 1 < tlen and len(new_c) < 6:
                            new_c.append((ck, ci + 1, cr, 1))
                        if len(new_c) < 6:
                            new_c.append((ck, ci, cr, 1))
                        if ci + 2 < tlen and tp[ci + 1] == obs and len(new_c) < 6:
                            new_c.append((ck, ci + 2, cr + 1, 0))
            cursors = new_c

            # 3. Flush completed blocks closing AT `pos`
            while bp < b_end_idx and int(blk_avail[bp]) <= pos:
                if int(blk_avail[bp]) == pos:
                    bkind = int(blk_kind[bp])
                    bs = int(blk_start[bp])
                    be = min(int(blk_end[bp]), MAX_TAPE_TOKS)
                    if bkind == 1:
                        for j in range(bs + 2, be):
                            idx2 = _hash2_py(tu_tape[j - 2], tu_tape[j - 1], 2047)
                            old2 = ht_tu_2[idx2]
                            p0 = old2 & 0xFFFF
                            ht_tu_2[idx2] = ((old2 & 0xFFFF0000) | j) if (p0 != EMPTY and tu_tape[p0] == tu_tape[j]) else ((p0 << 16) | j)
                            if j - bs >= 4:
                                idx4 = _hash4_py(tu_tape[j - 4], tu_tape[j - 3], tu_tape[j - 2], tu_tape[j - 1], 2047)
                                old4 = ht_tu_4[idx4]
                                p0 = old4 & 0xFFFF
                                ht_tu_4[idx4] = ((old4 & 0xFFFF0000) | j) if (p0 != EMPTY and tu_tape[p0] == tu_tape[j]) else ((p0 << 16) | j)
                        if be > tu_cur_len:
                            tu_cur_len = be
                    elif bkind == 2:
                        for j in range(bs + 2, be):
                            idx2 = _hash2_py(th_tape[j - 2], th_tape[j - 1], 1023)
                            old2 = ht_th_2[idx2]
                            p0 = old2 & 0xFFFF
                            ht_th_2[idx2] = ((old2 & 0xFFFF0000) | j) if (p0 != EMPTY and th_tape[p0] == th_tape[j]) else ((p0 << 16) | j)
                            if j - bs >= 4:
                                idx4 = _hash4_py(th_tape[j - 4], th_tape[j - 3], th_tape[j - 2], th_tape[j - 1], 1023)
                                old4 = ht_th_4[idx4]
                                p0 = old4 & 0xFFFF
                                ht_th_4[idx4] = ((old4 & 0xFFFF0000) | j) if (p0 != EMPTY and th_tape[p0] == th_tape[j]) else ((p0 << 16) | j)
                        if be > th_cur_len:
                            th_cur_len = be
                bp += 1

            # 4. Evaluate 20 proposal slots
            prop_tok = [-1] * 20
            prop_ml = [0] * 20
            prop_dist = [65535] * 20
            prop_kind = [0] * 20

            if pos >= 1:
                c0 = obs
                c1 = int(seg[pos - 1])
                c2 = int(seg[pos - 2]) if pos >= 2 else -1
                c3 = int(seg[pos - 3]) if pos >= 3 else -1
                max_back = min(pos + 1, MAX_MATCH_EXT)

                for lane in range(12):
                    s_id = lane >> 2
                    is_4 = (lane & 2) == 0
                    is_alt = (lane & 1) == 1
                    if is_4 and pos < 3:
                        continue
                    if s_id == 0:
                        pk = ht_raw_4[_hash4_py(c3, c2, c1, c0, 2047)] if is_4 else ht_raw_2[_hash2_py(c1, c0, 2047)]
                    elif s_id == 1:
                        pk = ht_tu_4[_hash4_py(c3, c2, c1, c0, 2047)] if is_4 else ht_tu_2[_hash2_py(c1, c0, 2047)]
                    else:
                        pk = ht_th_4[_hash4_py(c3, c2, c1, c0, 1023)] if is_4 else ht_th_2[_hash2_py(c1, c0, 1023)]
                    cp = (pk >> 16) if is_alt else (pk & 0xFFFF)
                    if cp == EMPTY:
                        continue
                    if s_id == 0:
                        if 2 <= cp <= pos and seg[cp - 1] == c0 and seg[cp - 2] == c1:
                            ml = 2
                            lim = min(cp, max_back)
                            while ml < lim and seg[cp - 1 - ml] == seg[pos - ml]:
                                ml += 1
                            if not is_4 or ml >= 4:
                                prop_tok[lane] = seg[cp]
                                prop_ml[lane] = ml
                                prop_dist[lane] = pos + 1 - cp
                                prop_kind[lane] = 0
                    else:
                        tp = tu_tape if s_id == 1 else th_tape
                        tlen = tu_cur_len if s_id == 1 else th_cur_len
                        if 2 <= cp < tlen and tp[cp - 1] == c0 and tp[cp - 2] == c1:
                            ml = 2
                            lim = min(cp, max_back)
                            while ml < lim and tp[cp - 1 - ml] == seg[pos - ml]:
                                ml += 1
                            if not is_4 or ml >= 4:
                                prop_tok[lane] = tp[cp]
                                prop_ml[lane] = ml
                                prop_dist[lane] = tlen - cp
                                prop_kind[lane] = s_id

                for c_idx_slot, (ck, ci, cr, ce) in enumerate(cursors):
                    tp = tu_tape if ck == 1 else th_tape
                    tlen = tu_cur_len if ck == 1 else th_cur_len
                    if ci < tlen:
                        ln = 12 + c_idx_slot
                        prop_tok[ln] = tp[ci]
                        prop_ml[ln] = cr if ce == 0 else max(2, cr - 1)
                        prop_dist[ln] = tlen - ci
                        prop_kind[ln] = 3

                if pos >= 2:
                    cp = ht_can_3[_hash3_py(int(canon_lut[c2]), int(canon_lut[c1]), int(canon_lut[c0]), 2047)]
                    if cp != EMPTY and 3 <= cp <= pos:
                        if (
                            canon_lut[seg[cp - 1]] == canon_lut[c0]
                            and canon_lut[seg[cp - 2]] == canon_lut[c1]
                            and canon_lut[seg[cp - 3]] == canon_lut[c2]
                        ):
                            rt = seg[cp]
                            prop_tok[18] = rt
                            prop_ml[18] = 3
                            prop_dist[18] = pos + 1 - cp
                            prop_kind[18] = 4
                            ct = int(phi_lut[rt])
                            if ct >= 0 and ct != rt:
                                prop_tok[19] = ct
                                prop_ml[19] = 3
                                prop_dist[19] = pos + 1 - cp
                                prop_kind[19] = 4

            # Seed shadow cursor
            sl_tu = 4 if prop_ml[4] >= 3 else 6
            sl_th = 8 if prop_ml[8] >= 3 else 10
            for si, sl in enumerate((sl_tu, sl_th)):
                ml = prop_ml[sl]
                if ml >= 3 and prop_tok[sl] >= 0 and len(cursors) < 6:
                    skind = 1 if si == 0 else 2
                    tlen = tu_cur_len if skind == 1 else th_cur_len
                    next_p = tlen - prop_dist[sl]
                    if not any(ck == skind and ci == next_p for ck, ci, _, _ in cursors):
                        cursors.append((skind, next_p, ml, 0))

            # 5. Deduplicate & rank top 8
            sel = []
            used_mask = 0
            for k in range(8):
                best_l = -1
                best_sc = -1
                for l in range(20):
                    if (used_mask & (1 << l)) or prop_tok[l] < 0:
                        continue
                    tok = prop_tok[l]
                    if tok in sel:
                        used_mask |= (1 << l)
                        continue
                    kd = prop_kind[l]
                    bonus = 3 if kd == 1 else (2 if kd == 0 else (1 if kd in (2, 3) else 0))
                    sc = prop_ml[l] * 4 + bonus
                    if sc > best_sc:
                        best_sc = sc
                        best_l = l
                if best_l >= 0:
                    used_mask |= (1 << best_l)
                    ctok = prop_tok[best_l]
                    sel.append(ctok)
                    out_cands[gpos, k] = ctok
                    ml_raw = ml_tu = ml_th_cur = 0
                    min_dist = 65535
                    s_bits = 0
                    for l in range(20):
                        if prop_tok[l] == ctok:
                            kd = prop_kind[l]
                            ml = prop_ml[l]
                            if kd == 0 and ml > ml_raw:
                                ml_raw = ml
                            if kd == 1 and ml > ml_tu:
                                ml_tu = ml
                            if kd in (2, 3, 4) and ml > ml_th_cur:
                                ml_th_cur = ml
                            if prop_dist[l] < min_dist:
                                min_dist = prop_dist[l]
                            s_bits |= (1 << kd)
                    n_agree = bin(s_bits).count("1")
                    out_feats[gpos, 4 * k + 0] = math.log2(1.0 + ml_raw) * inv_6
                    out_feats[gpos, 4 * k + 1] = math.log2(1.0 + ml_tu) * inv_6
                    out_feats[gpos, 4 * k + 2] = math.log2(1.0 + ml_th_cur) * inv_6
                    out_feats[gpos, 4 * k + 3] = 0.2 * n_agree + 0.5 / (1.0 + min_dist / 2048.0)

    return out_cands, out_feats


def scan_dual_stream_batch(
    ids_flat: torch.Tensor,
    ids_flat_np: np.ndarray,
    cu_seqlens: torch.Tensor,
    cu_np: np.ndarray,
    tbl: DualStreamTables,
):
    """
    Computes strictly causal `(cand_ids [N, 8] int32, cand_feats [N, 32] bf16/fp32)` on `ids_flat.device`.
    """
    dev = ids_flat.device
    N = int(ids_flat.numel())
    if N == 0:
        return (
            torch.empty((0, K_CANDS), dtype=torch.int32, device=dev),
            torch.empty((0, N_CAND_FEATS), dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev),
        )

    (
        seg_blk_off,
        blk_avail,
        blk_kind,
        blk_start,
        blk_end,
        tu_seg_off,
        tu_flat,
        th_seg_off,
        th_flat,
    ) = extract_causal_transduced_batch(ids_flat_np, cu_np, tbl)

    kern = get_dual_stream_scanner_kernel() if dev.type == "cuda" else None
    if kern is not None:
        S = len(cu_np) - 1
        canon_gpu, phi_gpu = tbl.gpu_luts(dev)
        out_cands = torch.empty((N, K_CANDS), dtype=torch.int32, device=dev)
        out_feats = torch.empty((N, N_CAND_FEATS), dtype=torch.bfloat16, device=dev)

        # Pack small int32 metadata arrays in one contiguous H2D copy!
        meta_cat = np.concatenate([
            seg_blk_off, blk_avail, blk_kind, blk_start, blk_end,
            tu_seg_off, tu_flat, th_seg_off, th_flat
        ])
        meta_gpu = torch.from_numpy(meta_cat).to(device=dev, dtype=torch.int32, non_blocking=True)
        o0 = 0
        sbo_g = meta_gpu[o0 : o0 + len(seg_blk_off)]; o0 += len(seg_blk_off)
        ba_g = meta_gpu[o0 : o0 + len(blk_avail)]; o0 += len(blk_avail)
        bk_g = meta_gpu[o0 : o0 + len(blk_kind)]; o0 += len(blk_kind)
        bs_g = meta_gpu[o0 : o0 + len(blk_start)]; o0 += len(blk_start)
        be_g = meta_gpu[o0 : o0 + len(blk_end)]; o0 += len(blk_end)
        tuso_g = meta_gpu[o0 : o0 + len(tu_seg_off)]; o0 += len(tu_seg_off)
        tuf_g = meta_gpu[o0 : o0 + len(tu_flat)]; o0 += len(tu_flat)
        thso_g = meta_gpu[o0 : o0 + len(th_seg_off)]; o0 += len(th_seg_off)
        thf_g = meta_gpu[o0 : o0 + len(th_flat)]

        ids_i64 = ids_flat if ids_flat.dtype == torch.int64 else ids_flat.to(torch.int64)
        kern(
            (S, 1, 1),
            (32, 1, 1),
            (
                ids_i64,
                cu_seqlens,
                sbo_g,
                ba_g,
                bk_g,
                bs_g,
                be_g,
                tuso_g,
                tuf_g,
                thso_g,
                thf_g,
                canon_gpu,
                phi_gpu,
                out_cands,
                out_feats,
            ),
        )
        return out_cands, out_feats

    c_np, f_np = _cpu_scan_segments(
        ids_flat_np,
        cu_np,
        seg_blk_off,
        blk_avail,
        blk_kind,
        blk_start,
        blk_end,
        tu_seg_off,
        tu_flat,
        th_seg_off,
        th_flat,
        tbl.canon_np,
        tbl.phi_np,
    )
    f_dt = (
        torch.bfloat16
        if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
        else torch.float32
    )
    return (
        torch.from_numpy(c_np).to(device=dev, dtype=torch.int32),
        torch.from_numpy(f_np).to(device=dev, dtype=f_dt),
    )


def pack_transduced_meta_np(ids_flat_np: np.ndarray, cu_np: np.ndarray, tbl: DualStreamTables):
    """
    Runs strictly causal `extract_causal_transduced_batch` in a background CPU worker thread (zero CUDA calls!)
    and packs all `int32` metadata into `(meta_cat_i32, meta_lens_tuple)`.
    """
    (
        seg_blk_off,
        blk_avail,
        blk_kind,
        blk_start,
        blk_end,
        tu_seg_off,
        tu_flat,
        th_seg_off,
        th_flat,
    ) = extract_causal_transduced_batch(ids_flat_np, cu_np, tbl)
    meta_cat = np.concatenate([
        seg_blk_off, blk_avail, blk_kind, blk_start, blk_end,
        tu_seg_off, tu_flat, th_seg_off, th_flat
    ]).astype(np.int32, copy=False)
    meta_lens = (
        len(seg_blk_off),
        len(blk_avail),
        len(tu_seg_off),
        len(tu_flat),
        len(th_seg_off),
        len(th_flat),
    )
    return meta_cat, meta_lens


def scan_from_packed_meta(
    ids_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    meta_gpu_or_cpu: torch.Tensor,
    meta_lens: tuple,
    tbl: DualStreamTables,
    ids_flat_np: np.ndarray | None = None,
    cu_np: np.ndarray | None = None,
):
    """
    Zero-CPU-overhead GPU launcher using async-DMA'd `meta_gpu_or_cpu` from the background prefetch ring buffer!
    """
    dev = ids_flat.device
    N = int(ids_flat.numel())
    if N == 0:
        return (
            torch.empty((0, K_CANDS), dtype=torch.int32, device=dev),
            torch.empty((0, N_CAND_FEATS), dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32, device=dev),
        )
    n_sbo, n_ba, n_tuso, n_tuf, n_thso, n_thf = meta_lens
    S = n_sbo - 1

    kern = get_dual_stream_scanner_kernel() if dev.type == "cuda" else None
    if kern is not None:
        canon_gpu, phi_gpu = tbl.gpu_luts(dev)
        out_cands = torch.empty((N, K_CANDS), dtype=torch.int32, device=dev)
        out_feats = torch.empty((N, N_CAND_FEATS), dtype=torch.bfloat16, device=dev)
        o0 = 0
        sbo_g = meta_gpu_or_cpu[o0 : o0 + n_sbo]; o0 += n_sbo
        ba_g = meta_gpu_or_cpu[o0 : o0 + n_ba]; o0 += n_ba
        bk_g = meta_gpu_or_cpu[o0 : o0 + n_ba]; o0 += n_ba
        bs_g = meta_gpu_or_cpu[o0 : o0 + n_ba]; o0 += n_ba
        be_g = meta_gpu_or_cpu[o0 : o0 + n_ba]; o0 += n_ba
        tuso_g = meta_gpu_or_cpu[o0 : o0 + n_tuso]; o0 += n_tuso
        tuf_g = meta_gpu_or_cpu[o0 : o0 + n_tuf]; o0 += n_tuf
        thso_g = meta_gpu_or_cpu[o0 : o0 + n_thso]; o0 += n_thso
        thf_g = meta_gpu_or_cpu[o0 : o0 + n_thf]
        ids_i64 = ids_flat if ids_flat.dtype == torch.int64 else ids_flat.to(torch.int64)
        kern(
            (S, 1, 1),
            (32, 1, 1),
            (
                ids_i64, cu_seqlens, sbo_g, ba_g, bk_g, bs_g, be_g,
                tuso_g, tuf_g, thso_g, thf_g, canon_gpu, phi_gpu,
                out_cands, out_feats,
            ),
        )
        return out_cands, out_feats

    m_np = meta_gpu_or_cpu.detach().cpu().numpy()
    o0 = 0
    sbo = m_np[o0 : o0 + n_sbo]; o0 += n_sbo
    ba = m_np[o0 : o0 + n_ba]; o0 += n_ba
    bk = m_np[o0 : o0 + n_ba]; o0 += n_ba
    bs = m_np[o0 : o0 + n_ba]; o0 += n_ba
    be = m_np[o0 : o0 + n_ba]; o0 += n_ba
    tuso = m_np[o0 : o0 + n_tuso]; o0 += n_tuso
    tuf = m_np[o0 : o0 + n_tuf]; o0 += n_tuf
    thso = m_np[o0 : o0 + n_thso]; o0 += n_thso
    thf = m_np[o0 : o0 + n_thf]
    if ids_flat_np is None:
        ids_flat_np = ids_flat.detach().cpu().numpy()
    if cu_np is None:
        cu_np = cu_seqlens.detach().cpu().numpy()
    c_np, f_np = _cpu_scan_segments(
        ids_flat_np, cu_np, sbo, ba, bk, bs, be, tuso, tuf, thso, thf, tbl.canon_np, tbl.phi_np
    )
    f_dt = (
        torch.bfloat16
        if (dev.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST") == "1")
        else torch.float32
    )
    return (
        torch.from_numpy(c_np).to(device=dev, dtype=torch.int32),
        torch.from_numpy(f_np).to(device=dev, dtype=f_dt),
    )


class DualStreamPAQHead(nn.Module):
    """
    Entropy-Calibrated Neural + Statistical PAQ Pointer-Generator Mixture Head.

    Given `h_t` (`[M, D]`), `E_tok` (`[V, D]`), `cand_ids` (`[M, 8]`), `cand_feats` (`[M, 32]`),
    and SMEM-extracted `(lse [M], row_max [M], z_cand [M, 8])`:
      - Computes bilinear pointer verification `<RMSNorm(W_q h_t), RMSNorm(W_k E[c_k])>` (`ptr_dim = 64`),
      - Computes hidden context projections `W_h h_t -> [M, 1 + 8]` and `W_ctx h_t -> [M, 16]` (modulated by candidate features),
      - Feeds `[cand_feats_k (4), ell_cand_k, exp(ell_cand_k), ent_proxy, ptr_dot_k, is_delim_k, byte_len_k]` (`10` features/cand)
        through a lightweight 2-layer SwiGLU/SiLU PAQ mixer to produce `(log_pi_lm, log_pi_cand[0..7])`.
    """

    def __init__(self, hidden_dim: int, vocab_size: int, ptr_dim: int = 64, mlp_dim: int = 64, copy_dropout: float = 0.12):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.vocab_size = int(vocab_size)
        self.ptr_dim = int(ptr_dim)
        self.mlp_dim = int(mlp_dim)
        self.copy_dropout = float(copy_dropout)

        # Neural pointer verification + context state projections (kept small -> zero-copy Adam group!)
        self.w_q_ptr = nn.Linear(hidden_dim, ptr_dim, bias=False)
        self.w_k_ptr = nn.Linear(hidden_dim, ptr_dim, bias=False)
        self.w_ctx = nn.Linear(hidden_dim, 16, bias=True)

        # Per-candidate PAQ feature mixer: 10 candidate features + 16 context features -> mlp_dim -> 1 candidate logit
        self.fc1 = nn.Linear(10 + 16, mlp_dim, bias=True)
        self.fc2 = nn.Linear(mlp_dim, 1, bias=True)
        # Base LM mixture logit from `[ent_proxy, top1_ml, max_exp_ell]` + `ctx` (16 + 3 = 19 -> 1)
        self.fc_lm = nn.Linear(16 + 3, 1, bias=True)

        self.register_buffer("tok_meta", torch.zeros((vocab_size, 2), dtype=torch.float32), persistent=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.w_q_ptr.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_k_ptr.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_ctx.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_ctx.bias)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.fc2.bias, -2.0)  # Start conservative (pi_lm ~ 0.90 at step 0, quickly opens on matches)
        nn.init.zeros_(self.fc_lm.weight)
        nn.init.constant_(self.fc_lm.bias, 0.5)

    @torch.no_grad()
    def set_tok_meta(self, tok_meta_np: np.ndarray):
        n = min(self.vocab_size, len(tok_meta_np))
        self.tok_meta[:n].copy_(torch.from_numpy(tok_meta_np[:n]).to(device=self.tok_meta.device, dtype=torch.float32))

    def compute_log_pi(
        self,
        h: torch.Tensor,            # [M, D]
        emb_weight: torch.Tensor,   # [V, D] (detached for stability/speed or differentiable; detached avoids V-scatter overhead)
        cand_ids: torch.Tensor,     # [M, 8] int32
        cand_feats: torch.Tensor,   # [M, 32] bf16/fp32
        lse: torch.Tensor,          # [M] fp32
        row_max: torch.Tensor,      # [M] fp32
        z_cand: torch.Tensor,       # [M, 8] fp32
    ):
        """Returns `(log_pi_lm [M], log_pi_cand [M, 8], valid_mask [M, 8])` in FP32."""
        M = h.shape[0]
        V = self.vocab_size
        valid = (cand_ids >= 0) & (cand_ids < V)
        c_safe = cand_ids.clamp(min=0, max=V - 1).to(torch.long)

        hf = h.float()
        ctx = F.silu(self.w_ctx(hf))  # [M, 16]

        # Bilinear pointer dot product `<RMSNorm(Q h), RMSNorm(K E[c_k])>`
        q_ptr = F.rms_norm(self.w_q_ptr(hf), (self.ptr_dim,), eps=1e-5)  # [M, P]
        e_cand = emb_weight.detach().index_select(0, c_safe.reshape(-1)).view(M, K_CANDS, -1).float()
        k_ptr = F.rms_norm(self.w_k_ptr(e_cand), (self.ptr_dim,), eps=1e-5)  # [M, 8, P]
        ptr_dot = (q_ptr.unsqueeze(1) * k_ptr).sum(dim=-1) * (1.0 / math.sqrt(self.ptr_dim))  # [M, 8]

        # SMEM-calibrated LM uncertainty + candidate agreement features (detached wrt z_lm!)
        ent_proxy = (lse - row_max).detach().clamp(min=0.0, max=12.0)  # [M]
        ell_cand = (z_cand - lse.unsqueeze(1)).detach().clamp(min=-20.0, max=0.0)  # [M, 8]
        ell_cand = torch.where(valid, ell_cand, torch.full_like(ell_cand, -20.0))
        p_lm_cand = ell_cand.exp()  # [M, 8]

        cf4 = cand_feats.float().view(M, K_CANDS, 4)  # [M, 8, 4]
        t_meta = self.tok_meta.index_select(0, c_safe.reshape(-1)).view(M, K_CANDS, 2)  # [M, 8, 2]

        per_cand_in = torch.cat(
            [
                cf4,
                ell_cand.unsqueeze(-1) * (1.0 / 10.0),
                p_lm_cand.unsqueeze(-1),
                ent_proxy.view(M, 1, 1).expand(M, K_CANDS, 1) * (1.0 / 4.0),
                ptr_dot.unsqueeze(-1),
                t_meta,
                ctx.unsqueeze(1).expand(M, K_CANDS, 16),
            ],
            dim=-1,
        )  # [M, 8, 26]

        s_cand = self.fc2(F.silu(self.fc1(per_cand_in))).squeeze(-1)  # [M, 8]
        # Softbound logits to [-12, +12] so pi_lm >= 1e-6 everywhere
        s_cand = 12.0 * torch.tanh(s_cand * (1.0 / 12.0))
        s_cand = torch.where(valid, s_cand, torch.full_like(s_cand, -1e9))

        top_ml = cf4[:, :, :3].max(dim=-1).values.max(dim=-1).values  # [M]
        max_p_cand = torch.where(valid, p_lm_cand, torch.zeros_like(p_lm_cand)).max(dim=-1).values  # [M]
        lm_in = torch.cat([ctx, ent_proxy.unsqueeze(-1) * 0.25, top_ml.unsqueeze(-1), max_p_cand.unsqueeze(-1)], dim=-1)
        s_lm = 12.0 * torch.tanh(self.fc_lm(lm_in).squeeze(-1) * (1.0 / 12.0))  # [M]

        all_s = torch.cat([s_lm.unsqueeze(1), s_cand], dim=1)  # [M, 9]
        all_log_pi = F.log_softmax(all_s, dim=-1)
        return all_log_pi[:, 0], all_log_pi[:, 1:], valid

    def chunk_loss_and_grad(
        self,
        hc: torch.Tensor,            # [M, D] (detached slice)
        emb_weight: torch.Tensor,    # [V, D]
        cand_ids_c: torch.Tensor,    # [M, 8] int32
        cand_feats_c: torch.Tensor,  # [M, 32]
        tgt_c: torch.Tensor,         # [M] int64
        w_c: torch.Tensor,           # [M] fp32
        a_mask_c: torch.Tensor,      # [M] fp32
        inv_w: torch.Tensor,         # [] fp32
        lse_c: torch.Tensor,         # [M] fp32
        max_c: torch.Tensor,         # [M] fp32
        z_cand_c: torch.Tensor,      # [M, 8] fp32
        z_tgt_c: torch.Tensor,       # [M] fp32
        training: bool = True,
    ):
        """
        Computes exact PAQ mixture NLL, accumulates `self.parameters()` `.grad`, and returns:
          `(w_loss_sum, ta_loss_sum, gamma_lm [M], gh_gate [M, D])`.
        """
        M = hc.shape[0]
        if M == 0:
            z0 = torch.zeros((), device=hc.device, dtype=torch.float32)
            return z0, z0, torch.ones((0,), device=hc.device, dtype=torch.float32), torch.zeros_like(hc)

        valid_tgt = (tgt_c >= 0) & (tgt_c < self.vocab_size)
        w_c = torch.where(valid_tgt, w_c, torch.zeros_like(w_c))
        a_mask_c = torch.where(valid_tgt, a_mask_c, torch.zeros_like(a_mask_c))

        with torch.enable_grad():
            hc_req = hc.detach().requires_grad_(True)
            log_pi_lm, log_pi_cand, valid = self.compute_log_pi(
                hc_req, emb_weight, cand_ids_c, cand_feats_c, lse_c, max_c, z_cand_c
            )
            nll_lm = (lse_c - z_tgt_c).detach()  # [M]
            log_p_lm_tgt = (-nll_lm) + log_pi_lm  # [M]

            hit = valid & (cand_ids_c.to(tgt_c.dtype) == tgt_c.unsqueeze(1))  # [M, 8]
            any_hit = hit.any(dim=-1)  # [M]
            log_p_copy_tgt = torch.where(hit, log_pi_cand, torch.full_like(log_pi_cand, -1e30)).max(dim=-1).values
            nll_mix_raw = torch.where(any_hit, -torch.logaddexp(log_p_lm_tgt, log_p_copy_tgt), -log_p_lm_tgt)

            if training and self.copy_dropout > 0.0:
                drop_mask = torch.rand((M,), device=hc.device) < self.copy_dropout
                nll_eff = torch.where(drop_mask, nll_lm, nll_mix_raw)
                use_mix = any_hit & (~drop_mask)
            else:
                nll_eff = nll_mix_raw
                use_mix = any_hit

            w_loss_sum = (nll_eff * w_c).sum()
            ta_loss_sum = (nll_mix_raw.detach() * a_mask_c).sum()
            scaled_gate_loss = w_loss_sum * inv_w

            params = [p for p in self.parameters() if p.requires_grad]
            grads = torch.autograd.grad(scaled_gate_loss, [hc_req] + params, allow_unused=True)
            gh_gate = grads[0].to(hc.dtype) if grads[0] is not None else torch.zeros_like(hc)
            for p, g in zip(params, grads[1:]):
                if g is not None:
                    if p.grad is None:
                        p.grad = g.detach().to(p.dtype)
                    else:
                        p.grad.add_(g.detach().to(p.dtype))

        gamma_lm = torch.where(
            use_mix,
            torch.sigmoid((log_p_lm_tgt - log_p_copy_tgt).detach()),
            torch.ones_like(nll_lm),
        )
        return w_loss_sum.detach(), ta_loss_sum.detach(), gamma_lm, gh_gate.detach()

    @torch.no_grad()
    def apply_sparse_logit_boost_(
        self,
        logits_chunk: torch.Tensor,  # [M, V] fp32 (modified IN-PLACE!)
        hc: torch.Tensor,            # [M, D]
        emb_weight: torch.Tensor,    # [V, D]
        cand_ids_c: torch.Tensor,    # [M, 8] int32
        cand_feats_c: torch.Tensor,  # [M, 32]
    ):
        """
        Applies the exact O(K=8) log-space logit boost in-place so `log_softmax(logits_chunk)` equals
        `log(pi_lm * P_lm(v) + sum_k pi_k * 1[v == c_k])` for EVERY token `v in [0, V)`!
        """
        M, V = logits_chunk.shape
        if M == 0:
            return logits_chunk
        row_max = logits_chunk.max(dim=-1).values
        lse = row_max + torch.log(torch.exp(logits_chunk - row_max.unsqueeze(1)).sum(dim=-1))
        valid = (cand_ids_c >= 0) & (cand_ids_c < V)
        c_safe = cand_ids_c.clamp(min=0, max=V - 1).to(torch.long)
        z_cand = logits_chunk.gather(1, c_safe)

        log_pi_lm, log_pi_cand, _ = self.compute_log_pi(
            hc, emb_weight, cand_ids_c, cand_feats_c, lse, row_max, z_cand
        )
        # Exact numerically-invincible logaddexp identity:
        # z_tilde[c_k] = lse + logaddexp(z_cand[k] - lse, log_pi_cand[k] - log_pi_lm)
        z_boosted = lse.unsqueeze(1) + torch.logaddexp(
            z_cand - lse.unsqueeze(1),
            log_pi_cand - log_pi_lm.unsqueeze(1),
        )
        # Only overwrite valid distinct candidate slots (zero-sync, zero intra-row collision!)
        for k in range(K_CANDS):
            ck = c_safe[:, k : k + 1]
            cur = logits_chunk.gather(1, ck)
            logits_chunk.scatter_(1, ck, torch.where(valid[:, k : k + 1], z_boosted[:, k : k + 1], cur))
        return logits_chunk


def build_surface_rows(tok, vocab_size: int, canon_np: np.ndarray) -> torch.Tensor:
    """Builds `[V, 3]` compile-away surface/morpheme sharing index rows (Bojanowski et al. 2017; Kim et al. 2016; sr-51 #c6042bf).

    Channel split (`embed_surface_tokens`):
      - `[0 : D//2]`       : private per-token spelling channel (`ids`)
      - `[D//2 : 3*D//4]`  : case/space/escape-normalized lemma (`rows[:, 0]`)
      - `[3*D//4 : 7*D//8]`: digit-masked 3-byte prefix (`rows[:, 1]`)
      - `[7*D//8 : D]`     : digit-masked 3-byte suffix (`rows[:, 2]`)
    """
    V = int(vocab_size)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    if not (hasattr(tok, "pb") and len(tok.pb) > 0):
        return torch.from_numpy(out)
    sp_ids = set(dict(tok.special_tokens).values()) if hasattr(tok, "special_tokens") else set()
    dicts = ({}, {}, {})
    n_pb = min(V, len(tok.pb))
    alnum_re = re.compile(rb"[a-z0-9_]+")
    num_re = re.compile(rb"[0-9]")
    for i in range(n_pb):
        raw = tok.pb[i]
        if not raw or i in sp_ids:
            continue
        k_i = int(canon_np[i]) if i < len(canon_np) else i
        c = tok.pb[k_i] if (0 <= k_i < n_pb and k_i not in sp_ids) else raw
        norm = c.strip(b" ").lower()
        if norm and alnum_re.fullmatch(norm):
            numerical = num_re.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dicts)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed_surface_tokens(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Factorized lookup across disjoint column slices; folds losslessly into `weight` at export (`0.0` diff)."""
    d = weight.shape[1]
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    r_sel = rows.index_select(0, ids.reshape(-1)).view(*ids.shape, 3)
    maps = (ids, r_sel[..., 0], r_sel[..., 1], r_sel[..., 2])
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


def build_pointer_tables(tok, vocab_size: int, canon_np: np.ndarray, num_emissions: int = 4):
    """Builds `(canon_keys [V], emissions [E, V])` for raw, RFC-8259 JSON-escaped, space-toggled,
    and double-escaped/unescaped (`dbl_or_unesc`) Python/regex string-literal token views.
    """
    V = int(vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    dbl_or_unesc = raw.clone()
    keys = torch.as_tensor(canon_np[:V], dtype=torch.long).clone()
    if hasattr(tok, "mergeable_ranks") and hasattr(tok, "pb"):
        mr = tok.mergeable_ranks
        sp_ids = set(dict(tok.special_tokens).values()) if hasattr(tok, "special_tokens") else set()
        n_pb = min(V, len(tok.pb))
        for i in range(n_pb):
            if i in sp_ids:
                continue
            b = tok.pb[i]
            k_i = int(keys[i])
            src = tok.pb[k_i] if (0 <= k_i < n_pb and k_i not in sp_ids) else b
            e = (
                src.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            esc_id = int(mr.get(e, i))
            esc[i] = esc_id
            flip[i] = int(mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i))
            # 4th channel: JSON-escape raw `b` directly (captures Python/regex `\n`, `\"`, `\\` inside `<tool_response>`
            # copied into `str_replace` JSON strings as `\\n`, `\\\"`, `\\\\`), with inverse-JSON `k_i` fallback!
            e_raw = (
                b.replace(b"\\", b"\\\\")
                .replace(b'"', b'\\"')
                .replace(b"\n", b"\\n")
                .replace(b"\r", b"\\r")
                .replace(b"\t", b"\\t")
            )
            dbl_id = mr.get(e_raw, None)
            if dbl_id is not None and int(dbl_id) != esc_id and int(dbl_id) != i:
                dbl_or_unesc[i] = int(dbl_id)
            elif 0 <= k_i < V and k_i not in sp_ids:
                dbl_or_unesc[i] = k_i
            st = src.strip()
            if st:
                keys[i] = int(mr.get(st.lower(), k_i))
    if int(num_emissions) == 3:
        return keys, torch.stack((raw, esc, flip), dim=0)
    return keys, torch.stack((raw, esc, flip, dbl_or_unesc), dim=0)


def call_positions(ids_1d: torch.Tensor, enter_id: int, leave_id: int, eot_id: int, eos_id: int):
    """Strictly causal mask of positions inside an open `<tool_call>...</tool_call>` span within the current doc."""
    if enter_id < 0 or ids_1d.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=ids_1d.device)
    idx = torch.arange(1, ids_1d.numel() + 1, device=ids_1d.device)
    start = torch.where(ids_1d == enter_id, idx, 0).cummax(0).values
    end_m = (ids_1d == leave_id) if leave_id >= 0 else torch.zeros_like(ids_1d, dtype=torch.bool)
    if eot_id >= 0:
        end_m = end_m | (ids_1d == eot_id)
    if eos_id >= 0:
        end_m = end_m | (ids_1d == eos_id)
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


class StackedSessionPointer(nn.Module):
    """
    Document-boundary-safe Delayed-Context Semantic + Multi-Order Contiguous & Skip-1 Gapped Canonical Pointer
    with 4-Channel JSON/Literal Transducer Emissions stacked on top of `(lm_head + DualStreamPAQHead)`
    (Wolpert 1992; Merity et al. 2016; Panthaplackel et al. 2020; sr-45 #75def30/#9434f1c).
    """

    ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(
        self,
        hidden_dim: int,
        canon_keys: torch.Tensor,
        emissions: torch.Tensor,
        ptr_dim: int = 0,
    ):
        super().__init__()
        self.register_buffer("canon", canon_keys.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        n_emit = int(emissions.shape[0])
        self.n_emit = n_emit
        p_dim = int(ptr_dim) if int(ptr_dim) > 0 else (128 if int(hidden_dim) >= 1024 else 64)
        self.ptr_dim = p_dim
        ctrl_hid = 96 if int(hidden_dim) >= 1024 else 64
        self.ctrl_hid = ctrl_hid
        # Controls layout: 6 contiguous orders + 2 skip-1 gapped orders (gap2, gap3) + 1 lag + 1 temp + n_emit priors
        n_ctrl = 10 + n_emit
        self.key = nn.Linear(hidden_dim, p_dim, bias=False)
        self.valkey = nn.Linear(hidden_dim, p_dim, bias=False)
        self.query = nn.Linear(hidden_dim, p_dim, bias=False)
        self.controls = nn.Sequential(nn.Linear(hidden_dim, ctrl_hid), nn.SiLU(), nn.Linear(ctrl_hid, n_ctrl))
        # Features: u_act (ctrl_hid) + lm_top (1) + lm_ent (1) + n_emit*(peak-lse) + 4 (peak & agr for raw & esc)
        n_feat = ctrl_hid + 2 + n_emit + 4
        self.mix = nn.Sequential(nn.Linear(n_feat, 48), nn.SiLU(), nn.Linear(48, 1 + n_emit))
        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.7, 0.5, 0.2, 0.1] + [0.0] * n_emit
        self.controls[-1].bias.data.copy_(torch.tensor(init_ctrl, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        init_mix = [2.2, 0.0, -0.8, -1.6] + ([-2.0] * max(0, n_emit - 3))
        self.mix[-1].bias.data.copy_(torch.tensor(init_mix[: 1 + n_emit], dtype=torch.float32))

    def prepare(self, ids_1d: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor):
        hf = h.float()
        T = ids_1d.numel()
        dk_f = doc_keep.to(hf.dtype)[:, None]
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * dk_f
        z = F.normalize(self.valkey(hf) + prev_k, dim=-1).to(h.dtype)

        doc_id = (~doc_keep).to(torch.int32).cumsum(0)
        seg_start = torch.where(~doc_keep, torch.arange(T, device=ids_1d.device), 0).cummax(0).values
        c = self.canon[ids_1d.clamp(0, self.canon.numel() - 1)]
        hashes = []
        for n in self.ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return z, hashes, self.emissions[:, ids_1d.clamp(0, self.emissions.shape[1] - 1)], doc_id, seg_start

    def forward(self, ids_1d: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm_logits: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, seg_start = state
        T = ids_1d.numel()
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq).float(), dim=-1)
        s = (qp @ keys.float().t()) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=ids_1d.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        seg_len_j = j[None, :] - seg_start[None, :]
        seg_len_q = (pos - seg_start.index_select(0, pos))[:, None]
        hx_pad1 = torch.zeros((1,), dtype=hashes[0].dtype, device=ids_1d.device)
        hx_pad2 = torch.zeros((2,), dtype=hashes[0].dtype, device=ids_1d.device)
        for i, (n, hx) in enumerate(zip(self.ORDERS, hashes)):
            prev_hx = torch.cat([hx_pad1, hx[:-1]], dim=0) if T > 1 else hx_pad1[:T]
            same = same_doc & (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (seg_len_j >= n) & (seg_len_q >= n - 1)
            s = s + f[:, i : i + 1] * same
        # Skip-1 gapped canonical 2-gram & 3-gram re-anchoring right after single-token edits in `str_replace` `new_str`!
        # At query `pos` (where `ids[pos] = Y` replaced `X` after `[A, B]`), `prev1_hx2[pos]` = `(B, A)` == `prev2_hx2[j]` at `ids[j] = D`!
        if T > 2:
            hx2, hx3 = hashes[1], hashes[2]
            prev1_hx2 = torch.cat([hx_pad1, hx2[:-1]], dim=0)
            prev2_hx2 = torch.cat([hx_pad2, hx2[:-2]], dim=0)
            same_gap2 = same_doc & (prev1_hx2.index_select(0, pos)[:, None] == prev2_hx2[None, :]) & (seg_len_j >= 3) & (seg_len_q >= 2)
            prev1_hx3 = torch.cat([hx_pad1, hx3[:-1]], dim=0)
            prev2_hx3 = torch.cat([hx_pad2, hx3[:-2]], dim=0)
            same_gap3 = same_doc & (prev1_hx3.index_select(0, pos)[:, None] == prev2_hx3[None, :]) & (seg_len_j >= 4) & (seg_len_q >= 3)
            s = s + f[:, 6:7] * same_gap2 + f[:, 7:8] * same_gap3
        s = s - F.softplus(f[:, 8:9]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        valid_src = same_doc & (lag >= 0)
        lm = F.log_softmax(lm_logits.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(self.n_emit):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(~valid_src, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i in (0, 1):
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(pos.numel(), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base_lp = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base_lp.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base_lp

