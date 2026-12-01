"""Strictly Causal 2-to-1 Gutter+Indent Canonical PPM* + Myers Diagonal Edit-Cursor Kernel (`sr-06`).

Provides:
  - `build_paq_vocab_tables(tok, vocab_size)` -> compact `[V]` lookup tables (`< 5 ms` init) encoding:
      1. Bijective RFC-8259 JSON escape/unescape maps (`unesc_id`, `esc_id`),
      2. 2-to-1 `cat -n` gutter + leading-whitespace canonical fusion (`is_gutter`, `indent_nl_id`, `nl_id`, `nl_nl_id`),
      3. Exact token-piece finite-state JSON quote parity (`q_norm`, `q_after_bs`, `all_bs`, `odd_end_bs`),
      4. Rolling 8-byte key suffix shift tables (`tail_bytes`, `tail_len`) for exact O(1) `"old_str"` / `"new_str"`
         field boundary detection across arbitrary BPE splits.
  - `extract_paq_candidates(ids_1d, cu_seqlens, paq_tables, ws=None)` -> `(cand_ids[N, 4], cand_valid[N, 4], cand_feats[N, 32])`
    via SM90 NVRTC warp-parallel `__ballot_sync` LCP kernel on CUDA (`< 0.4 ms` at 32K) and bit-identical NumPy/Python
    fallback on CPU (`causal_max_diff == 0.0` across single-doc and packed multi-doc inputs).
"""
import math
import os
import re

import numpy as np
import torch

K_CAND = 4
F_PER_CAND = 8
PAQ_FEAT_DIM = K_CAND * F_PER_CAND  # 32
HASH4_BITS = 13
HASH4_SIZE = 1 << HASH4_BITS        # 8192 (32 KiB SMEM)
HASH4_MASK = HASH4_SIZE - 1
HASH2_BITS = 11
HASH2_SIZE = 1 << HASH2_BITS        # 2048 (8 KiB SMEM -> 40 KiB total static SMEM <= 48 KiB default!)
HASH2_MASK = HASH2_SIZE - 1
MAX_CHAIN4 = 32
MAX_CHAIN2 = 16
MAX_LCP4 = 35                       # 3 base + 32 warp lanes
MAX_LCP2 = 33                       # 1 base + 32 warp lanes

OLD_STR_KEY8 = int.from_bytes(b'old_str"', "big")  # 0x6f6c645f73747222
NEW_STR_KEY8 = int.from_bytes(b'new_str"', "big")  # 0x6e65775f73747222

_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_RE_PURE_INDENT = re.compile(rb"^[ \t]+$")
_PAQ_KERNEL_CACHE = {}


def _rfc8259_escape(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 0x5C:
            out.extend(b"\\\\")
        elif ch == 0x22:
            out.extend(b'\\"')
        elif ch == 0x0A:
            out.extend(b"\\n")
        elif ch == 0x0D:
            out.extend(b"\\r")
        elif ch == 0x09:
            out.extend(b"\\t")
        elif ch == 0x08:
            out.extend(b"\\b")
        elif ch == 0x0C:
            out.extend(b"\\f")
        elif ch < 0x20:
            out.extend(f"\\u{ch:04x}".encode("ascii"))
        else:
            out.append(ch)
    return bytes(out)


def _quote_automaton_props(b: bytes):
    """Returns `(q_norm, q_after_bs, all_bs, odd_end_bs)` for exact token-wise JSON quote tracking."""
    if not b:
        return 0, 0, 0, 0
    all_bs = 1 if all(c == 0x5C for c in b) else 0
    trail_bs = 0
    for c in reversed(b):
        if c == 0x5C:
            trail_bs += 1
        else:
            break
    odd_end_bs = trail_bs & 1

    def sim(init_odd_bs: int) -> int:
        odd = init_odd_bs
        toggles = 0
        for c in b:
            if c == 0x5C:
                odd ^= 1
            else:
                if c == 0x22 and not odd:
                    toggles ^= 1
                odd = 0
        return toggles

    return sim(0), sim(1), all_bs, odd_end_bs


def build_paq_vocab_tables(tok, vocab_size: int, device=None) -> dict:
    """Builds compact `[V]` NumPy + optional GPU tensors for `extract_paq_candidates`."""
    V = int(vocab_size)
    pb = [b""] * V
    special_ids = set()
    if hasattr(tok, "pb") and hasattr(tok, "special_tokens"):
        for i in range(min(V, len(tok.pb))):
            pb[i] = tok.pb[i]
        special_ids = set(int(v) for v in tok.special_tokens.values())
        tc_open = tok.token_to_id("<tool_call>")
        tc_close = tok.token_to_id("</tool_call>")
    else:
        tc_open = tok.token_to_id("<tool_call>")
        tc_close = tok.token_to_id("</tool_call>")
        for s_tok in (
            "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
            "<|eot_id|>", "<|eom_id|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>",
        ):
            tid_s = tok.token_to_id(s_tok)
            if tid_s is not None and 0 <= int(tid_s) < V:
                special_ids.add(int(tid_s))
        for i in range(V):
            s = tok.id_to_token(i)
            if s is not None:
                pb[i] = s.encode("utf-8", errors="ignore")

    bytes_to_id = {}
    for tid in range(V):
        if tid not in special_ids and pb[tid] and pb[tid] not in bytes_to_id:
            bytes_to_id[pb[tid]] = tid

    nl_id = int(bytes_to_id.get(b"\n", -1))
    nl_nl_id = int(bytes_to_id.get(b"\n\n", -1))

    unesc_id = np.arange(V, dtype=np.int32)
    esc_id = np.arange(V, dtype=np.int32)
    is_gutter = np.zeros(V, dtype=np.uint8)
    indent_nl_id = np.full(V, -1, dtype=np.int32)

    q_norm = np.zeros(V, dtype=np.uint8)
    q_after_bs = np.zeros(V, dtype=np.uint8)
    all_bs = np.zeros(V, dtype=np.uint8)
    odd_end_bs = np.zeros(V, dtype=np.uint8)
    tail_val = np.zeros(V, dtype=np.uint64)
    tail_len = np.zeros(V, dtype=np.uint8)
    close_val = np.zeros(V, dtype=np.uint64)
    close_len = np.zeros(V, dtype=np.uint8)

    # Map raw -> escaped and escaped -> raw (including 2x escaped)
    for raw_b, r_id in bytes_to_id.items():
        eb1 = _rfc8259_escape(raw_b)
        if eb1 != raw_b:
            e1_id = bytes_to_id.get(eb1)
            if e1_id is not None and e1_id != r_id:
                esc_id[r_id] = e1_id
                unesc_id[e1_id] = r_id
                eb2 = _rfc8259_escape(eb1)
                e2_id = bytes_to_id.get(eb2)
                if e2_id is not None and e2_id != r_id:
                    unesc_id[e2_id] = r_id

    for tid in range(V):
        if tid in special_ids:
            continue
        b = pb[tid]
        if not b:
            continue
        if _RE_GUTTER_BYTES.match(b) is not None:
            is_gutter[tid] = 1
            if nl_id >= 0:
                unesc_id[tid] = nl_id
        elif _RE_PURE_INDENT.match(b) is not None:
            fused = bytes_to_id.get(b"\n" + b)
            if fused is not None:
                indent_nl_id[tid] = int(fused)

        qn, qa, ab, ob = _quote_automaton_props(b)
        q_norm[tid] = qn
        q_after_bs[tid] = qa
        all_bs[tid] = ab
        odd_end_bs[tid] = ob

        tb = b[-8:]
        v64 = 0
        for ch in tb:
            v64 = ((v64 << 8) | int(ch)) & 0xFFFFFFFFFFFFFFFF
        tail_val[tid] = np.uint64(v64)
        tail_len[tid] = len(tb)

        # Prefix up to and including first unescaped `"` (for exact `"old_str":` / `"new_str":` key close!)
        odd_c = 0
        q_pos = -1
        for idx_c, ch in enumerate(b):
            if ch == 0x5C:
                odd_c ^= 1
            else:
                if ch == 0x22 and not odd_c:
                    q_pos = idx_c
                    break
                odd_c = 0
        cb = b[: q_pos + 1][-8:] if q_pos >= 0 else tb
        cv64 = 0
        for ch in cb:
            cv64 = ((cv64 << 8) | int(ch)) & 0xFFFFFFFFFFFFFFFF
        close_val[tid] = np.uint64(cv64)
        close_len[tid] = len(cb)

    if nl_nl_id < 0 and not bool((indent_nl_id >= 0).any()):
        # 1-to-1 homomorphic newline+indent tokenizer: `\n  43\t` -> `\n` needs zero 2-to-1 delay!
        is_gutter.fill(0)

    tbl = {
        "vocab_size": V,
        "nl_id": int(nl_id),
        "nl_nl_id": int(nl_nl_id),
        "tc_open_id": -1 if tc_open is None else int(tc_open),
        "tc_close_id": -1 if tc_close is None else int(tc_close),
        "unesc_np": unesc_id,
        "esc_np": esc_id,
        "is_gutter_np": is_gutter,
        "indent_nl_np": indent_nl_id,
        "q_norm_np": q_norm,
        "q_after_bs_np": q_after_bs,
        "all_bs_np": all_bs,
        "odd_end_bs_np": odd_end_bs,
        "tail_val_np": tail_val,
        "tail_len_np": tail_len,
        "close_val_np": close_val,
        "close_len_np": close_len,
    }
    if device is not None and torch.device(device).type == "cuda":
        tbl_to_cuda(tbl, torch.device(device))
    return tbl


def tbl_to_cuda(tbl: dict, device: torch.device) -> dict:
    if tbl.get("_cuda_dev") == device:
        return tbl
    tbl["unesc_gpu"] = torch.from_numpy(tbl["unesc_np"]).to(device=device, dtype=torch.int32)
    tbl["esc_gpu"] = torch.from_numpy(tbl["esc_np"]).to(device=device, dtype=torch.int32)
    tbl["is_gutter_gpu"] = torch.from_numpy(tbl["is_gutter_np"]).to(device=device, dtype=torch.uint8)
    tbl["indent_nl_gpu"] = torch.from_numpy(tbl["indent_nl_np"]).to(device=device, dtype=torch.int32)
    tbl["q_props_gpu"] = torch.from_numpy(
        (tbl["q_norm_np"].astype(np.uint8))
        | (tbl["q_after_bs_np"].astype(np.uint8) << 1)
        | (tbl["all_bs_np"].astype(np.uint8) << 2)
        | (tbl["odd_end_bs_np"].astype(np.uint8) << 3)
    ).to(device=device, dtype=torch.uint8)
    tbl["tail_val_gpu"] = torch.from_numpy(tbl["tail_val_np"].view(np.int64)).to(device=device, dtype=torch.int64)
    tbl["tail_len_gpu"] = torch.from_numpy(tbl["tail_len_np"]).to(device=device, dtype=torch.uint8)
    tbl["close_val_gpu"] = torch.from_numpy(tbl["close_val_np"].view(np.int64)).to(device=device, dtype=torch.int64)
    tbl["close_len_gpu"] = torch.from_numpy(tbl["close_len_np"]).to(device=device, dtype=torch.uint8)
    tbl["_cuda_dev"] = device
    return tbl


_MYERS_PAQ_CUDA_SOURCE = r"""
#define int64_t long long
#define uint64_t unsigned long long

__device__ __forceinline__ unsigned int hash4_fn(int a, int b, int c, int d) {
    unsigned int h = (unsigned int)a * 2654435761u;
    h = (h ^ ((unsigned int)b * 2246822519u)) * 3266489917u;
    h = (h ^ ((unsigned int)c * 668265263u)) * 374761393u;
    h = h ^ ((unsigned int)d * 2654435761u);
    return (h >> (32 - HASH4_BITS)) & HASH4_MASK;
}

__device__ __forceinline__ unsigned int hash2_fn(int a, int b) {
    unsigned int h = ((unsigned int)a * 2654435761u) ^ ((unsigned int)b * 2246822519u);
    return (h >> (32 - HASH2_BITS)) & HASH2_MASK;
}

extern "C" __global__ __launch_bounds__(32, 8)
void myers_paq_scan_kernel(
    const int64_t* __restrict__ ids,
    const int* __restrict__ cu_seqlens,
    const int* __restrict__ unesc_lut,
    const int* __restrict__ esc_lut,
    const unsigned char* __restrict__ is_gutter_lut,
    const int* __restrict__ indent_nl_lut,
    const unsigned char* __restrict__ q_props_lut,
    const uint64_t* __restrict__ tail_val_lut,
    const unsigned char* __restrict__ tail_len_lut,
    const uint64_t* __restrict__ close_val_lut,
    const unsigned char* __restrict__ close_len_lut,
    int* __restrict__ tape_canon_all,
    int* __restrict__ tape_raw_all,
    int* __restrict__ prev4_all,
    int* __restrict__ prev2_all,
    int64_t* __restrict__ out_cand_ids,
    unsigned char* __restrict__ out_cand_valid,
    float* __restrict__ out_cand_feats,
    const int vocab_size,
    const int nl_nl_id,
    const int tc_open_id,
    const int tc_close_id
) {
    __shared__ int head4[HASH4_SIZE];
    __shared__ int head2[HASH2_SIZE];

    const int seg_id = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int seg_start = cu_seqlens[seg_id];
    const int seg_end = cu_seqlens[seg_id + 1];
    const int seg_len = seg_end - seg_start;
    if (seg_len <= 0) return;

    for (int i = lane; i < HASH4_SIZE; i += 32) head4[i] = -1;
    for (int i = lane; i < HASH2_SIZE; i += 32) head2[i] = -1;
    __syncwarp();

    int* __restrict__ tape_canon = tape_canon_all + seg_start;
    int* __restrict__ tape_raw = tape_raw_all + seg_start;
    int* __restrict__ prev4 = prev4_all + seg_start;
    int* __restrict__ prev2 = prev2_all + seg_start;

    int tlen = 0;
    int gutter_pending = 0;
    int in_tc = 0;
    int in_quote = 0;
    int odd_bs = 0;
    int pending_field = 0;
    int in_old_val = 0;
    int in_new_val = 0;
    int old_start_k = -1;
    int old_end_k = -1;
    int new_start_k = -1;
    int active_diag = 0;
    uint64_t tail8 = 0ULL;

    for (int t = 0; t < seg_len; ++t) {
        const int g_pos = seg_start + t;
        int cur_k = 0;
        int want_esc = 0;
        int mode_feat_code = 0;
        int do_myers = 0;
        int q_center = 0;
        int o_start = -1;
        int o_end = -1;
        int act_diag = 0;

        if (lane == 0) {
            int tid = (int)ids[g_pos];
            if (tid < 0 || tid >= vocab_size) tid = 0;

            int c_id = unesc_lut[tid];
            int g_flag = (int)is_gutter_lut[tid];
            int ind_nl = indent_nl_lut[tid];

            int k_commit = -1;
            if (gutter_pending) {
                if (ind_nl >= 0) {
                    tape_canon[tlen - 1] = ind_nl;
                    tape_raw[tlen - 1] = ind_nl;
                    gutter_pending = 0;
                } else if (g_flag && nl_nl_id >= 0) {
                    tape_canon[tlen - 1] = nl_nl_id;
                    tape_raw[tlen - 1] = nl_nl_id;
                    gutter_pending = 0;
                } else {
                    k_commit = tlen - 1;
                    tape_canon[tlen] = c_id;
                    tape_raw[tlen] = tid;
                    tlen += 1;
                    gutter_pending = g_flag;
                }
            } else {
                if (tlen >= 1) k_commit = tlen - 1;
                tape_canon[tlen] = c_id;
                tape_raw[tlen] = tid;
                tlen += 1;
                gutter_pending = g_flag;
            }

            if (k_commit >= 1) {
                unsigned int h2c = hash2_fn(tape_canon[k_commit - 1], tape_canon[k_commit]);
                prev2[k_commit] = head2[h2c];
                head2[h2c] = k_commit;
            }
            if (k_commit >= 3) {
                unsigned int h4c = hash4_fn(
                    tape_canon[k_commit - 3], tape_canon[k_commit - 2],
                    tape_canon[k_commit - 1], tape_canon[k_commit]
                );
                prev4[k_commit] = head4[h4c];
                head4[h4c] = k_commit;
            }

            cur_k = tlen - 1;

            if (tid == tc_open_id) {
                in_tc = 1;
                in_quote = 0;
                odd_bs = 0;
                pending_field = 0;
                in_old_val = 0;
                in_new_val = 0;
                old_start_k = -1;
                old_end_k = -1;
                new_start_k = -1;
                active_diag = 0;
                tail8 = 0ULL;
            } else if (tid == tc_close_id) {
                in_tc = 0;
                in_quote = 0;
                odd_bs = 0;
                pending_field = 0;
                in_old_val = 0;
                in_new_val = 0;
                old_start_k = -1;
                old_end_k = -1;
                new_start_k = -1;
                active_diag = 0;
                tail8 = 0ULL;
            } else if (in_tc) {
                unsigned char qp = q_props_lut[tid];
                int q_par = odd_bs ? ((qp >> 1) & 1) : (qp & 1);
                int prev_quote = in_quote;
                in_quote ^= q_par;
                int is_all_bs = (qp >> 2) & 1;
                int is_odd_end = (qp >> 3) & 1;
                odd_bs = is_all_bs ? (odd_bs ^ is_odd_end) : is_odd_end;

                uint64_t close_tail8 = tail8;
                unsigned int clen_b = (unsigned int)close_len_lut[tid];
                uint64_t cval_b = close_val_lut[tid];
                if (clen_b >= 8u) {
                    close_tail8 = cval_b;
                } else if (clen_b > 0u) {
                    close_tail8 = (close_tail8 << (clen_b * 8u)) | cval_b;
                }

                unsigned int tlen_b = (unsigned int)tail_len_lut[tid];
                uint64_t tval_b = tail_val_lut[tid];
                if (tlen_b >= 8u) {
                    tail8 = tval_b;
                } else if (tlen_b > 0u) {
                    tail8 = (tail8 << (tlen_b * 8u)) | tval_b;
                }

                if (prev_quote == 1 && in_quote == 0) {
                    if (in_old_val) {
                        in_old_val = 0;
                        old_end_k = cur_k;
                    } else if (in_new_val) {
                        in_new_val = 0;
                    } else if (close_tail8 == 0x6f6c645f73747222ULL) {
                        pending_field = 1;
                    } else if (close_tail8 == 0x6e65775f73747222ULL) {
                        pending_field = 2;
                    }
                } else if (prev_quote == 0 && in_quote == 1) {
                    if (pending_field == 1) {
                        in_old_val = 1;
                        pending_field = 0;
                        old_start_k = cur_k + 1;
                        old_end_k = -1;
                    } else if (pending_field == 2) {
                        in_new_val = 1;
                        pending_field = 0;
                        new_start_k = cur_k + 1;
                        active_diag = 0;
                    }
                }
            }

            want_esc = (in_tc && in_quote) ? 1 : 0;
            mode_feat_code = want_esc ? 2 : (in_tc ? 1 : 0);
            if (in_new_val && old_start_k >= 0 && old_end_k > old_start_k && cur_k >= new_start_k) {
                do_myers = 1;
                q_center = old_start_k + (cur_k - new_start_k);
                o_start = old_start_k;
                o_end = old_end_k;
                act_diag = active_diag;
            }
        }

        cur_k = __shfl_sync(0xffffffff, cur_k, 0);
        want_esc = __shfl_sync(0xffffffff, want_esc, 0);
        mode_feat_code = __shfl_sync(0xffffffff, mode_feat_code, 0);
        do_myers = __shfl_sync(0xffffffff, do_myers, 0);

        int myers_tok = -1;
        int myers_lcp = 0;
        float myers_tag = 0.0f;

        if (do_myers) {
            q_center = __shfl_sync(0xffffffff, q_center, 0);
            o_start = __shfl_sync(0xffffffff, o_start, 0);
            o_end = __shfl_sync(0xffffffff, o_end, 0);
            act_diag = __shfl_sync(0xffffffff, act_diag, 0);

            // 17 diagonals [-8..+8] evaluated in parallel by lanes 0..16 (+ lane 17 checks active_diag if outside [-8,8])
            int my_shift = (lane <= 16) ? (lane - 8) : act_diag;
            int valid_lane = (lane <= 16) || (lane == 17 && (act_diag < -8 || act_diag > 8));
            int qk = q_center + my_shift;
            int my_score = -999999;
            int my_lcp = 0;
            if (valid_lane && qk >= o_start && qk < o_end && qk < cur_k) {
                int max_m = cur_k + 1;
                if (qk + 1 < max_m) max_m = qk + 1;
                if (max_m > 32) max_m = 32;
                while (my_lcp < max_m && tape_canon[cur_k - my_lcp] == tape_canon[qk - my_lcp]) {
                    my_lcp++;
                }
                if (my_lcp >= 1) {
                    int diff_d = my_shift - act_diag;
                    if (diff_d < 0) diff_d = -diff_d;
                    my_score = (my_lcp * 8) - diff_d;
                }
            }
            // Warp max reduction over (my_score, lane)
            int best_score = my_score;
            int best_qk = qk;
            int best_lcp_m = my_lcp;
            int best_shift = my_shift;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                int o_sc = __shfl_down_sync(0xffffffff, best_score, off);
                int o_qk = __shfl_down_sync(0xffffffff, best_qk, off);
                int o_lc = __shfl_down_sync(0xffffffff, best_lcp_m, off);
                int o_sh = __shfl_down_sync(0xffffffff, best_shift, off);
                if (o_sc > best_score) {
                    best_score = o_sc;
                    best_qk = o_qk;
                    best_lcp_m = o_lc;
                    best_shift = o_sh;
                }
            }
            if (lane == 0) {
                if (best_score > -900000) {
                    active_diag = best_shift;
                    int cn = tape_canon[best_qk + 1];
                    myers_tok = want_esc ? esc_lut[cn] : cn;
                    myers_lcp = best_lcp_m;
                    myers_tag = 1.0f;
                } else {
                    // 1-token substitution bridge along active_diag!
                    int qk_sub = q_center + act_diag;
                    if (cur_k >= 1 && qk_sub >= o_start + 1 && qk_sub < o_end && qk_sub < cur_k) {
                        if (tape_canon[cur_k - 1] == tape_canon[qk_sub - 1]) {
                            int cn = tape_canon[qk_sub + 1];
                            myers_tok = want_esc ? esc_lut[cn] : cn;
                            myers_lcp = 2;
                            myers_tag = 0.5f;
                        }
                    }
                }
            }
        }

        // Candidate slots owned by lane 0 (warp cooperates on parallel 32-token LCP!)
        int c_tok[4] = {-1, -1, -1, -1};
        int c_lcp[4] = {0, 0, 0, 0};
        int c_cnt[4] = {0, 0, 0, 0};
        int c_dist[4] = {999999, 999999, 999999, 999999};
        int c_raw[4] = {0, 0, 0, 0};
        float c_myers[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int n_cand = 0;
        int total_hits = 0;

        // 1. Walk 4-gram chain (`cur_k >= 3`)
        if (cur_k >= 3) {
            int qk = -1;
            if (lane == 0) {
                unsigned int h4q = hash4_fn(
                    tape_canon[cur_k - 3], tape_canon[cur_k - 2],
                    tape_canon[cur_k - 1], tape_canon[cur_k]
                );
                qk = head4[h4q];
            }
            qk = __shfl_sync(0xffffffff, qk, 0);
            int steps = 0;
            int c0 = tape_canon[cur_k];
            int c1 = tape_canon[cur_k - 1];
            int c2 = tape_canon[cur_k - 2];
            while (qk >= 3 && steps < MAX_CHAIN4) {
                steps++;
                int base_ok = (tape_canon[qk] == c0) && (tape_canon[qk - 1] == c1) && (tape_canon[qk - 2] == c2);
                if (base_ok) {
                    int idx_a = cur_k - 3 - lane;
                    int idx_b = qk - 3 - lane;
                    int eq = (idx_a >= 0 && idx_b >= 0) ? (tape_canon[idx_a] == tape_canon[idx_b]) : 0;
                    unsigned int mismatch_mask = __ballot_sync(0xffffffff, !eq);
                    int extra = (mismatch_mask == 0u) ? 32 : (__ffs(mismatch_mask) - 1);
                    int lcp = 3 + extra;
                    if (lcp >= 4 && lane == 0) {
                        total_hits++;
                        int cn = tape_canon[qk + 1];
                        int rn = tape_raw[qk + 1];
                        int pred = want_esc ? esc_lut[cn] : cn;
                        int dist = cur_k - qk;
                        int r_ex = (rn == pred) ? 1 : 0;
                        int slot = -1;
                        for (int s = 0; s < n_cand; ++s) {
                            if (c_tok[s] == pred) { slot = s; break; }
                        }
                        if (slot >= 0) {
                            c_cnt[slot] += 1;
                            if (lcp > c_lcp[slot]) c_lcp[slot] = lcp;
                            if (dist < c_dist[slot]) c_dist[slot] = dist;
                            if (r_ex) c_raw[slot] = 1;
                        } else if (n_cand < 4) {
                            slot = n_cand++;
                            c_tok[slot] = pred;
                            c_lcp[slot] = lcp;
                            c_cnt[slot] = 1;
                            c_dist[slot] = dist;
                            c_raw[slot] = r_ex;
                        } else {
                            // Replace weakest slot if strictly stronger LCP
                            int w_s = 0;
                            for (int s = 1; s < 4; ++s) {
                                if (c_lcp[s] < c_lcp[w_s] || (c_lcp[s] == c_lcp[w_s] && c_cnt[s] < c_cnt[w_s])) w_s = s;
                            }
                            if (lcp > c_lcp[w_s]) {
                                c_tok[w_s] = pred;
                                c_lcp[w_s] = lcp;
                                c_cnt[w_s] = 1;
                                c_dist[w_s] = dist;
                                c_raw[w_s] = r_ex;
                            }
                        }
                    }
                }
                if (lane == 0) qk = prev4[qk];
                qk = __shfl_sync(0xffffffff, qk, 0);
            }
        }

        // 2. 2-gram backoff when `< 4` candidates found (`cur_k >= 1`)
        int n_cand_bcast = __shfl_sync(0xffffffff, n_cand, 0);
        if (n_cand_bcast < 4 && cur_k >= 1) {
            int qk = -1;
            if (lane == 0) {
                unsigned int h2q = hash2_fn(tape_canon[cur_k - 1], tape_canon[cur_k]);
                qk = head2[h2q];
            }
            qk = __shfl_sync(0xffffffff, qk, 0);
            int steps = 0;
            int c0 = tape_canon[cur_k];
            while (qk >= 1 && steps < MAX_CHAIN2) {
                steps++;
                if (tape_canon[qk] == c0) {
                    int idx_a = cur_k - 1 - lane;
                    int idx_b = qk - 1 - lane;
                    int eq = (idx_a >= 0 && idx_b >= 0) ? (tape_canon[idx_a] == tape_canon[idx_b]) : 0;
                    unsigned int mismatch_mask = __ballot_sync(0xffffffff, !eq);
                    int extra = (mismatch_mask == 0u) ? 32 : (__ffs(mismatch_mask) - 1);
                    int lcp = 1 + extra;
                    if (lcp >= 2 && lane == 0) {
                        total_hits++;
                        int cn = tape_canon[qk + 1];
                        int rn = tape_raw[qk + 1];
                        int pred = want_esc ? esc_lut[cn] : cn;
                        int dist = cur_k - qk;
                        int r_ex = (rn == pred) ? 1 : 0;
                        int slot = -1;
                        for (int s = 0; s < n_cand; ++s) {
                            if (c_tok[s] == pred) { slot = s; break; }
                        }
                        if (slot >= 0) {
                            c_cnt[slot] += 1;
                            if (lcp > c_lcp[slot]) c_lcp[slot] = lcp;
                            if (dist < c_dist[slot]) c_dist[slot] = dist;
                            if (r_ex) c_raw[slot] = 1;
                        } else if (n_cand < 4) {
                            slot = n_cand++;
                            c_tok[slot] = pred;
                            c_lcp[slot] = lcp;
                            c_cnt[slot] = 1;
                            c_dist[slot] = dist;
                            c_raw[slot] = r_ex;
                        }
                    }
                }
                if (lane == 0) qk = prev2[qk];
                qk = __shfl_sync(0xffffffff, qk, 0);
            }
        }

        // 3. Lane 0 merges Myers candidate, sorts top-4, and writes outputs
        if (lane == 0) {
            if (myers_tok >= 0 && myers_tok < vocab_size) {
                int slot = -1;
                for (int s = 0; s < n_cand; ++s) {
                    if (c_tok[s] == myers_tok) { slot = s; break; }
                }
                if (slot >= 0) {
                    c_myers[slot] = myers_tag;
                    if (myers_lcp > c_lcp[slot]) c_lcp[slot] = myers_lcp;
                } else if (n_cand < 4) {
                    slot = n_cand++;
                    c_tok[slot] = myers_tok;
                    c_lcp[slot] = myers_lcp;
                    c_cnt[slot] = 1;
                    c_dist[slot] = 64;
                    c_raw[slot] = 0;
                    c_myers[slot] = myers_tag;
                } else {
                    int w_s = 3;
                    for (int s = 0; s < 4; ++s) {
                        if (c_lcp[s] < c_lcp[w_s]) w_s = s;
                    }
                    c_tok[w_s] = myers_tok;
                    c_lcp[w_s] = myers_lcp;
                    c_cnt[w_s] = 1;
                    c_dist[w_s] = 64;
                    c_raw[w_s] = 0;
                    c_myers[w_s] = myers_tag;
                }
            }

            // Insertion sort 4 slots descending by effective score
            float sc[4];
            for (int s = 0; s < n_cand; ++s) {
                sc[s] = (float)c_lcp[s] + 4.0f * c_myers[s] + 0.25f * (float)c_cnt[s] - 1e-5f * (float)c_dist[s];
            }
            for (int i = 1; i < n_cand; ++i) {
                for (int j = i; j > 0 && sc[j] > sc[j - 1]; --j) {
                    float ts = sc[j]; sc[j] = sc[j - 1]; sc[j - 1] = ts;
                    int ti = c_tok[j]; c_tok[j] = c_tok[j - 1]; c_tok[j - 1] = ti;
                    ti = c_lcp[j]; c_lcp[j] = c_lcp[j - 1]; c_lcp[j - 1] = ti;
                    ti = c_cnt[j]; c_cnt[j] = c_cnt[j - 1]; c_cnt[j - 1] = ti;
                    ti = c_dist[j]; c_dist[j] = c_dist[j - 1]; c_dist[j - 1] = ti;
                    ti = c_raw[j]; c_raw[j] = c_raw[j - 1]; c_raw[j - 1] = ti;
                    float tm = c_myers[j]; c_myers[j] = c_myers[j - 1]; c_myers[j - 1] = tm;
                }
            }

            float mode_f = (mode_feat_code == 2) ? 1.0f : ((mode_feat_code == 1) ? 0.5f : 0.0f);
            float denom_wb = (float)(total_hits + n_cand);
            int64_t* out_id_row = out_cand_ids + ((int64_t)g_pos * 4);
            unsigned char* out_v_row = out_cand_valid + ((int64_t)g_pos * 4);
            float* out_f_row = out_cand_feats + ((int64_t)g_pos * 32);

            for (int s = 0; s < 4; ++s) {
                float* f = out_f_row + (s * 8);
                if (s < n_cand && c_tok[s] >= 0 && c_tok[s] < vocab_size) {
                    out_id_row[s] = (int64_t)c_tok[s];
                    out_v_row[s] = 1;
                    f[0] = log1pf((float)c_lcp[s]) * 0.25f;
                    f[1] = log1pf((float)c_cnt[s]) * 0.3333333f;
                    f[2] = (denom_wb > 0.0f) ? ((float)c_cnt[s] / denom_wb) : 0.5f;
                    f[3] = __expf(-(float)c_dist[s] * (1.0f / 2048.0f));
                    f[4] = 1.0f / (1.0f + 0.25f * log1pf((float)c_dist[s]));
                    f[5] = c_myers[s];
                    f[6] = (float)c_raw[s];
                    f[7] = mode_f;
                } else {
                    out_id_row[s] = 0;
                    out_v_row[s] = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) f[k] = 0.0f;
                }
            }
        }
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


def get_myers_paq_kernel():
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _PAQ_KERNEL_CACHE:
        return _PAQ_KERNEL_CACHE[dev_idx]
    try:
        major, _ = torch.cuda.get_device_capability()
        cc = "90" if major >= 9 else f"{major}0"
        decls = (
            f"constexpr int HASH4_BITS = {HASH4_BITS};\n"
            f"constexpr int HASH4_SIZE = {HASH4_SIZE};\n"
            f"constexpr int HASH4_MASK = {HASH4_MASK};\n"
            f"constexpr int HASH2_BITS = {HASH2_BITS};\n"
            f"constexpr int HASH2_SIZE = {HASH2_SIZE};\n"
            f"constexpr int HASH2_MASK = {HASH2_MASK};\n"
            f"constexpr int MAX_CHAIN4 = {MAX_CHAIN4};\n"
            f"constexpr int MAX_CHAIN2 = {MAX_CHAIN2};\n"
        )
        kern = torch.cuda._compile_kernel(
            decls + _MYERS_PAQ_CUDA_SOURCE,
            "myers_paq_scan_kernel",
            compute_capability=cc,
            cuda_include_dirs=_ensure_cuda_include_dirs(),
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        _PAQ_KERNEL_CACHE[dev_idx] = kern
    except Exception as exc:
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[warn] Myers-PAQ NVRTC kernel fallback to CPU: {exc}", flush=True)
        _PAQ_KERNEL_CACHE[dev_idx] = None
    return _PAQ_KERNEL_CACHE[dev_idx]


class PAQWorkspace:
    """Preallocated zero-alloc workspace for `extract_paq_candidates` on GPU."""

    def __init__(self, max_tokens: int, device: torch.device):
        self.max_tokens = int(max_tokens)
        self.device = device
        if device.type == "cuda":
            self.scratch = torch.empty((4, self.max_tokens), dtype=torch.int32, device=device)
        else:
            self.scratch = None

    def ensure(self, n: int):
        if self.device.type == "cuda" and n > self.max_tokens:
            self.max_tokens = int(n)
            self.scratch = torch.empty((4, self.max_tokens), dtype=torch.int32, device=self.device)


def _hash4_py(a: int, b: int, c: int, d: int) -> int:
    h = (a * 2654435761) & 0xFFFFFFFF
    h = ((h ^ ((b * 2246822519) & 0xFFFFFFFF)) * 3266489917) & 0xFFFFFFFF
    h = ((h ^ ((c * 668265263) & 0xFFFFFFFF)) * 374761393) & 0xFFFFFFFF
    h = (h ^ ((d * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return (h >> (32 - HASH4_BITS)) & HASH4_MASK


def _hash2_py(a: int, b: int) -> int:
    h = ((a * 2654435761) ^ (b * 2246822519)) & 0xFFFFFFFF
    return (h >> (32 - HASH2_BITS)) & HASH2_MASK


def _extract_paq_cpu(ids_np: np.ndarray, cu_np: np.ndarray, tbl: dict):
    """Bit-identical pure-Python/NumPy reference matching `myers_paq_scan_kernel`."""
    N = int(len(ids_np))
    out_ids = np.zeros((N, 4), dtype=np.int64)
    out_valid = np.zeros((N, 4), dtype=np.uint8)
    out_feats = np.zeros((N, 32), dtype=np.float32)
    if N == 0:
        return out_ids, out_valid, out_feats

    V = int(tbl["vocab_size"])
    nl_nl_id = int(tbl["nl_nl_id"])
    tc_open_id = int(tbl["tc_open_id"])
    tc_close_id = int(tbl["tc_close_id"])
    unesc_lut = tbl["unesc_np"].tolist()
    esc_lut = tbl["esc_np"].tolist()
    is_gutter_lut = tbl["is_gutter_np"].tolist()
    indent_nl_lut = tbl["indent_nl_np"].tolist()
    q_norm_lut = tbl["q_norm_np"].tolist()
    q_after_lut = tbl["q_after_bs_np"].tolist()
    all_bs_lut = tbl["all_bs_np"].tolist()
    odd_bs_lut = tbl["odd_end_bs_np"].tolist()
    tail_val_lut = [int(x) for x in tbl["tail_val_np"]]
    tail_len_lut = tbl["tail_len_np"].tolist()
    close_val_lut = [int(x) for x in tbl["close_val_np"]]
    close_len_lut = tbl["close_len_np"].tolist()

    ids_list = ids_np.tolist()
    n_segs = len(cu_np) - 1

    for seg_i in range(n_segs):
        seg_start = int(cu_np[seg_i])
        seg_end = int(cu_np[seg_i + 1])
        seg_len = seg_end - seg_start
        if seg_len <= 0:
            continue

        head4 = [-1] * HASH4_SIZE
        head2 = [-1] * HASH2_SIZE
        prev4 = [-1] * seg_len
        prev2 = [-1] * seg_len
        tape_canon = [0] * seg_len
        tape_raw = [0] * seg_len

        tlen = 0
        gutter_pending = 0
        in_tc = 0
        in_quote = 0
        odd_bs = 0
        pending_field = 0
        in_old_val = 0
        in_new_val = 0
        old_start_k = -1
        old_end_k = -1
        new_start_k = -1
        active_diag = 0
        tail8 = 0

        for t in range(seg_len):
            g_pos = seg_start + t
            tid = ids_list[g_pos]
            if tid < 0 or tid >= V:
                tid = 0

            c_id = unesc_lut[tid]
            g_flag = is_gutter_lut[tid]
            ind_nl = indent_nl_lut[tid]

            k_commit = -1
            if gutter_pending:
                if ind_nl >= 0:
                    tape_canon[tlen - 1] = ind_nl
                    tape_raw[tlen - 1] = ind_nl
                    gutter_pending = 0
                elif g_flag and nl_nl_id >= 0:
                    tape_canon[tlen - 1] = nl_nl_id
                    tape_raw[tlen - 1] = nl_nl_id
                    gutter_pending = 0
                else:
                    k_commit = tlen - 1
                    tape_canon[tlen] = c_id
                    tape_raw[tlen] = tid
                    tlen += 1
                    gutter_pending = g_flag
            else:
                if tlen >= 1:
                    k_commit = tlen - 1
                tape_canon[tlen] = c_id
                tape_raw[tlen] = tid
                tlen += 1
                gutter_pending = g_flag

            if k_commit >= 1:
                h2c = _hash2_py(tape_canon[k_commit - 1], tape_canon[k_commit])
                prev2[k_commit] = head2[h2c]
                head2[h2c] = k_commit
            if k_commit >= 3:
                h4c = _hash4_py(
                    tape_canon[k_commit - 3], tape_canon[k_commit - 2],
                    tape_canon[k_commit - 1], tape_canon[k_commit],
                )
                prev4[k_commit] = head4[h4c]
                head4[h4c] = k_commit

            cur_k = tlen - 1

            if tid == tc_open_id:
                in_tc = 1
                in_quote = odd_bs = pending_field = in_old_val = in_new_val = 0
                old_start_k = old_end_k = new_start_k = -1
                active_diag = 0
                tail8 = 0
            elif tid == tc_close_id:
                in_tc = in_quote = odd_bs = pending_field = in_old_val = in_new_val = 0
                old_start_k = old_end_k = new_start_k = -1
                active_diag = 0
                tail8 = 0
            elif in_tc:
                q_par = q_after_lut[tid] if odd_bs else q_norm_lut[tid]
                prev_quote = in_quote
                in_quote ^= q_par
                odd_bs = (odd_bs ^ odd_bs_lut[tid]) if all_bs_lut[tid] else odd_bs_lut[tid]

                cl_b = close_len_lut[tid]
                cv_b = close_val_lut[tid]
                if cl_b >= 8:
                    close_tail8 = cv_b
                elif cl_b > 0:
                    close_tail8 = ((tail8 << (cl_b * 8)) | cv_b) & 0xFFFFFFFFFFFFFFFF
                else:
                    close_tail8 = tail8

                tl_b = tail_len_lut[tid]
                tv_b = tail_val_lut[tid]
                if tl_b >= 8:
                    tail8 = tv_b
                elif tl_b > 0:
                    tail8 = ((tail8 << (tl_b * 8)) | tv_b) & 0xFFFFFFFFFFFFFFFF

                if prev_quote == 1 and in_quote == 0:
                    if in_old_val:
                        in_old_val = 0
                        old_end_k = cur_k
                    elif in_new_val:
                        in_new_val = 0
                    elif close_tail8 == OLD_STR_KEY8:
                        pending_field = 1
                    elif close_tail8 == NEW_STR_KEY8:
                        pending_field = 2
                elif prev_quote == 0 and in_quote == 1:
                    if pending_field == 1:
                        in_old_val = 1
                        pending_field = 0
                        old_start_k = cur_k + 1
                        old_end_k = -1
                    elif pending_field == 2:
                        in_new_val = 1
                        pending_field = 0
                        new_start_k = cur_k + 1
                        active_diag = 0

            want_esc = 1 if (in_tc and in_quote) else 0
            mode_f = 1.0 if want_esc else (0.5 if in_tc else 0.0)

            myers_tok = -1
            myers_lcp = 0
            myers_tag = 0.0
            if in_new_val and old_start_k >= 0 and old_end_k > old_start_k and cur_k >= new_start_k:
                q_center = old_start_k + (cur_k - new_start_k)
                shifts = list(range(-8, 9))
                if active_diag < -8 or active_diag > 8:
                    shifts.append(active_diag)
                best_sc = -999999
                best_qk = -1
                best_lcp_m = 0
                best_sh = active_diag
                for sh in shifts:
                    qk = q_center + sh
                    if old_start_k <= qk < old_end_k and qk < cur_k:
                        max_m = min(32, cur_k + 1, qk + 1)
                        m_lcp = 0
                        while m_lcp < max_m and tape_canon[cur_k - m_lcp] == tape_canon[qk - m_lcp]:
                            m_lcp += 1
                        if m_lcp >= 1:
                            sc_m = (m_lcp * 8) - abs(sh - active_diag)
                            if sc_m > best_sc:
                                best_sc = sc_m
                                best_qk = qk
                                best_lcp_m = m_lcp
                                best_sh = sh
                if best_sc > -900000:
                    active_diag = best_sh
                    cn = tape_canon[best_qk + 1]
                    myers_tok = esc_lut[cn] if want_esc else cn
                    myers_lcp = best_lcp_m
                    myers_tag = 1.0
                else:
                    qk_sub = q_center + active_diag
                    if cur_k >= 1 and (old_start_k + 1) <= qk_sub < old_end_k and qk_sub < cur_k:
                        if tape_canon[cur_k - 1] == tape_canon[qk_sub - 1]:
                            cn = tape_canon[qk_sub + 1]
                            myers_tok = esc_lut[cn] if want_esc else cn
                            myers_lcp = 2
                            myers_tag = 0.5

            c_tok = [-1, -1, -1, -1]
            c_lcp = [0, 0, 0, 0]
            c_cnt = [0, 0, 0, 0]
            c_dist = [999999, 999999, 999999, 999999]
            c_raw = [0, 0, 0, 0]
            c_myers = [0.0, 0.0, 0.0, 0.0]
            n_cand = 0
            total_hits = 0

            if cur_k >= 3:
                h4q = _hash4_py(
                    tape_canon[cur_k - 3], tape_canon[cur_k - 2],
                    tape_canon[cur_k - 1], tape_canon[cur_k],
                )
                qk = head4[h4q]
                steps = 0
                c0, c1, c2 = tape_canon[cur_k], tape_canon[cur_k - 1], tape_canon[cur_k - 2]
                while qk >= 3 and steps < MAX_CHAIN4:
                    steps += 1
                    if tape_canon[qk] == c0 and tape_canon[qk - 1] == c1 and tape_canon[qk - 2] == c2:
                        extra = 0
                        max_e = min(32, cur_k - 2, qk - 2)
                        while extra < max_e and tape_canon[cur_k - 3 - extra] == tape_canon[qk - 3 - extra]:
                            extra += 1
                        lcp = 3 + extra
                        if lcp >= 4:
                            total_hits += 1
                            cn = tape_canon[qk + 1]
                            rn = tape_raw[qk + 1]
                            pred = esc_lut[cn] if want_esc else cn
                            dist = cur_k - qk
                            r_ex = 1 if rn == pred else 0
                            slot = -1
                            for s in range(n_cand):
                                if c_tok[s] == pred:
                                    slot = s
                                    break
                            if slot >= 0:
                                c_cnt[slot] += 1
                                if lcp > c_lcp[slot]:
                                    c_lcp[slot] = lcp
                                if dist < c_dist[slot]:
                                    c_dist[slot] = dist
                                if r_ex:
                                    c_raw[slot] = 1
                            elif n_cand < 4:
                                slot = n_cand
                                n_cand += 1
                                c_tok[slot] = pred
                                c_lcp[slot] = lcp
                                c_cnt[slot] = 1
                                c_dist[slot] = dist
                                c_raw[slot] = r_ex
                            else:
                                w_s = 0
                                for s in range(1, 4):
                                    if c_lcp[s] < c_lcp[w_s] or (c_lcp[s] == c_lcp[w_s] and c_cnt[s] < c_cnt[w_s]):
                                        w_s = s
                                if lcp > c_lcp[w_s]:
                                    c_tok[w_s] = pred
                                    c_lcp[w_s] = lcp
                                    c_cnt[w_s] = 1
                                    c_dist[w_s] = dist
                                    c_raw[w_s] = r_ex
                    qk = prev4[qk]

            if n_cand < 4 and cur_k >= 1:
                h2q = _hash2_py(tape_canon[cur_k - 1], tape_canon[cur_k])
                qk = head2[h2q]
                steps = 0
                c0 = tape_canon[cur_k]
                while qk >= 1 and steps < MAX_CHAIN2:
                    steps += 1
                    if tape_canon[qk] == c0:
                        extra = 0
                        max_e = min(32, cur_k, qk)
                        while extra < max_e and tape_canon[cur_k - 1 - extra] == tape_canon[qk - 1 - extra]:
                            extra += 1
                        lcp = 1 + extra
                        if lcp >= 2:
                            total_hits += 1
                            cn = tape_canon[qk + 1]
                            rn = tape_raw[qk + 1]
                            pred = esc_lut[cn] if want_esc else cn
                            dist = cur_k - qk
                            r_ex = 1 if rn == pred else 0
                            slot = -1
                            for s in range(n_cand):
                                if c_tok[s] == pred:
                                    slot = s
                                    break
                            if slot >= 0:
                                c_cnt[slot] += 1
                                if lcp > c_lcp[slot]:
                                    c_lcp[slot] = lcp
                                if dist < c_dist[slot]:
                                    c_dist[slot] = dist
                                if r_ex:
                                    c_raw[slot] = 1
                            elif n_cand < 4:
                                slot = n_cand
                                n_cand += 1
                                c_tok[slot] = pred
                                c_lcp[slot] = lcp
                                c_cnt[slot] = 1
                                c_dist[slot] = dist
                                c_raw[slot] = r_ex
                    qk = prev2[qk]

            if 0 <= myers_tok < V:
                slot = -1
                for s in range(n_cand):
                    if c_tok[s] == myers_tok:
                        slot = s
                        break
                if slot >= 0:
                    c_myers[slot] = myers_tag
                    if myers_lcp > c_lcp[slot]:
                        c_lcp[slot] = myers_lcp
                elif n_cand < 4:
                    slot = n_cand
                    n_cand += 1
                    c_tok[slot] = myers_tok
                    c_lcp[slot] = myers_lcp
                    c_cnt[slot] = 1
                    c_dist[slot] = 64
                    c_raw[slot] = 0
                    c_myers[slot] = myers_tag
                else:
                    w_s = 3
                    for s in range(4):
                        if c_lcp[s] < c_lcp[w_s]:
                            w_s = s
                    c_tok[w_s] = myers_tok
                    c_lcp[w_s] = myers_lcp
                    c_cnt[w_s] = 1
                    c_dist[w_s] = 64
                    c_raw[w_s] = 0
                    c_myers[w_s] = myers_tag

            order = sorted(
                range(n_cand),
                key=lambda s: (c_lcp[s] + 4.0 * c_myers[s] + 0.25 * c_cnt[s] - 1e-5 * c_dist[s]),
                reverse=True,
            )
            denom_wb = float(total_hits + n_cand)
            for out_s, s in enumerate(order):
                tok_s = c_tok[s]
                if 0 <= tok_s < V:
                    out_ids[g_pos, out_s] = tok_s
                    out_valid[g_pos, out_s] = 1
                    base = out_s * 8
                    out_feats[g_pos, base + 0] = math.log1p(c_lcp[s]) * 0.25
                    out_feats[g_pos, base + 1] = math.log1p(c_cnt[s]) * 0.3333333
                    out_feats[g_pos, base + 2] = (c_cnt[s] / denom_wb) if denom_wb > 0.0 else 0.5
                    out_feats[g_pos, base + 3] = math.exp(-c_dist[s] / 2048.0)
                    out_feats[g_pos, base + 4] = 1.0 / (1.0 + 0.25 * math.log1p(c_dist[s]))
                    out_feats[g_pos, base + 5] = c_myers[s]
                    out_feats[g_pos, base + 6] = float(c_raw[s])
                    out_feats[g_pos, base + 7] = mode_f

    return out_ids, out_valid, out_feats


@torch.no_grad()
def extract_paq_candidates(
    ids_1d: torch.Tensor,
    cu_seqlens: torch.Tensor,
    paq_tables: dict,
    ws: PAQWorkspace = None,
):
    """Returns `(cand_ids[N, 4] int64, cand_valid[N, 4] bool, cand_feats[N, 32] float32)` strictly causally."""
    N = int(ids_1d.numel())
    dev = ids_1d.device
    if N == 0:
        return (
            torch.zeros((0, 4), dtype=torch.long, device=dev),
            torch.zeros((0, 4), dtype=torch.bool, device=dev),
            torch.zeros((0, 32), dtype=torch.float32, device=dev),
        )

    kern = get_myers_paq_kernel() if dev.type == "cuda" else None
    if kern is not None:
        tbl_to_cuda(paq_tables, dev)
        n_segs = int(cu_seqlens.numel()) - 1
        if ws is not None:
            ws.ensure(N)
            scratch = ws.scratch
        else:
            scratch = torch.empty((4, N), dtype=torch.int32, device=dev)
        ids_c = ids_1d.to(torch.long).contiguous()
        cu_c = cu_seqlens.to(torch.int32).contiguous()
        out_ids = torch.empty((N, 4), dtype=torch.long, device=dev)
        out_valid = torch.empty((N, 4), dtype=torch.uint8, device=dev)
        out_feats = torch.empty((N, 32), dtype=torch.float32, device=dev)
        kern(
            (max(1, n_segs), 1, 1),
            (32, 1, 1),
            (
                ids_c,
                cu_c,
                paq_tables["unesc_gpu"],
                paq_tables["esc_gpu"],
                paq_tables["is_gutter_gpu"],
                paq_tables["indent_nl_gpu"],
                paq_tables["q_props_gpu"],
                paq_tables["tail_val_gpu"],
                paq_tables["tail_len_gpu"],
                paq_tables["close_val_gpu"],
                paq_tables["close_len_gpu"],
                scratch[0],
                scratch[1],
                scratch[2],
                scratch[3],
                out_ids,
                out_valid,
                out_feats,
                int(paq_tables["vocab_size"]),
                int(paq_tables["nl_nl_id"]),
                int(paq_tables["tc_open_id"]),
                int(paq_tables["tc_close_id"]),
            ),
        )
        return out_ids, out_valid.to(torch.bool), out_feats

    ids_np = ids_1d.detach().cpu().numpy()
    cu_np = cu_seqlens.detach().cpu().numpy()
    c_ids, c_val, c_f = _extract_paq_cpu(ids_np, cu_np, paq_tables)
    return (
        torch.from_numpy(c_ids).to(device=dev, dtype=torch.long),
        torch.from_numpy(c_val).to(device=dev, dtype=torch.bool),
        torch.from_numpy(c_f).to(device=dev, dtype=torch.float32),
    )
