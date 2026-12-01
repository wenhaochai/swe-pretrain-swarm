"""Hierarchical Bayesian Copy-MTP-Corpus Mixture (`sr-26/exp01`).

Combines three strictly causal, zero-leakage experts at `<tool_call>` positions in normalized probability space:
  1. `TriStreamPPM`: Deterministic exhaustive GPU/CPU multi-view suffix matcher across:
       - Stream 0 (`Raw`): exact session tokens in `[doc_start .. t]`,
       - Stream 1 (`Esc1`): causally flushed non-`<tool_call>` blocks (`system`, `user`, `<think>`, `<tool_response>`)
         RFC-8259 JSON-escaped at block boundaries to preserve fused `\\n + indent` BPE tokens,
       - Stream 2 (`Esc2`): `cat -n` / `grep -n` line-number gutter-stripped + RFC-8259 JSON-escaped blocks,
     with `strip_nl_lut` line-1 indentation conjugation (`"\\n    "` -> `"    "`), bit-exact integer scoring,
     top-4 distinct continuation extraction, and multi-site PPM evidence summation.
  2. `RetroMTP`: Causal retrospective multi-horizon ensembling (`k = 1, 2, 3`) combining `h_t`,
     `head2(h_{t-1}, emb(x_t))`, and `head3(h_{t-2}, emb(x_{t-1}), emb(x_t))` at step `t`.
  3. `CorpusKN`: Runtime-built repo-disjoint `/data/train` `tool_args` 4-gram and 2-gram Kneser-Ney backoff table.
"""
import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

LINE_GUTTER_RE = re.compile(r"(?m)^(?:[ \t]{0,6}\d{1,6}(?:\t|[ ]{1,4}\|[ ]?|\:[ ]?))")
_JSON_ESC_TRANS = str.maketrans({
    "\\": "\\\\",
    '"': '\\"',
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\b": "\\b",
    "\f": "\\f",
})

_NVRTC_PPM_CACHE = {}

_TRISTREAM_PPM_KERNEL_SRC = r"""
#define int64_t long long
#define uint64_t unsigned long long

extern "C" __global__ __launch_bounds__(128, 4)
void tristream_ppm_topk4_kernel(
    const int* __restrict__ w_ids,
    const int* __restrict__ esc1,
    const int* __restrict__ esc2,
    const int* __restrict__ tc_pos,
    const int* __restrict__ raw_start,
    const int* __restrict__ e1_start,
    const int* __restrict__ e1_end,
    const int* __restrict__ e2_start,
    const int* __restrict__ e2_end,
    const int* __restrict__ pb_lens,
    const int* __restrict__ strip_nl_lut,
    const unsigned char* __restrict__ is_indent_tok,
    int* __restrict__ out_cands,
    float* __restrict__ out_scores,
    int* __restrict__ out_bytes,
    float* __restrict__ out_mass,
    int* __restrict__ out_stream,
    int vocab_size
) {
    constexpr int BLOCK = 128;
    constexpr int K_MAX = 24;

    __shared__ int q_tok[K_MAX];
    __shared__ int q_len[K_MAX];
    __shared__ unsigned char q_ind[K_MAX];
    __shared__ int s_klen;

    __shared__ uint64_t smem_key[BLOCK];
    __shared__ int smem_tok[BLOCK];
    __shared__ int smem_bytes[BLOCK];
    __shared__ int smem_stream[BLOCK];
    __shared__ uint64_t smem_mass[4][BLOCK];
    __shared__ int win_tok[4];
    __shared__ int win_iscore[4];
    __shared__ int win_bytes[4];
    __shared__ int win_stream[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int t = tc_pos[m];
    const int r_lo = raw_start[m];

    if (tid == 0) {
        int kl = t - r_lo + 1;
        if (kl > K_MAX) kl = K_MAX;
        if (kl < 0) kl = 0;
        s_klen = kl;
    }
    __syncthreads();

    const int klen = s_klen;
    if (tid < klen) {
        int qt = w_ids[t - tid];
        q_tok[tid] = qt;
        q_len[tid] = (qt >= 0 && qt < vocab_size) ? pb_lens[qt] : 0;
        q_ind[tid] = (qt >= 0 && qt < vocab_size) ? is_indent_tok[qt] : 0;
    }
    __syncthreads();

    if (klen <= 0 || q_len[0] <= 0) {
        if (tid < 4) {
            int idx = m * 4 + tid;
            out_cands[idx] = -1;
            out_scores[idx] = 0.0f;
            out_bytes[idx] = 0;
            out_mass[idx] = 0.0f;
            out_stream[idx] = 0;
        }
        return;
    }

    const int q0 = q_tok[0];
    const int q0_len = q_len[0];

    int loc_tok[4] = {-1, -1, -1, -1};
    uint64_t loc_key[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    int loc_bytes[4] = {0, 0, 0, 0};
    int loc_stream[4] = {0, 0, 0, 0};

    auto insert_local = [&](int cand, uint64_t key, int b_sum, int strm) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (loc_tok[i] == cand) {
                if (key > loc_key[i]) {
                    loc_key[i] = key;
                    loc_bytes[i] = b_sum;
                    loc_stream[i] = strm;
                    while (i > 0 && loc_key[i] > loc_key[i - 1]) {
                        uint64_t tk = loc_key[i - 1]; loc_key[i - 1] = loc_key[i]; loc_key[i] = tk;
                        int tt = loc_tok[i - 1]; loc_tok[i - 1] = loc_tok[i]; loc_tok[i] = tt;
                        int tb = loc_bytes[i - 1]; loc_bytes[i - 1] = loc_bytes[i]; loc_bytes[i] = tb;
                        int ts = loc_stream[i - 1]; loc_stream[i - 1] = loc_stream[i]; loc_stream[i] = ts;
                        i--;
                    }
                }
                return;
            }
        }
        if (key <= loc_key[3]) return;
        loc_key[3] = key;
        loc_tok[3] = cand;
        loc_bytes[3] = b_sum;
        loc_stream[3] = strm;
        #pragma unroll
        for (int i = 3; i > 0; i--) {
            if (loc_key[i] > loc_key[i - 1]) {
                uint64_t tk = loc_key[i - 1]; loc_key[i - 1] = loc_key[i]; loc_key[i] = tk;
                int tt = loc_tok[i - 1]; loc_tok[i - 1] = loc_tok[i]; loc_tok[i] = tt;
                int tb = loc_bytes[i - 1]; loc_bytes[i - 1] = loc_bytes[i]; loc_bytes[i] = tb;
                int ts = loc_stream[i - 1]; loc_stream[i - 1] = loc_stream[i]; loc_stream[i] = ts;
            }
        }
    };

    auto eval_site = [&](const int* __restrict__ seq, int s_lo, int s_hi, int p, int strm, int& out_b, int& out_isc) -> int {
        if (seq[p - 1] != q0) return -1;
        int cand = seq[p];
        if (cand < 0 || cand >= vocab_size || pb_lens[cand] <= 0) return -1;
        int b_sum = q0_len;
        int tok_cnt = 1;
        int max_l = p - s_lo;
        if (max_l > klen) max_l = klen;
        for (int l = 1; l < max_l; l++) {
            int prev_t = seq[p - 1 - l];
            if (prev_t == q_tok[l]) {
                b_sum += q_len[l];
                tok_cnt++;
            } else if (q_ind[l] && prev_t >= 0 && prev_t < vocab_size && strip_nl_lut[prev_t] == q_tok[l]) {
                b_sum += q_len[l];
                tok_cnt++;
                break;
            } else {
                break;
            }
        }
        if (b_sum < 3 && tok_cnt < 2) return -1;
        int b_cap = (b_sum < 128) ? b_sum : 128;
        int t_cap = (tok_cnt < 24) ? tok_cnt : 24;
        int dist = (s_hi - 1) - p;
        if (dist < 0) dist = 0;
        unsigned int d_arg = 1u + ((unsigned int)dist >> 5);
        int ldist = 31 - __clz(d_arg);
        int s_bonus = (strm == 0 && dist < 384) ? 6 : ((strm == 2) ? 2 : ((strm == 1) ? 1 : 0));
        int isc = b_cap * 8 + t_cap * 6 + s_bonus - ldist * 3;
        if (isc < 1) isc = 1;
        out_b = b_sum;
        out_isc = isc;
        return cand;
    };

    // Pass 1: Exhaustive strided scan across Stream 0 (raw), Stream 1 (esc1), Stream 2 (esc2)
    const int s0_lo = r_lo, s0_hi = t + 1;
    for (int p = s0_lo + 1 + tid; p < s0_hi; p += BLOCK) {
        int b_sum = 0, isc = 0;
        int cand = eval_site(w_ids, s0_lo, s0_hi, p, 0, b_sum, isc);
        if (cand >= 0) {
            int b255 = (b_sum < 255) ? b_sum : 255;
            uint64_t key = ((uint64_t)isc << 32) | ((uint64_t)b255 << 20) | (3ULL << 18) | (uint64_t)(65535 - (cand & 65535));
            insert_local(cand, key, b_sum, 0);
        }
    }
    const int s1_lo = e1_start[m], s1_hi = e1_end[m];
    for (int p = s1_lo + 1 + tid; p < s1_hi; p += BLOCK) {
        int b_sum = 0, isc = 0;
        int cand = eval_site(esc1, s1_lo, s1_hi, p, 1, b_sum, isc);
        if (cand >= 0) {
            int b255 = (b_sum < 255) ? b_sum : 255;
            uint64_t key = ((uint64_t)isc << 32) | ((uint64_t)b255 << 20) | (2ULL << 18) | (uint64_t)(65535 - (cand & 65535));
            insert_local(cand, key, b_sum, 1);
        }
    }
    const int s2_lo = e2_start[m], s2_hi = e2_end[m];
    for (int p = s2_lo + 1 + tid; p < s2_hi; p += BLOCK) {
        int b_sum = 0, isc = 0;
        int cand = eval_site(esc2, s2_lo, s2_hi, p, 2, b_sum, isc);
        if (cand >= 0) {
            int b255 = (b_sum < 255) ? b_sum : 255;
            uint64_t key = ((uint64_t)isc << 32) | ((uint64_t)b255 << 20) | (1ULL << 18) | (uint64_t)(65535 - (cand & 65535));
            insert_local(cand, key, b_sum, 2);
        }
    }

    // Deterministic tree-reduction for global Top-4 distinct candidates
    for (int rk = 0; rk < 4; rk++) {
        uint64_t my_k = 0ULL;
        int my_t = -1, my_b = 0, my_s = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int ct = loc_tok[i];
            if (ct < 0) continue;
            bool taken = false;
            for (int j = 0; j < rk; j++) {
                if (ct == win_tok[j]) taken = true;
            }
            if (!taken) {
                my_k = loc_key[i];
                my_t = ct;
                my_b = loc_bytes[i];
                my_s = loc_stream[i];
                break;
            }
        }
        smem_key[tid] = my_k;
        smem_tok[tid] = my_t;
        smem_bytes[tid] = my_b;
        smem_stream[tid] = my_s;
        __syncthreads();

        for (int half = BLOCK / 2; half > 0; half >>= 1) {
            if (tid < half) {
                if (smem_key[tid + half] > smem_key[tid]) {
                    smem_key[tid] = smem_key[tid + half];
                    smem_tok[tid] = smem_tok[tid + half];
                    smem_bytes[tid] = smem_bytes[tid + half];
                    smem_stream[tid] = smem_stream[tid + half];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            win_tok[rk] = smem_tok[0];
            win_iscore[rk] = (int)(smem_key[0] >> 32);
            win_bytes[rk] = smem_bytes[0];
            win_stream[rk] = smem_stream[0];
        }
        __syncthreads();
    }

    if (win_tok[0] < 0) {
        if (tid < 4) {
            int idx = m * 4 + tid;
            out_cands[idx] = -1;
            out_scores[idx] = 0.0f;
            out_bytes[idx] = 0;
            out_mass[idx] = 0.0f;
            out_stream[idx] = 0;
        }
        return;
    }

    // Pass 2: Deterministic integer multi-site PPM evidence summation for the 4 winning candidates
    const int w0 = win_tok[0], w1 = win_tok[1], w2 = win_tok[2], w3 = win_tok[3];
    const int min_b_keep = (win_bytes[0] >= 12) ? (win_bytes[0] / 3) : 2;
    uint64_t mass_acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    auto accum_site = [&](const int* __restrict__ seq, int s_lo, int s_hi, int p, int strm) {
        if (seq[p - 1] != q0) return;
        int cand = seq[p];
        int slot = (cand == w0) ? 0 : ((cand == w1) ? 1 : ((cand == w2) ? 2 : ((cand == w3) ? 3 : -1)));
        if (slot < 0) return;
        int b_sum = 0, isc = 0;
        int ok = eval_site(seq, s_lo, s_hi, p, strm, b_sum, isc);
        if (ok >= 0 && b_sum >= min_b_keep) {
            mass_acc[slot] += (uint64_t)isc * (uint64_t)isc;
        }
    };

    for (int p = s0_lo + 1 + tid; p < s0_hi; p += BLOCK) accum_site(w_ids, s0_lo, s0_hi, p, 0);
    for (int p = s1_lo + 1 + tid; p < s1_hi; p += BLOCK) accum_site(esc1, s1_lo, s1_hi, p, 1);
    for (int p = s2_lo + 1 + tid; p < s2_hi; p += BLOCK) accum_site(esc2, s2_lo, s2_hi, p, 2);

    #pragma unroll
    for (int rk = 0; rk < 4; rk++) {
        smem_mass[rk][tid] = mass_acc[rk];
    }
    __syncthreads();

    for (int half = BLOCK / 2; half > 0; half >>= 1) {
        if (tid < half) {
            #pragma unroll
            for (int rk = 0; rk < 4; rk++) {
                smem_mass[rk][tid] += smem_mass[rk][tid + half];
            }
        }
        __syncthreads();
    }

    if (tid < 4) {
        int idx = m * 4 + tid;
        int wt = win_tok[tid];
        out_cands[idx] = wt;
        out_scores[idx] = (wt >= 0) ? ((float)win_iscore[tid] * 0.125f) : 0.0f;
        out_bytes[idx] = (wt >= 0) ? win_bytes[tid] : 0;
        out_mass[idx] = (wt >= 0) ? ((float)smem_mass[tid][0] * (1.0f / 64.0f)) : 0.0f;
        out_stream[idx] = (wt >= 0) ? win_stream[tid] : 0;
    }
}
"""


def _get_nvrtc_ppm_kernel():
    if not torch.cuda.is_available():
        return None
    dev_idx = torch.cuda.current_device()
    if dev_idx in _NVRTC_PPM_CACHE:
        return _NVRTC_PPM_CACHE[dev_idx]
    try:
        import cuda_kernels as CK
        inc_dirs = CK._ensure_cuda_include_dirs()
        major, _ = torch.cuda.get_device_capability()
        cc = "90" if major >= 9 else f"{major}0"
        kern = torch.cuda._compile_kernel(
            _TRISTREAM_PPM_KERNEL_SRC,
            "tristream_ppm_topk4_kernel",
            compute_capability=cc,
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
    except Exception as exc:
        print(f"[warn] tristream_ppm_topk4_kernel NVRTC fallback to CPU: {exc}", flush=True)
        kern = None
    _NVRTC_PPM_CACHE[dev_idx] = kern
    return kern


def build_tristream_vocab_tables(tok, vocab_size: int, bos_id: int, eos_id: int) -> dict:
    """Builds vocabulary byte lengths, line-1 indent conjugation LUT (`strip_nl_lut`), and special tag IDs."""
    V = int(vocab_size)
    pb = [b""] * V
    if hasattr(tok, "pb") and len(tok.pb) >= V:
        pb = list(tok.pb[:V])
    else:
        for i in range(V):
            try:
                pb[i] = tok.decode([i], skip_special_tokens=False).encode("utf-8")
            except Exception:
                pb[i] = b""

    special_ids = set()
    if hasattr(tok, "special_tokens"):
        special_ids = set(int(v) for v in tok.special_tokens.values())
    if bos_id is not None and bos_id >= 0:
        special_ids.add(int(bos_id))
    if eos_id is not None and eos_id >= 0:
        special_ids.add(int(eos_id))

    pb_lens = np.zeros(V, dtype=np.int32)
    for i in range(V):
        if i == bos_id or i == eos_id:
            pb_lens[i] = 0
        else:
            pb_lens[i] = len(pb[i])

    bytes_to_id = {}
    for i in range(V):
        if i not in special_ids and pb[i]:
            bytes_to_id[pb[i]] = i

    strip_nl_lut = np.full(V, -1, dtype=np.int32)
    is_indent_tok = np.zeros(V, dtype=np.uint8)
    for i in range(V):
        b = pb[i]
        if not b or i in special_ids:
            continue
        if all(ch in (32, 9) for ch in b):
            is_indent_tok[i] = 1
        rest = None
        if len(b) >= 3 and b[0] == 92 and b[1] in (110, 114):  # b"\\n" or b"\\r"
            rest = b[2:]
        elif len(b) >= 2 and b[0] in (10, 13):
            rest = b[1:]
        if rest and all(ch in (32, 9) for ch in rest):
            sp_id = bytes_to_id.get(rest, -1)
            if sp_id >= 0:
                strip_nl_lut[i] = sp_id

    def _tok_id(s: str) -> int:
        if hasattr(tok, "token_to_id"):
            tid = tok.token_to_id(s)
            return int(tid) if tid is not None else -1
        return -1

    tags = {
        "tc_open": _tok_id("<tool_call>"),
        "tc_close": _tok_id("</tool_call>"),
        "tr_open": _tok_id("<tool_response>"),
        "tr_close": _tok_id("</tool_response>"),
        "th_open": _tok_id("<think>"),
        "th_close": _tok_id("</think>"),
        "eot": _tok_id("<|eot_id|>"),
        "sh": _tok_id("<|start_header_id|>"),
        "eh": _tok_id("<|end_header_id|>"),
    }
    fast_specials = all(tags[k] >= 0 for k in ("tc_open", "tc_close", "tr_close", "th_close", "eot"))
    return {
        "pb": pb,
        "pb_lens": pb_lens,
        "strip_nl_lut": strip_nl_lut,
        "is_indent_tok": is_indent_tok,
        "tags": tags,
        "fast_specials": fast_specials,
        "bos_id": int(bos_id) if bos_id is not None else -1,
        "eos_id": int(eos_id),
    }


def _encode_str(tok, s: str) -> list:
    if hasattr(tok, "_enc"):
        return tok._enc.encode(s, allowed_special="all")
    return tok.encode(s, add_special_tokens=False).ids


def build_causal_tristream_buffers(w_ids_list: list, vtbl: dict, tok, include_buffers: bool = True) -> dict:
    """Strictly causal O(T) left-to-right scan producing Stream 1 (`esc1`) & Stream 2 (`esc2`) and `<tool_call>` query bounds."""
    T = len(w_ids_list)
    pb = vtbl["pb"]
    bos_id = vtbl["bos_id"]
    eos_id = vtbl["eos_id"]
    tags = vtbl["tags"]
    fast_enc = getattr(tok, "_enc", None)

    esc1_toks = []
    esc2_toks = []
    tc_pos = []
    raw_start_l = []
    e1_start_l = []
    e1_end_l = []
    e2_start_l = []
    e2_end_l = []

    cur_raw_start = 0
    cur_e1_start = 0
    cur_e2_start = 0

    def _flush_bytes(b_seg: bytes):
        if (not include_buffers) or len(b_seg) < 4:
            return
        s_blk = b_seg.decode("utf-8", errors="ignore")
        if not s_blk:
            return
        esc1_toks.extend(_encode_str(tok, s_blk.translate(_JSON_ESC_TRANS)))
        s_ng = LINE_GUTTER_RE.sub("", s_blk)
        if s_ng != s_blk and len(s_ng) >= 4:
            esc2_toks.extend(_encode_str(tok, s_ng.translate(_JSON_ESC_TRANS)))

    def _flush_slice(lo_s: int, hi_s: int):
        if (not include_buffers) or hi_s <= lo_s:
            return
        if fast_enc is not None:
            _flush_bytes(fast_enc.decode_bytes(w_ids_list[lo_s:hi_s]))
        else:
            _flush_bytes(b"".join(pb[w_ids_list[k]] for k in range(lo_s, hi_s)))

    if vtbl["fast_specials"]:
        tc_open = tags["tc_open"]
        tc_close = tags["tc_close"]
        tr_open = tags["tr_open"]
        tr_close = tags["tr_close"]
        th_open = tags["th_open"]
        th_close = tags["th_close"]
        eot = tags["eot"]
        sh = tags["sh"]
        eh = tags["eh"]

        in_tc = False
        seen_tag = False
        seg_start = 0

        for ti in range(T):
            tid = w_ids_list[ti]
            if tid == eos_id or tid == bos_id:
                cur_raw_start = ti + 1
                cur_e1_start = len(esc1_toks)
                cur_e2_start = len(esc2_toks)
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
                continue

            if tid == tc_open:
                if seen_tag and not in_tc and ti > seg_start:
                    _flush_slice(seg_start, ti)
                in_tc = True
                seen_tag = True
                seg_start = ti + 1
            elif tid == tc_close:
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
            elif tid == tr_close or tid == th_close or tid == eot:
                if not in_tc and ti > seg_start:
                    _flush_slice(seg_start, ti)
                in_tc = False
                seen_tag = True
                seg_start = ti + 1
            elif tid == tr_open or tid == th_open or tid == eh:
                seen_tag = True
                if not in_tc:
                    seg_start = ti + 1
            elif tid == sh:
                seen_tag = True

            # Query if causally inside `<tool_call>`, or before any structural tag in a continuation window
            if in_tc or (not seen_tag):
                tc_pos.append(ti)
                raw_start_l.append(cur_raw_start)
                e1_start_l.append(cur_e1_start)
                e1_end_l.append(len(esc1_toks))
                e2_start_l.append(cur_e2_start)
                e2_end_l.append(len(esc2_toks))
    else:
        in_tc = False
        seen_tag = False
        blk_buf = bytearray()
        tail = b""
        for ti in range(T):
            tid = w_ids_list[ti]
            if tid == eos_id or tid == bos_id:
                cur_raw_start = ti + 1
                cur_e1_start = len(esc1_toks)
                cur_e2_start = len(esc2_toks)
                in_tc = False
                seen_tag = True
                blk_buf.clear()
                tail = b""
                continue
            bt = pb[tid] if 0 <= tid < len(pb) else b""
            tail = (tail + bt)[-48:]
            if (not in_tc) and b"<tool_call>" in tail:
                if seen_tag and blk_buf:
                    _flush_bytes(bytes(blk_buf))
                in_tc = True
                seen_tag = True
                blk_buf.clear()
                tail = b""
            elif in_tc and (b"</tool_call>" in tail or b"<|eot_id|>" in tail):
                in_tc = False
                seen_tag = True
                blk_buf.clear()
                tail = b""
            elif not in_tc:
                blk_buf.extend(bt)
                if b"</tool_response>" in tail or b"</think>" in tail or b"<|eot_id|>" in tail:
                    _flush_bytes(bytes(blk_buf))
                    blk_buf.clear()
                    tail = b""
                    seen_tag = True
                elif b"<tool_response>" in tail or b"<think>" in tail or b"<|end_header_id|>" in tail:
                    blk_buf.clear()
                    tail = b""
                    seen_tag = True
                elif b"<|start_header_id|>" in tail:
                    seen_tag = True
            if in_tc or (not seen_tag):
                tc_pos.append(ti)
                raw_start_l.append(cur_raw_start)
                e1_start_l.append(cur_e1_start)
                e1_end_l.append(len(esc1_toks))
                e2_start_l.append(cur_e2_start)
                e2_end_l.append(len(esc2_toks))

    return {
        "esc1": np.asarray(esc1_toks, dtype=np.int32),
        "esc2": np.asarray(esc2_toks, dtype=np.int32),
        "tc_pos": np.asarray(tc_pos, dtype=np.int32),
        "raw_start": np.asarray(raw_start_l, dtype=np.int32),
        "e1_start": np.asarray(e1_start_l, dtype=np.int32),
        "e1_end": np.asarray(e1_end_l, dtype=np.int32),
        "e2_start": np.asarray(e2_start_l, dtype=np.int32),
        "e2_end": np.asarray(e2_end_l, dtype=np.int32),
    }


def _cpu_ilog2_dist(dist_arr: np.ndarray) -> np.ndarray:
    d_arg = 1 + (np.maximum(0, dist_arr) >> 5)
    out = np.zeros_like(d_arg, dtype=np.int32)
    tmp = d_arg.copy()
    while True:
        mask = tmp > 1
        if not mask.any():
            break
        out[mask] += 1
        tmp[mask] >>= 1
    return out


def _tristream_ppm_scan_cpu(w_ids_np: np.ndarray, bufs: dict, vtbl: dict) -> tuple:
    """Exact bit-identical NumPy CPU fallback matching `tristream_ppm_topk4_kernel`."""
    tc_pos = bufs["tc_pos"]
    M_tc = len(tc_pos)
    out_cands = np.full((M_tc, 4), -1, dtype=np.int32)
    out_scores = np.zeros((M_tc, 4), dtype=np.float32)
    out_bytes = np.zeros((M_tc, 4), dtype=np.int32)
    out_mass = np.zeros((M_tc, 4), dtype=np.float32)
    out_stream = np.zeros((M_tc, 4), dtype=np.int32)
    if M_tc == 0:
        return out_cands, out_scores, out_bytes, out_mass, out_stream

    pb_lens = vtbl["pb_lens"]
    strip_nl = vtbl["strip_nl_lut"]
    is_ind = vtbl["is_indent_tok"]
    V = len(pb_lens)
    esc1 = bufs["esc1"]
    esc2 = bufs["esc2"]
    raw_start = bufs["raw_start"]
    e1_start, e1_end = bufs["e1_start"], bufs["e1_end"]
    e2_start, e2_end = bufs["e2_start"], bufs["e2_end"]

    for m in range(M_tc):
        t = int(tc_pos[m])
        r_lo = int(raw_start[m])
        klen = min(24, t - r_lo + 1)
        if klen <= 0:
            continue
        q0 = int(w_ids_np[t])
        if q0 < 0 or q0 >= V or pb_lens[q0] <= 0:
            continue
        q_tok = [int(w_ids_np[t - l]) for l in range(klen)]
        q_len = [int(pb_lens[qt]) if 0 <= qt < V else 0 for qt in q_tok]
        q_ind = [int(is_ind[qt]) if 0 <= qt < V else 0 for qt in q_tok]
        q0_len = q_len[0]

        best_by_cand = {}
        all_hits = []

        streams = (
            (w_ids_np, r_lo, t + 1, 0),
            (esc1, int(e1_start[m]), int(e1_end[m]), 1),
            (esc2, int(e2_start[m]), int(e2_end[m]), 2),
        )
        for seq, s_lo, s_hi, strm in streams:
            if s_hi <= s_lo + 1:
                continue
            prev_slice = seq[s_lo : s_hi - 1]
            matches = np.flatnonzero(prev_slice == q0)
            if len(matches) == 0:
                continue
            for idx_rel in matches:
                p = s_lo + 1 + int(idx_rel)
                cand = int(seq[p])
                if cand < 0 or cand >= V or pb_lens[cand] <= 0:
                    continue
                b_sum = q0_len
                tok_cnt = 1
                max_l = min(klen, p - s_lo)
                for l in range(1, max_l):
                    prev_t = int(seq[p - 1 - l])
                    if prev_t == q_tok[l]:
                        b_sum += q_len[l]
                        tok_cnt += 1
                    elif q_ind[l] and 0 <= prev_t < V and strip_nl[prev_t] == q_tok[l]:
                        b_sum += q_len[l]
                        tok_cnt += 1
                        break
                    else:
                        break
                if b_sum < 3 and tok_cnt < 2:
                    continue
                b_cap = min(b_sum, 128)
                t_cap = min(tok_cnt, 24)
                dist = max(0, (s_hi - 1) - p)
                d_arg = 1 + (dist >> 5)
                ldist = d_arg.bit_length() - 1
                s_bonus = 6 if (strm == 0 and dist < 384) else (2 if strm == 2 else (1 if strm == 1 else 0))
                isc = max(1, b_cap * 8 + t_cap * 6 + s_bonus - ldist * 3)
                b255 = min(b_sum, 255)
                key = (isc << 32) | (b255 << 20) | ((3 - strm) << 18) | (65535 - (cand & 65535))
                all_hits.append((cand, b_sum, isc))
                prev_best = best_by_cand.get(cand)
                if prev_best is None or key > prev_best[0]:
                    best_by_cand[cand] = (key, isc, b_sum, strm)

        if not best_by_cand:
            continue
        ranked = sorted(best_by_cand.items(), key=lambda kv: kv[1][0], reverse=True)[:4]
        win_set = {kv[0]: rk for rk, kv in enumerate(ranked)}
        best_b0 = ranked[0][1][2]
        min_b_keep = (best_b0 // 3) if best_b0 >= 12 else 2
        mass_acc = [0, 0, 0, 0]
        for cand, b_sum, isc in all_hits:
            rk = win_set.get(cand, -1)
            if rk >= 0 and b_sum >= min_b_keep:
                mass_acc[rk] += isc * isc
        for rk, (cand, (_, isc, b_sum, strm)) in enumerate(ranked):
            out_cands[m, rk] = cand
            out_scores[m, rk] = float(isc) * 0.125
            out_bytes[m, rk] = b_sum
            out_mass[m, rk] = float(mass_acc[rk]) * (1.0 / 64.0)
            out_stream[m, rk] = strm

    return out_cands, out_scores, out_bytes, out_mass, out_stream


def tristream_ppm_scan(w_ids_1d: torch.Tensor, w_ids_list: list, vtbl: dict, vtbl_gpu: dict, tok) -> tuple:
    """Runs causal TriStream transduction + GPU NVRTC kernel (or exact CPU fallback if on CPU)."""
    bufs = build_causal_tristream_buffers(w_ids_list, vtbl, tok)
    device = w_ids_1d.device
    M_tc = int(len(bufs["tc_pos"]))
    if M_tc == 0:
        z_i = torch.empty((0, 4), dtype=torch.long, device=device)
        z_f = torch.empty((0, 4), dtype=torch.float32, device=device)
        return torch.empty((0,), dtype=torch.long, device=device), bufs, z_i, z_f, z_i, z_f, z_i

    kern = _get_nvrtc_ppm_kernel() if device.type == "cuda" else None
    if kern is not None:
        w_i32 = w_ids_1d.to(dtype=torch.int32).contiguous()
        e1_t = (
            torch.from_numpy(bufs["esc1"]).to(device=device, dtype=torch.int32)
            if len(bufs["esc1"]) > 0
            else torch.zeros((1,), dtype=torch.int32, device=device)
        )
        e2_t = (
            torch.from_numpy(bufs["esc2"]).to(device=device, dtype=torch.int32)
            if len(bufs["esc2"]) > 0
            else torch.zeros((1,), dtype=torch.int32, device=device)
        )
        tc_t = torch.from_numpy(bufs["tc_pos"]).to(device=device, dtype=torch.int32)
        rs_t = torch.from_numpy(bufs["raw_start"]).to(device=device, dtype=torch.int32)
        e1s_t = torch.from_numpy(bufs["e1_start"]).to(device=device, dtype=torch.int32)
        e1e_t = torch.from_numpy(bufs["e1_end"]).to(device=device, dtype=torch.int32)
        e2s_t = torch.from_numpy(bufs["e2_start"]).to(device=device, dtype=torch.int32)
        e2e_t = torch.from_numpy(bufs["e2_end"]).to(device=device, dtype=torch.int32)

        out_cands = torch.empty((M_tc, 4), dtype=torch.int32, device=device)
        out_scores = torch.empty((M_tc, 4), dtype=torch.float32, device=device)
        out_bytes = torch.empty((M_tc, 4), dtype=torch.int32, device=device)
        out_mass = torch.empty((M_tc, 4), dtype=torch.float32, device=device)
        out_stream = torch.empty((M_tc, 4), dtype=torch.int32, device=device)
        V = int(len(vtbl["pb_lens"]))

        kern(
            (M_tc, 1, 1),
            (128, 1, 1),
            (
                w_i32,
                e1_t,
                e2_t,
                tc_t,
                rs_t,
                e1s_t,
                e1e_t,
                e2s_t,
                e2e_t,
                vtbl_gpu["pb_lens"],
                vtbl_gpu["strip_nl_lut"],
                vtbl_gpu["is_indent_tok"],
                out_cands,
                out_scores,
                out_bytes,
                out_mass,
                out_stream,
                V,
            ),
        )
        return (
            tc_t.long(),
            bufs,
            out_cands.long(),
            out_scores,
            out_bytes.long(),
            out_mass,
            out_stream.long(),
        )

    w_np = np.asarray(w_ids_list, dtype=np.int32)
    c_np, s_np, b_np, m_np, st_np = _tristream_ppm_scan_cpu(w_np, bufs, vtbl)
    return (
        torch.from_numpy(bufs["tc_pos"]).to(device=device, dtype=torch.long),
        bufs,
        torch.from_numpy(c_np).to(device=device, dtype=torch.long),
        torch.from_numpy(s_np).to(device=device, dtype=torch.float32),
        torch.from_numpy(b_np).to(device=device, dtype=torch.long),
        torch.from_numpy(m_np).to(device=device, dtype=torch.float32),
        torch.from_numpy(st_np).to(device=device, dtype=torch.long),
    )


# ---------------- Runtime Repo-Disjoint `/data/train` `tool_args` 4/2-Gram Kneser-Ney Table ----------------
NGRAM4_BITS = 20
NGRAM4_SLOTS = 1 << NGRAM4_BITS
NGRAM2_BITS = 19
NGRAM2_SLOTS = 1 << NGRAM2_BITS


def _hash4_np(c4: np.ndarray, c3: np.ndarray, c2: np.ndarray, c1: np.ndarray):
    with np.errstate(over="ignore"):
        h = (
            c4.astype(np.int64) * np.int64(0x517CC1B727220A95)
            ^ c3.astype(np.int64) * np.int64(0x2545F4914F6CDD1D)
            ^ c2.astype(np.int64) * np.int64(0x165667B19E3779F9)
            ^ c1.astype(np.int64) * np.int64(0x27D4EB2F165667C5)
        )
        h = h ^ ((h >> np.int64(29)) & np.int64(0x7FFFFFFFF))
        h = h * np.int64(0x369DEA0F31A53F85)
        h = h ^ ((h >> np.int64(31)) & np.int64(0x1FFFFFFFF))
    slot = (h & np.int64(NGRAM4_SLOTS - 1)).astype(np.int64)
    tag = ((h >> np.int64(20)) & np.int64(0x7FFFFFF)).astype(np.int32)
    tag = np.where(tag == 0, np.int32(1), tag)
    return slot, tag


def _hash2_np(c2: np.ndarray, c1: np.ndarray):
    with np.errstate(over="ignore"):
        key = (c2.astype(np.int64) << np.int64(16)) | (c1.astype(np.int64) & np.int64(0xFFFF))
        h = key * np.int64(0x517CC1B727220A95)
        h = h ^ ((h >> np.int64(27)) & np.int64(0x1FFFFFFFFF))
    slot = (h & np.int64(NGRAM2_SLOTS - 1)).astype(np.int64)
    tag = (key & np.int64(0x7FFFFFF)).astype(np.int32)
    tag = np.where(tag == 0, np.int32(1), tag)
    return slot, tag


def _hash4_torch(c4: torch.Tensor, c3: torch.Tensor, c2: torch.Tensor, c1: torch.Tensor):
    h = (
        c4.long() * 0x517CC1B727220A95
        ^ c3.long() * 0x2545F4914F6CDD1D
        ^ c2.long() * 0x165667B19E3779F9
        ^ c1.long() * 0x27D4EB2F165667C5
    )
    h = h ^ ((h >> 29) & 0x7FFFFFFFF)
    h = h * 0x369DEA0F31A53F85
    h = h ^ ((h >> 31) & 0x1FFFFFFFF)
    slot = h & (NGRAM4_SLOTS - 1)
    tag = ((h >> 20) & 0x7FFFFFF).to(torch.int32)
    tag = torch.where(tag == 0, torch.ones_like(tag), tag)
    return slot, tag


def _hash2_torch(c2: torch.Tensor, c1: torch.Tensor):
    key = (c2.long() << 16) | (c1.long() & 0xFFFF)
    h = key * 0x517CC1B727220A95
    h = h ^ ((h >> 27) & 0x1FFFFFFFFF)
    slot = h & (NGRAM2_SLOTS - 1)
    tag = (key & 0x7FFFFFF).to(torch.int32)
    tag = torch.where(tag == 0, torch.ones_like(tag), tag)
    return slot, tag


def _pack_hash_top2(slots: np.ndarray, tags: np.ndarray, tgts: np.ndarray, n_slots: int, min_tot: int = 3) -> dict:
    """Vectorized exact `(slot, tag, tgt)` aggregation -> top-2 continuations per hash slot."""
    if len(slots) == 0:
        return {
            "tag": np.zeros(n_slots, dtype=np.int32),
            "tok": np.full((n_slots, 2), -1, dtype=np.int32),
            "prob": np.zeros((n_slots, 2), dtype=np.float32),
            "lcnt": np.zeros(n_slots, dtype=np.float32),
        }
    # Pack `(slot: 21b, tag: 27b, tgt: 16b)` into uint64 for exact sort-reduce
    tag27 = (tags.astype(np.uint64) & np.uint64(0x7FFFFFF))
    packed = (slots.astype(np.uint64) << np.uint64(43)) | (tag27 << np.uint64(16)) | (tgts.astype(np.uint64) & np.uint64(0xFFFF))
    uniq, counts = np.unique(packed, return_counts=True)

    u_slot = (uniq >> np.uint64(43)).astype(np.int64)
    u_tag27 = ((uniq >> np.uint64(16)) & np.uint64(0x7FFFFFF)).astype(np.int32)
    u_tgt = (uniq & np.uint64(0xFFFF)).astype(np.int32)
    u_cnt = counts.astype(np.int64)

    # Group by `(slot, tag27)` to find dominant tag in each slot (collision resolution keeps highest-volume context!)
    ctx_key = uniq >> np.uint64(16)
    u_ctx, ctx_start, ctx_inv = np.unique(ctx_key, return_index=True, return_inverse=True)
    ctx_tot = np.bincount(ctx_inv, weights=u_cnt).astype(np.int64)
    keep_ctx = ctx_tot >= int(min_tot)
    if not keep_ctx.any():
        return {
            "tag": np.zeros(n_slots, dtype=np.int32),
            "tok": np.full((n_slots, 2), -1, dtype=np.int32),
            "prob": np.zeros((n_slots, 2), dtype=np.float32),
            "lcnt": np.zeros(n_slots, dtype=np.float32),
        }

    # For each slot, pick the context with largest `ctx_tot`
    ctx_slots = (u_ctx >> np.uint64(27)).astype(np.int64)
    valid_ctx_idx = np.flatnonzero(keep_ctx)
    v_slots = ctx_slots[valid_ctx_idx]
    v_tots = ctx_tot[valid_ctx_idx]
    # Sort ascending by tot so last write per slot wins!
    ord_ctx = np.argsort(v_tots, kind="mergesort")
    win_ctx_for_slot = np.full(n_slots, -1, dtype=np.int64)
    win_ctx_for_slot[v_slots[ord_ctx]] = valid_ctx_idx[ord_ctx]

    # Filter `(u_slot, ctx_inv)` to winning contexts only
    row_keep = win_ctx_for_slot[u_slot] == ctx_inv
    r_slot = u_slot[row_keep]
    r_tgt = u_tgt[row_keep]
    r_cnt = u_cnt[row_keep]
    r_ctx = ctx_inv[row_keep]
    r_tot = ctx_tot[r_ctx].astype(np.float32)

    # Recover full 31-bit tag for winning contexts from first occurrence in `slots/tags`
    # Map `(slot, tag27)` -> full 31-bit `tags` by storing full tag for `row_keep`
    # Recompute tag lookup cleanly via `u_tag27` (we also match `tag & 0x7FFFFFF` at query time for 100% consistency!)
    r_tag27 = u_tag27[row_keep]
    r_tag27 = np.where(r_tag27 == 0, np.int32(1), r_tag27)

    # Sort `(r_slot, -r_cnt, r_tgt)` so rank-0 and rank-1 within each `r_slot` are exact top-2!
    sort_key = (r_slot.astype(np.int64) << 32) | ((0x7FFFFFFF - np.minimum(r_cnt, 0x7FFFFFFF)) & 0x7FFFFFFF)
    order = np.argsort(sort_key, kind="mergesort")
    r_slot = r_slot[order]
    r_tgt = r_tgt[order]
    r_cnt = r_cnt[order].astype(np.float32)
    r_tot = r_tot[order]
    r_tag27 = r_tag27[order]

    out_tag = np.zeros(n_slots, dtype=np.int32)
    out_tok = np.full((n_slots, 2), -1, dtype=np.int32)
    out_prob = np.zeros((n_slots, 2), dtype=np.float32)
    out_lcnt = np.zeros(n_slots, dtype=np.float32)

    if len(r_slot) > 0:
        is_first = np.empty(len(r_slot), dtype=bool)
        is_first[0] = True
        is_first[1:] = r_slot[1:] != r_slot[:-1]
        i0 = np.flatnonzero(is_first)
        s0 = r_slot[i0]
        out_tag[s0] = r_tag27[i0]
        out_tok[s0, 0] = r_tgt[i0]
        # Kneser-Ney absolute discounting (D = 0.65)
        tot0 = r_tot[i0]
        out_prob[s0, 0] = np.maximum(r_cnt[i0] - 0.65, 0.1) / (tot0 + 1.5)
        out_lcnt[s0] = np.log1p(tot0)

        i1 = i0 + 1
        has_second = (i1 < len(r_slot)) & (r_slot[np.minimum(i1, len(r_slot) - 1)] == s0)
        i1_v = i1[has_second]
        s1 = r_slot[i1_v]
        out_tok[s1, 1] = r_tgt[i1_v]
        out_prob[s1, 1] = np.maximum(r_cnt[i1_v] - 0.65, 0.05) / (r_tot[i1_v] + 1.5)

        # Normalize top-2 distribution so sum(prob) == 1.0 on valid rows
        psum = np.maximum(out_prob[s0, 0] + out_prob[s0, 1], 1e-6)
        out_prob[s0, 0] /= psum
        out_prob[s0, 1] /= psum

    return {"tag": out_tag, "tok": out_tok, "prob": out_prob, "lcnt": out_lcnt}


def build_corpus_ngram_table(
    toks: np.ndarray,
    offs: np.ndarray,
    cats_mmap: np.ndarray,
    p_inc: np.ndarray,
    holdout_set: set,
    eos_id: int,
    bos_id: int,
    seed: int = 0,
    max_arg_tokens: int = 12_000_000,
) -> tuple:
    """Builds repo-disjoint `/data/train` `tool_args` 4-gram & 2-gram backoff tables in ~1.2s on CPU."""
    t0 = time.perf_counter()
    n_docs = len(offs)
    rng = np.random.default_rng(int(seed) + 5150)
    eligible = [i for i in range(n_docs) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) >= 16]
    if not eligible:
        empty4 = _pack_hash_top2(np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.int32), NGRAM4_SLOTS)
        empty2 = _pack_hash_top2(np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.int32), NGRAM2_SLOTS)
        return {"t4": empty4, "t2": empty2}, {"build_s": 0.0, "n_arg_toks": 0}

    el_arr = np.asarray(eligible, dtype=np.int64)
    w_arr = np.maximum(p_inc[el_arr].astype(np.float64), 1e-3)
    w_arr /= w_arr.sum()
    perm = rng.choice(el_arr, size=len(el_arr), replace=False, p=w_arr)

    c4_l, c3_l, c2_l, c1_l, tgt_l = [], [], [], [], []
    c2_b, c1_b, tgt_b = [], [], []
    collected = 0

    # Batch contiguous slices for fast vectorized NumPy extraction
    batch_docs = 2048
    for b_start in range(0, len(perm), batch_docs):
        if collected >= max_arg_tokens:
            break
        sub = np.sort(perm[b_start : b_start + batch_docs])
        for d_i in sub:
            lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if hi - lo < 6:
                continue
            d_cats = cats_mmap[lo:hi] & 0x7F
            arg_idx = np.flatnonzero((d_cats == 6) | (d_cats == 7) | (d_cats == 9))
            if len(arg_idx) == 0:
                continue
            d_toks = toks[lo:hi]
            idx2 = arg_idx[arg_idx >= 2]
            if len(idx2) > 0:
                t_tgt2 = d_toks[idx2]
                valid2 = (t_tgt2 != eos_id) & (t_tgt2 != bos_id)
                idx2 = idx2[valid2]
                if len(idx2) > 0:
                    c2_b.append(d_toks[idx2 - 2])
                    c1_b.append(d_toks[idx2 - 1])
                    tgt_b.append(d_toks[idx2])
                    collected += len(idx2)
            idx4 = arg_idx[arg_idx >= 4]
            if len(idx4) > 0:
                t_tgt4 = d_toks[idx4]
                valid4 = (t_tgt4 != eos_id) & (t_tgt4 != bos_id)
                idx4 = idx4[valid4]
                if len(idx4) > 0:
                    c4_l.append(d_toks[idx4 - 4])
                    c3_l.append(d_toks[idx4 - 3])
                    c2_l.append(d_toks[idx4 - 2])
                    c1_l.append(d_toks[idx4 - 1])
                    tgt_l.append(d_toks[idx4])
            if collected >= max_arg_tokens:
                break

    if c4_l:
        c4_all = np.concatenate(c4_l)
        c3_all = np.concatenate(c3_l)
        c2_all = np.concatenate(c2_l)
        c1_all = np.concatenate(c1_l)
        t4_all = np.concatenate(tgt_l)
        s4, tg4 = _hash4_np(c4_all, c3_all, c2_all, c1_all)
        tbl4 = _pack_hash_top2(s4, tg4, t4_all, NGRAM4_SLOTS, min_tot=3)
    else:
        tbl4 = _pack_hash_top2(np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.int32), NGRAM4_SLOTS)

    if c2_b:
        c2_2 = np.concatenate(c2_b)
        c1_2 = np.concatenate(c1_b)
        t2_2 = np.concatenate(tgt_b)
        s2, tg2 = _hash2_np(c2_2, c1_2)
        tbl2 = _pack_hash_top2(s2, tg2, t2_2, NGRAM2_SLOTS, min_tot=6)
    else:
        tbl2 = _pack_hash_top2(np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.int32), NGRAM2_SLOTS)

    stats = {
        "build_s": round(time.perf_counter() - t0, 2),
        "n_arg_toks": int(collected),
        "n_4gram_filled": int((tbl4["tag"] > 0).sum()),
        "n_2gram_filled": int((tbl2["tag"] > 0).sum()),
    }
    return {"t4": tbl4, "t2": tbl2}, stats


class CorpusKNLookup:
    """Device-resident O(1) lookup wrapper for `CorpusKN` 4-gram and 2-gram tables."""

    def __init__(self, payload: dict, device: torch.device):
        self.device = device
        t4, t2 = payload["t4"], payload["t2"]
        self.t4_tag = torch.as_tensor(t4["tag"], dtype=torch.int32, device=device)
        self.t4_tok = torch.as_tensor(t4["tok"], dtype=torch.long, device=device)
        self.t4_prob = torch.as_tensor(t4["prob"], dtype=torch.float32, device=device)
        self.t4_lcnt = torch.as_tensor(t4["lcnt"], dtype=torch.float32, device=device)

        self.t2_tag = torch.as_tensor(t2["tag"], dtype=torch.int32, device=device)
        self.t2_tok = torch.as_tensor(t2["tok"], dtype=torch.long, device=device)
        self.t2_prob = torch.as_tensor(t2["prob"], dtype=torch.float32, device=device)
        self.t2_lcnt = torch.as_tensor(t2["lcnt"], dtype=torch.float32, device=device)

    def query(self, w_ids_1d: torch.Tensor, tc_pos: torch.Tensor, raw_start: torch.Tensor) -> tuple:
        """Returns `(kn_tok [M, 2], kn_prob [M, 2], kn_lcnt [M], kn_order [M])` strictly causally at `tc_pos`."""
        M_tc = tc_pos.shape[0]
        if M_tc == 0:
            return (
                torch.empty((0, 2), dtype=torch.long, device=self.device),
                torch.empty((0, 2), dtype=torch.float32, device=self.device),
                torch.empty((0,), dtype=torch.float32, device=self.device),
                torch.empty((0,), dtype=torch.float32, device=self.device),
            )
        t_cl1 = (tc_pos - 1).clamp(min=0)
        t_cl2 = (tc_pos - 2).clamp(min=0)
        t_cl3 = (tc_pos - 3).clamp(min=0)

        c1 = w_ids_1d.index_select(0, tc_pos)
        c2 = w_ids_1d.index_select(0, t_cl1)
        c3 = w_ids_1d.index_select(0, t_cl2)
        c4 = w_ids_1d.index_select(0, t_cl3)

        ok4 = (tc_pos - raw_start) >= 3
        ok2 = (tc_pos - raw_start) >= 1

        s4, tg4 = _hash4_torch(c4, c3, c2, c1)
        tg4_27 = tg4 & 0x7FFFFFF
        tg4_27 = torch.where(tg4_27 == 0, torch.ones_like(tg4_27), tg4_27)
        hit4 = ok4 & (self.t4_tag.index_select(0, s4) == tg4_27)

        s2, tg2 = _hash2_torch(c2, c1)
        tg2_27 = tg2 & 0x7FFFFFF
        tg2_27 = torch.where(tg2_27 == 0, torch.ones_like(tg2_27), tg2_27)
        hit2 = ok2 & (~hit4) & (self.t2_tag.index_select(0, s2) == tg2_27)

        tok4 = self.t4_tok.index_select(0, s4)
        prob4 = self.t4_prob.index_select(0, s4)
        lc4 = self.t4_lcnt.index_select(0, s4)

        tok2 = self.t2_tok.index_select(0, s2)
        prob2 = self.t2_prob.index_select(0, s2)
        lc2 = self.t2_lcnt.index_select(0, s2)

        no_tok = torch.full_like(tok4, -1)
        no_prob = torch.zeros_like(prob4)
        kn_tok = torch.where(hit4[:, None], tok4, torch.where(hit2[:, None], tok2, no_tok))
        kn_prob = torch.where(hit4[:, None], prob4, torch.where(hit2[:, None], prob2, no_prob))
        kn_lcnt = torch.where(hit4, lc4, torch.where(hit2, lc2, torch.zeros_like(lc4)))
        kn_ord = torch.where(hit4, torch.ones_like(lc4), torch.where(hit2, torch.full_like(lc4, 0.4), torch.zeros_like(lc4)))
        return kn_tok, kn_prob, kn_lcnt, kn_ord


# ---------------- Shared Multi-Horizon `RetroMTP` Adapter (`k = 2, 3`) ----------------
class MTPHorizonHead(nn.Module):
    """Gated Bilinear Horizon Head (`k=2` or `k=3`) trained on `<tool_call>` spans and used causally at inference."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = nn.Parameter(torch.ones(self.d))
        self.w_gate = nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = nn.Linear(self.d, self.d, bias=False)
        self.out_ln = nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# ---------------- Differentiable Gate & Probability-Space Mixture ----------------
DEFAULT_MIX_PARAMS = [
    -3.20,  # 0: copy bias
    0.85,   # 1: log1p(B0) weight
    0.95,   # 2: I[B0 >= 12]
    0.95,   # 3: I[B0 >= 28]
    0.75,   # 4: I[B0 >= 56]
    0.90,   # 5: copy concentration u_t = P_copy(c0)
    -1.60,  # 6: neural p_max (suppresses copy when neural is already 99% confident)
    0.35,   # 7: log(p_nn(c0) + 1e-4) agreement bonus
    0.15,   # 8: stream == 0 (raw) bonus
    0.08,   # 9: stream == 2 (gutter-stripped) bonus
    0.35,   # 10: copy candidate score temperature tau
    -3.80,  # 11: CorpusKN bias
    0.45,   # 12: CorpusKN log_count * order weight
    -1.80,  # 13: CorpusKN neural p_max suppression
    -2.60,  # 14: RetroMTP h2 logit (sigmoid -> ~0.07)
    -3.20,  # 15: RetroMTP h3 logit (sigmoid -> ~0.04)
]


def compute_gate_and_copy_probs(
    p_max_nn: torch.Tensor,
    lp_nn_c0: torch.Tensor,
    ppm_cands: torch.Tensor,
    ppm_scores: torch.Tensor,
    ppm_bytes: torch.Tensor,
    ppm_mass: torch.Tensor,
    ppm_stream: torch.Tensor,
    kn_tok: torch.Tensor,
    kn_prob: torch.Tensor,
    kn_lcnt: torch.Tensor,
    kn_ord: torch.Tensor,
    theta: torch.Tensor,
):
    """Differentiable [M] / [M, 4] gate & expert distribution computation shared by calibration and `M.logits`."""
    has_copy = ppm_cands[:, 0] >= 0
    valid_c = ppm_cands >= 0
    tau = F.softplus(theta[10]).clamp(min=0.02, max=2.5)

    s_shift = (ppm_scores - ppm_scores[:, 0:1]) * tau
    log_m = torch.log(ppm_mass.clamp(min=1e-4)) * 0.25
    cand_logits = torch.where(valid_c, s_shift + log_m, torch.full_like(ppm_scores, -1e9))
    p_copy = F.softmax(cand_logits, dim=-1)
    p_copy = torch.where(valid_c, p_copy, torch.zeros_like(p_copy))
    u_conc = p_copy[:, 0]

    b0 = ppm_bytes[:, 0].to(torch.float32)
    s0 = ppm_stream[:, 0]
    g_copy = (
        theta[0]
        + theta[1] * torch.log1p(b0)
        + theta[2] * (b0 >= 12.0).to(torch.float32)
        + theta[3] * (b0 >= 28.0).to(torch.float32)
        + theta[4] * (b0 >= 56.0).to(torch.float32)
        + theta[5] * u_conc
        + theta[6] * p_max_nn
        + theta[7] * lp_nn_c0.clamp(min=-9.2)
        + theta[8] * (s0 == 0).to(torch.float32)
        + theta[9] * (s0 == 2).to(torch.float32)
    ).clamp(min=-12.0, max=4.1)
    g_copy = torch.where(has_copy, g_copy, torch.full_like(g_copy, -1e9))

    has_kn = (kn_tok[:, 0] >= 0) & (kn_ord > 0.0)
    g_kn = (
        theta[11]
        + theta[12] * (kn_lcnt * kn_ord)
        + theta[13] * p_max_nn
    ).clamp(min=-12.0, max=1.4)
    g_kn = torch.where(has_kn, g_kn, torch.full_like(g_kn, -1e9))

    gate_3 = torch.stack([torch.zeros_like(g_copy), g_copy, g_kn], dim=-1)
    log_pi = F.log_softmax(gate_3, dim=-1)
    return log_pi, p_copy, has_copy, has_kn


@torch.no_grad()
def eval_mtp_horizons_chunked(
    mtp_mod: ToolCallMTPAdapter,
    model,
    h_1d: torch.Tensor,
    w_ids_1d: torch.Tensor,
    q_pos: torch.Tensor,
    need_h2: bool = True,
    need_h3: bool = True,
    chunk: int = 256,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Evaluate `mtp_mod.head2` and `mtp_mod.head3` in fixed zero-padded chunks of `chunk` rows
    under IEEE-754 FP32 (`allow_tf32=False`) so prefix rows are 100% invariant to `len(q_pos)`.
    """
    M_q = int(q_pos.numel())
    V = int(model.lm_head.weight.shape[0])
    dev = h_1d.device
    if M_q == 0:
        z = torch.empty((0, V), dtype=torch.float32, device=dev)
        return (z if need_h2 else None), (z if need_h3 else None)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Wt_fp32 = model.lm_head.weight.detach().float().t().contiguous()
        emb_w = model.embed.weight.detach()
        out2 = torch.empty((M_q, V), dtype=torch.float32, device=dev) if need_h2 else None
        out3 = torch.empty((M_q, V), dtype=torch.float32, device=dev) if need_h3 else None

        for st in range(0, M_q, chunk):
            ed = min(st + chunk, M_q)
            n = ed - st
            qp = q_pos[st:ed]
            if n < chunk:
                qp = F.pad(qp, (0, chunk - n), value=int(qp[0].item()))

            e_cur = emb_w.index_select(0, w_ids_1d.index_select(0, qp)).float()
            if need_h2 and out2 is not None:
                h_p1 = h_1d.index_select(0, (qp - 1).clamp(min=0)).float()
                z2 = mtp_mod.head2(h_p1, e_cur)
                lp2 = F.log_softmax(z2 @ Wt_fp32, dim=-1).clamp(min=-40.0)
                out2[st:ed] = lp2[:n]

            if need_h3 and out3 is not None:
                h_p2 = h_1d.index_select(0, (qp - 2).clamp(min=0)).float()
                e_p1 = emb_w.index_select(0, w_ids_1d.index_select(0, (qp - 1).clamp(min=0))).float()
                z3 = mtp_mod.head3(h_p2, e_p1, e_cur)
                lp3 = F.log_softmax(z3 @ Wt_fp32, dim=-1).clamp(min=-40.0)
                out3[st:ed] = lp3[:n]

        return out2, out3
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def apply_mixture_on_window_logits(
    logits_2d: torch.Tensor,
    h_1d: torch.Tensor,
    w_ids_1d: torch.Tensor,
    w_ids_list: list,
    model,
    mtp_mod,
    vtbl: dict,
    vtbl_gpu: dict,
    tok,
    kn_lookup,
    mix_cfg: dict,
    pointer=None,
    h_mid_1d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Applies calibrated 3-level causal stack (`SessionPointer + RetroMTP + TriStreamPPM + CorpusKN`)
    in normalized log-prob space on `<tool_call>` rows with strict batch-size invariance.
    """
    if not mix_cfg or not mix_cfg.get("enabled", False):
        return logits_2d
    T, V = logits_2d.shape
    device = logits_2d.device
    theta = torch.tensor(mix_cfg["params"], dtype=torch.float32, device=device)

    use_ptr = (pointer is not None) and bool(mix_cfg.get("use_ptr", False))
    use_ppm = bool(mix_cfg.get("use_ppm", True))
    use_kn = (kn_lookup is not None) and bool(mix_cfg.get("use_kn", False))
    use_mtp = (mtp_mod is not None) and bool(mix_cfg.get("use_mtp", False))

    if use_ppm:
        tc_pos, bufs, ppm_cands, ppm_scores, ppm_bytes, ppm_mass, ppm_stream = tristream_ppm_scan(
            w_ids_1d, w_ids_list, vtbl, vtbl_gpu, tok
        )
    else:
        bufs = build_causal_tristream_buffers(w_ids_list, vtbl, tok, include_buffers=False)
        tc_pos = torch.from_numpy(bufs["tc_pos"]).to(device=device, dtype=torch.long)
        ppm_cands = ppm_scores = ppm_bytes = ppm_mass = ppm_stream = None

    M_tc = int(tc_pos.shape[0])
    if M_tc == 0:
        return logits_2d

    raw_start_t = torch.from_numpy(bufs["raw_start"]).to(device=device, dtype=torch.long)

    # 1. Base neural log-probabilities (+ optional learned `SessionPointer` semantic/canonical-suffix head)
    lp_nn = F.log_softmax(logits_2d.index_select(0, tc_pos).float(), dim=-1).clamp(min=-40.0)
    if use_ptr:
        from pointer import eval_pointer_chunked

        lp_nn = eval_pointer_chunked(
            pointer,
            w_ids_1d,
            h_1d,
            tc_pos,
            lp_nn,
            eos_id=int(vtbl["eos_id"]),
            bos_id=int(vtbl["bos_id"]),
            lm_is_logprob=True,
            chunk=128,
            h_mid=h_mid_1d,
        ).clamp(min=-40.0)

    # Gate features `p_max_nn` and `lp_nn_c0` are anchored at post-SessionPointer `lp_nn`
    # so `calibrate_bayesian_mixture._eval_nll_bits` and `apply_mixture_on_window_logits` match identically.
    if use_ppm or use_kn:
        if not use_ppm:
            ppm_cands = torch.full((M_tc, 4), -1, dtype=torch.long, device=device)
            ppm_scores = torch.zeros((M_tc, 4), dtype=torch.float32, device=device)
            ppm_bytes = torch.zeros((M_tc, 4), dtype=torch.long, device=device)
            ppm_mass = torch.zeros((M_tc, 4), dtype=torch.float32, device=device)
            ppm_stream = torch.zeros((M_tc, 4), dtype=torch.long, device=device)
        p_max_nn = torch.exp(lp_nn.max(dim=-1).values)
        c0_safe = ppm_cands[:, 0].clamp(min=0, max=V - 1)
        lp_nn_c0 = lp_nn.gather(1, c0_safe[:, None]).squeeze(-1)
        lp_nn_c0 = torch.where(ppm_cands[:, 0] >= 0, lp_nn_c0, torch.full_like(lp_nn_c0, -9.2))

    # 2. Optional causal `RetroMTP` (`k=2, 3`) probability-space fusion (chunked FP32 for exact causality)
    if use_mtp:
        a2 = float(torch.sigmoid(theta[14]).item()) * 0.35
        a3 = float(torch.sigmoid(theta[15]).item()) * 0.25
        ok2 = (tc_pos - raw_start_t) >= 1
        ok3 = (tc_pos - raw_start_t) >= 2
        run_h2 = (a2 > 0.002) and bool(ok2.any())
        run_h3 = (a3 > 0.002) and bool(ok3.any())
        if run_h2 or run_h3:
            lp2, lp3 = eval_mtp_horizons_chunked(
                mtp_mod, model, h_1d, w_ids_1d, tc_pos, need_h2=run_h2, need_h3=run_h3, chunk=256
            )
            w_h1 = torch.ones((M_tc, 1), dtype=torch.float32, device=device)
            terms = []
            if run_h2 and lp2 is not None:
                m2f = ok2.to(torch.float32)[:, None] * a2
                w_h1 = w_h1 - m2f
                terms.append((m2f, lp2))
            if run_h3 and lp3 is not None:
                m3f = ok3.to(torch.float32)[:, None] * a3
                w_h1 = w_h1 - m3f
                terms.append((m3f, lp3))
            if terms:
                acc = lp_nn + torch.log(w_h1.clamp(min=0.25))
                for mf, lpk in terms:
                    has_m = mf.squeeze(-1) > 1e-6
                    if bool(has_m.any()):
                        sub_idx = torch.nonzero(has_m, as_tuple=False).squeeze(-1)
                        acc_sub = torch.logaddexp(
                            acc.index_select(0, sub_idx),
                            lpk.index_select(0, sub_idx) + torch.log(mf.index_select(0, sub_idx)),
                        )
                        acc.index_copy_(0, sub_idx, acc_sub)
                lp_nn = acc

    # 3. Optional NVRTC GPU `TriStreamPPM` (`Raw + Esc1 + Esc2 + indent-conj`) & `CorpusKN` residual mixture
    if use_ppm or use_kn:
        if use_kn:
            kn_tok, kn_prob, kn_lcnt, kn_ord = kn_lookup.query(w_ids_1d, tc_pos, raw_start_t)
        else:
            kn_tok = torch.full((M_tc, 2), -1, dtype=torch.long, device=device)
            kn_prob = torch.zeros((M_tc, 2), dtype=torch.float32, device=device)
            kn_lcnt = torch.zeros((M_tc,), dtype=torch.float32, device=device)
            kn_ord = torch.zeros((M_tc,), dtype=torch.float32, device=device)

        log_pi, p_copy, has_copy, has_kn = compute_gate_and_copy_probs(
            p_max_nn, lp_nn_c0, ppm_cands, ppm_scores, ppm_bytes, ppm_mass, ppm_stream,
            kn_tok, kn_prob, kn_lcnt, kn_ord, theta
        )

        out_tc = lp_nn + log_pi[:, 0:1]
        if use_ppm:
            for k in range(4):
                ck = ppm_cands[:, k]
                pk = p_copy[:, k]
                vk = has_copy & (ck >= 0) & (ck < V) & (pk > 1e-7)
                if bool(vk.any()):
                    r_idx = torch.nonzero(vk, as_tuple=False).squeeze(-1)
                    c_idx = ck.index_select(0, r_idx)
                    cur_v = out_tc[r_idx, c_idx]
                    add_v = log_pi[r_idx, 1] + torch.log(pk.index_select(0, r_idx))
                    out_tc[r_idx, c_idx] = torch.logaddexp(cur_v, add_v)

        if use_kn:
            for k in range(2):
                ck = kn_tok[:, k]
                pk = kn_prob[:, k]
                vk = has_kn & (ck >= 0) & (ck < V) & (pk > 1e-7)
                if bool(vk.any()):
                    r_idx = torch.nonzero(vk, as_tuple=False).squeeze(-1)
                    c_idx = ck.index_select(0, r_idx)
                    cur_v = out_tc[r_idx, c_idx]
                    add_v = log_pi[r_idx, 2] + torch.log(pk.index_select(0, r_idx))
                    out_tc[r_idx, c_idx] = torch.logaddexp(cur_v, add_v)
    else:
        out_tc = lp_nn

    logits_out = logits_2d.clone()
    logits_out.index_copy_(0, tc_pos, out_tc)
    return logits_out


# ---------------- Fast Unseen-Repo Holdout Calibration (`< 8s` on 8xH100) ----------------
def calibrate_bayesian_mixture(
    model,
    mtp_mod,
    ctok,
    kn_payload: dict,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    assistant_spans_fn,
    tool_call_spans_fn,
    tool_args_spans_fn,
    doc_boundaries_fn,
    rope_tables_fn,
    smoke_mode: bool = False,
    pointer=None,
    window_eval_fn=None,
) -> tuple:
    """Extracts compact sufficient statistics on unseen-repo `/data/train` holdout sessions across 8 GPUs,
    fits ablative mixture arms (`SessionPointer`, `RetroMTP`, `TriStreamPPM`, `CorpusKN`) on the first half
    of holdout docs, and selects the strictly best arm on the disjoint second half.
    """
    t0 = time.perf_counter()
    disabled_cfg = {
        "enabled": False,
        "use_ptr": False,
        "use_ppm": False,
        "use_mtp": False,
        "use_kn": False,
        "params": list(DEFAULT_MIX_PARAMS),
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return disabled_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    V = int(model.c["vocab"])
    bos_id = int(model.c.get("bos_id", -1))
    eos_id = int(model.c.get("eos_id", -1))
    eot_id = int(model.c.get("eot_id", -1))
    vtbl = build_tristream_vocab_tables(ctok, V, bos_id, eos_id)
    vtbl_gpu = {
        "pb_lens": torch.from_numpy(vtbl["pb_lens"]).to(device=device, dtype=torch.int32),
        "strip_nl_lut": torch.from_numpy(vtbl["strip_nl_lut"]).to(device=device, dtype=torch.int32),
        "is_indent_tok": torch.from_numpy(vtbl["is_indent_tok"]).to(device=device, dtype=torch.uint8),
    }
    kn_lookup = CorpusKNLookup(kn_payload, device) if kn_payload is not None else None

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = rope_tables_fn(seq_len, r_dim, model.c["rope_theta"], device)
    L = int(seq_len)
    S = max(1, L // 2)

    rec_doc = []
    rec_lp1_tgt = []
    rec_lpptr_tgt = []
    rec_lp2_tgt = []
    rec_lp3_tgt = []
    rec_has_h2 = []
    rec_has_h3 = []
    rec_pmax_base = []
    rec_lpc0_base = []
    rec_pmax_ptr = []
    rec_lpc0_ptr = []
    rec_cands = []
    rec_scores = []
    rec_bytes = []
    rec_mass = []
    rec_stream = []
    rec_kntok = []
    rec_knprob = []
    rec_knlcnt = []
    rec_knord = []
    rec_tgt = []
    doc_arg_bytes = np.zeros(n_docs, dtype=np.float64)
    all_windows = []
    for d_idx in range(n_docs):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(32768, L * 12):
            text = text[: max(32768, L * 12)]
        asst_sp = assistant_spans_fn(text)
        tc_sp = tool_call_spans_fn(text, asst_sp)
        a_spans = tool_args_spans_fn(text, tc_sp)
        if not a_spans:
            continue
        ids_list = ctok.encode(text) if hasattr(ctok, "encode") else []
        n_tok = len(ids_list)
        if n_tok < 8:
            continue
        offs_list = ctok.token_offsets(text)
        t_ends = np.array([e for _, e in offs_list], dtype=np.int64)
        t_Lens = np.array([e - s for s, e in offs_list], dtype=np.int64)
        s_arr = np.array([s for s, _ in a_spans], dtype=np.int64)
        e_arr = np.array([e for _, e in a_spans], dtype=np.int64)
        j_sp = np.searchsorted(s_arr, t_ends - 1, side="right") - 1
        in_args = (t_Lens > 0) & (j_sp >= 0) & ((t_ends - 1) < e_arr[np.clip(j_sp, 0, None)])
        if not in_args.any():
            continue
        doc_arg_bytes[d_idx] = float(sum(len(text[s:e].encode("utf-8")) for s, e in a_spans))

        pos_cursor = 0
        w_idx = 0
        while pos_cursor < n_tok:
            lo = 0 if w_idx == 0 else max(0, min(pos_cursor - (L - S), n_tok - L))
            if w_idx > 0 and lo + L < pos_cursor + 1:
                lo = pos_cursor - (L - S)
            hi = min(n_tok, lo + L)
            score_from = 0 if w_idx == 0 else max(1, pos_cursor - lo)
            w_sub = ids_list[lo:hi]
            Tw = len(w_sub)
            if Tw < 4:
                break
            u_mask = in_args[lo:hi].copy()
            u_mask[: max(1, score_from)] = False
            q_scored = np.flatnonzero(u_mask) - 1
            if len(q_scored) > 0:
                all_windows.append((Tw, d_idx, len(all_windows), w_sub, q_scored))
            pos_cursor = hi
            w_idx += 1
            if hi >= n_tok:
                break

    # Shard calibration across DDP ranks by window (sorted longest-first) to avoid collective skew
    all_windows.sort(key=lambda x: (-x[0], x[2]))
    my_windows = all_windows[rank::world]
    W = model.lm_head.weight.detach()

    need_mid = pointer is not None
    with torch.no_grad():
        for Tw, d_idx, _, w_sub, q_scored in my_windows:
            ids_2d = torch.tensor([w_sub], dtype=torch.long, device=device)
            ids_1d = ids_2d.reshape(-1)
            if window_eval_fn is not None:
                if need_mid:
                    lg_1d, h_1d, h_mid_1d = window_eval_fn(ids_1d, w_sub, return_mid=True)
                else:
                    lg_1d, h_1d = window_eval_fn(ids_1d, w_sub)
                    h_mid_1d = None
            else:
                cu_r, _, pos_r, dk_r = doc_boundaries_fn(ids_2d, eos_id=eos_id)
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
                if need_mid:
                    h_1d, h_mid_1d = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, Tw),
                        log_pos=lp_r, sink_local=sl_r, return_mid=True,
                    )
                else:
                    h_1d = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, Tw),
                        log_pos=lp_r, sink_local=sl_r,
                    )
                    h_mid_1d = None
                lg_1d = None

            tc_pos_w, bufs_w, cands_w, scores_w, bytes_w, mass_w, stream_w = tristream_ppm_scan(
                ids_1d, w_sub, vtbl, vtbl_gpu, ctok
            )
            pos_to_m = np.full(Tw, -1, dtype=np.int32)
            pos_to_m[bufs_w["tc_pos"]] = np.arange(len(bufs_w["tc_pos"]), dtype=np.int32)
            m_sel_np = pos_to_m[q_scored]
            keep_q = m_sel_np >= 0
            q_scored = q_scored[keep_q]
            m_sel_np = m_sel_np[keep_q]

            if len(q_scored) > 0:
                q_t = torch.from_numpy(q_scored).to(device=device, dtype=torch.long)
                m_t = torch.from_numpy(m_sel_np).to(device=device, dtype=torch.long)
                tgt_t = ids_1d.index_select(0, q_t + 1)
                rs_all = torch.from_numpy(bufs_w["raw_start"]).to(device=device, dtype=torch.long)
                rs_q = rs_all.index_select(0, m_t)

                if lg_1d is not None:
                    lp1 = F.log_softmax(lg_1d.index_select(0, q_t).float(), dim=-1).clamp(min=-40.0)
                else:
                    Wt = W.to(h_1d.dtype).t()
                    lp1 = F.log_softmax((h_1d.index_select(0, q_t) @ Wt).float(), dim=-1).clamp(min=-40.0)
                lp1_y = lp1.gather(1, tgt_t[:, None]).squeeze(-1)
                pmax_b = torch.exp(lp1.max(dim=-1).values)

                c_sel = cands_w.index_select(0, m_t)
                s_sel = scores_w.index_select(0, m_t)
                b_sel = bytes_w.index_select(0, m_t)
                ms_sel = mass_w.index_select(0, m_t)
                st_sel = stream_w.index_select(0, m_t)

                c0_s = c_sel[:, 0].clamp(min=0, max=V - 1)
                lpc0_b = lp1.gather(1, c0_s[:, None]).squeeze(-1)
                lpc0_b = torch.where(c_sel[:, 0] >= 0, lpc0_b, torch.full_like(lpc0_b, -9.2))

                if pointer is not None:
                    from pointer import eval_pointer_chunked

                    lp_ptr = eval_pointer_chunked(
                        pointer,
                        ids_1d,
                        h_1d,
                        q_t,
                        lp1,
                        eos_id=eos_id,
                        bos_id=bos_id,
                        lm_is_logprob=True,
                        chunk=128,
                        h_mid=h_mid_1d,
                    ).clamp(min=-40.0)
                    lpptr_y = lp_ptr.gather(1, tgt_t[:, None]).squeeze(-1)
                    pmax_p = torch.exp(lp_ptr.max(dim=-1).values)
                    lpc0_p = lp_ptr.gather(1, c0_s[:, None]).squeeze(-1)
                    lpc0_p = torch.where(c_sel[:, 0] >= 0, lpc0_p, torch.full_like(lpc0_p, -9.2))
                else:
                    lpptr_y = lp1_y
                    pmax_p = pmax_b
                    lpc0_p = lpc0_b

                if mtp_mod is not None:
                    ok2 = (q_t - rs_q) >= 1
                    ok3 = (q_t - rs_q) >= 2
                    lp2, lp3 = eval_mtp_horizons_chunked(
                        mtp_mod, model, h_1d, ids_1d, q_t, need_h2=True, need_h3=True, chunk=256
                    )
                    lp2_y = lp2.gather(1, tgt_t[:, None]).squeeze(-1)
                    lp3_y = lp3.gather(1, tgt_t[:, None]).squeeze(-1)
                else:
                    ok2 = torch.zeros_like(q_t, dtype=torch.bool)
                    ok3 = torch.zeros_like(q_t, dtype=torch.bool)
                    lp2_y = lp1_y
                    lp3_y = lp1_y

                if kn_lookup is not None:
                    knt, knp, knlc, kno = kn_lookup.query(ids_1d, q_t, rs_q)
                else:
                    Mq = q_t.shape[0]
                    knt = torch.full((Mq, 2), -1, dtype=torch.long, device=device)
                    knp = torch.zeros((Mq, 2), dtype=torch.float32, device=device)
                    knlc = torch.zeros((Mq,), dtype=torch.float32, device=device)
                    kno = torch.zeros((Mq,), dtype=torch.float32, device=device)

                rec_doc.append(np.full(len(q_scored), d_idx, dtype=np.int32))
                rec_lp1_tgt.append(lp1_y.cpu().numpy())
                rec_lpptr_tgt.append(lpptr_y.cpu().numpy())
                rec_lp2_tgt.append(lp2_y.cpu().numpy())
                rec_lp3_tgt.append(lp3_y.cpu().numpy())
                rec_has_h2.append(ok2.cpu().numpy())
                rec_has_h3.append(ok3.cpu().numpy())
                rec_pmax_base.append(pmax_b.cpu().numpy())
                rec_lpc0_base.append(lpc0_b.cpu().numpy())
                rec_pmax_ptr.append(pmax_p.cpu().numpy())
                rec_lpc0_ptr.append(lpc0_p.cpu().numpy())
                rec_cands.append(c_sel.cpu().numpy())
                rec_scores.append(s_sel.cpu().numpy())
                rec_bytes.append(b_sel.cpu().numpy())
                rec_mass.append(ms_sel.cpu().numpy())
                rec_stream.append(st_sel.cpu().numpy())
                rec_kntok.append(knt.cpu().numpy())
                rec_knprob.append(knp.cpu().numpy())
                rec_knlcnt.append(knlc.cpu().numpy())
                rec_knord.append(kno.cpu().numpy())
                rec_tgt.append(tgt_t.cpu().numpy())

    local_pkg = None
    if rec_doc:
        local_pkg = (
            np.concatenate(rec_doc),
            np.concatenate(rec_lp1_tgt),
            np.concatenate(rec_lpptr_tgt),
            np.concatenate(rec_lp2_tgt),
            np.concatenate(rec_lp3_tgt),
            np.concatenate(rec_has_h2),
            np.concatenate(rec_has_h3),
            np.concatenate(rec_pmax_base),
            np.concatenate(rec_lpc0_base),
            np.concatenate(rec_pmax_ptr),
            np.concatenate(rec_lpc0_ptr),
            np.concatenate(rec_cands),
            np.concatenate(rec_scores),
            np.concatenate(rec_bytes),
            np.concatenate(rec_mass),
            np.concatenate(rec_stream),
            np.concatenate(rec_kntok),
            np.concatenate(rec_knprob),
            np.concatenate(rec_knlcnt),
            np.concatenate(rec_knord),
            np.concatenate(rec_tgt),
            doc_arg_bytes,
        )

    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_pkg)
    else:
        gathered = [local_pkg]

    pkgs = [p for p in gathered if p is not None]
    if not pkgs:
        return disabled_cfg, {"status": "no_scored_tokens", "cal_s": round(time.perf_counter() - t0, 2)}

    doc_id = torch.from_numpy(np.concatenate([p[0] for p in pkgs])).to(device=device, dtype=torch.long)
    lp1_y = torch.from_numpy(np.concatenate([p[1] for p in pkgs])).to(device=device, dtype=torch.float32)
    lpptr_y = torch.from_numpy(np.concatenate([p[2] for p in pkgs])).to(device=device, dtype=torch.float32)
    lp2_y = torch.from_numpy(np.concatenate([p[3] for p in pkgs])).to(device=device, dtype=torch.float32)
    lp3_y = torch.from_numpy(np.concatenate([p[4] for p in pkgs])).to(device=device, dtype=torch.float32)
    ok2 = torch.from_numpy(np.concatenate([p[5] for p in pkgs])).to(device=device, dtype=torch.bool)
    ok3 = torch.from_numpy(np.concatenate([p[6] for p in pkgs])).to(device=device, dtype=torch.bool)
    pmax_b = torch.from_numpy(np.concatenate([p[7] for p in pkgs])).to(device=device, dtype=torch.float32)
    lpc0_b = torch.from_numpy(np.concatenate([p[8] for p in pkgs])).to(device=device, dtype=torch.float32)
    pmax_p = torch.from_numpy(np.concatenate([p[9] for p in pkgs])).to(device=device, dtype=torch.float32)
    lpc0_p = torch.from_numpy(np.concatenate([p[10] for p in pkgs])).to(device=device, dtype=torch.float32)
    cands = torch.from_numpy(np.concatenate([p[11] for p in pkgs])).to(device=device, dtype=torch.long)
    scores = torch.from_numpy(np.concatenate([p[12] for p in pkgs])).to(device=device, dtype=torch.float32)
    mbytes = torch.from_numpy(np.concatenate([p[13] for p in pkgs])).to(device=device, dtype=torch.long)
    mmass = torch.from_numpy(np.concatenate([p[14] for p in pkgs])).to(device=device, dtype=torch.float32)
    mstream = torch.from_numpy(np.concatenate([p[15] for p in pkgs])).to(device=device, dtype=torch.long)
    kntok = torch.from_numpy(np.concatenate([p[16] for p in pkgs])).to(device=device, dtype=torch.long)
    knprob = torch.from_numpy(np.concatenate([p[17] for p in pkgs])).to(device=device, dtype=torch.float32)
    knlcnt = torch.from_numpy(np.concatenate([p[18] for p in pkgs])).to(device=device, dtype=torch.float32)
    knord = torch.from_numpy(np.concatenate([p[19] for p in pkgs])).to(device=device, dtype=torch.float32)
    tgt = torch.from_numpy(np.concatenate([p[20] for p in pkgs])).to(device=device, dtype=torch.long)
    tot_doc_bytes = np.maximum.reduce([p[21] for p in pkgs])

    valid_docs = sorted(int(d) for d in np.flatnonzero(tot_doc_bytes > 0))
    if len(valid_docs) < 2:
        fit_mask = torch.ones_like(doc_id, dtype=torch.bool)
        val_mask = fit_mask
        fit_bytes = max(1.0, float(tot_doc_bytes.sum()))
        val_bytes = fit_bytes
    else:
        fit_set = set(valid_docs[::2])
        val_set = set(valid_docs[1::2])
        doc_np = doc_id.cpu().numpy()
        fit_mask = torch.from_numpy(np.isin(doc_np, list(fit_set))).to(device=device)
        val_mask = torch.from_numpy(np.isin(doc_np, list(val_set))).to(device=device)
        fit_bytes = max(1.0, float(sum(tot_doc_bytes[d] for d in fit_set)))
        val_bytes = max(1.0, float(sum(tot_doc_bytes[d] for d in val_set)))

    ln2 = math.log(2.0)
    cand_match = (cands == tgt[:, None]).to(torch.float32)
    kn_match = (kntok == tgt[:, None]).to(torch.float32)

    def _eval_nll_bits(
        th: torch.Tensor,
        u_ptr: bool,
        u_ppm: bool,
        u_mtp: bool,
        u_kn: bool,
        mask: torch.Tensor,
        denom_bytes: float,
    ) -> torch.Tensor:
        lp_src = lpptr_y[mask] if (u_ptr and pointer is not None) else lp1_y[mask]
        if u_mtp and mtp_mod is not None:
            a2 = torch.sigmoid(th[14]) * 0.35
            a3 = torch.sigmoid(th[15]) * 0.25
            m2 = ok2[mask].to(torch.float32) * a2
            m3 = ok3[mask].to(torch.float32) * a3
            w1 = (1.0 - m2 - m3).clamp(min=0.25)
            p_nn_y = w1 * torch.exp(lp_src) + m2 * torch.exp(lp2_y[mask]) + m3 * torch.exp(lp3_y[mask])
            lp_nn_y = torch.log(p_nn_y.clamp(min=1e-18))
        else:
            lp_nn_y = lp_src

        if not u_ppm and not u_kn:
            return (-torch.sum(lp_nn_y) / ln2) / denom_bytes

        pm_cur = pmax_p[mask] if (u_ptr and pointer is not None) else pmax_b[mask]
        lc_cur = lpc0_p[mask] if (u_ptr and pointer is not None) else lpc0_b[mask]
        c_cur = cands[mask] if u_ppm else torch.full_like(cands[mask], -1)
        k_ord_eff = knord[mask] if (u_kn and kn_payload is not None) else torch.zeros_like(knord[mask])

        log_pi, p_copy, _, _ = compute_gate_and_copy_probs(
            pm_cur, lc_cur, c_cur, scores[mask], mbytes[mask], mmass[mask], mstream[mask],
            kntok[mask], knprob[mask], knlcnt[mask], k_ord_eff, th
        )
        p_copy_y = (p_copy * cand_match[mask]).sum(dim=-1) if u_ppm else torch.zeros_like(lp_nn_y)
        p_kn_y = (knprob[mask] * kn_match[mask]).sum(dim=-1) if (u_kn and kn_payload is not None) else torch.zeros_like(lp_nn_y)

        p_mix_y = (
            torch.exp(log_pi[:, 0] + lp_nn_y)
            + torch.exp(log_pi[:, 1]) * p_copy_y
            + torch.exp(log_pi[:, 2]) * p_kn_y
        ).clamp(min=1e-18)
        bits = -torch.sum(torch.log(p_mix_y)) / ln2
        return bits / denom_bytes

    with torch.no_grad():
        base_fit_bpb = float((-lp1_y[fit_mask].sum() / ln2 / fit_bytes).item())
        base_val_bpb = float((-lp1_y[val_mask].sum() / ln2 / val_bytes).item())

    init_th = torch.tensor(DEFAULT_MIX_PARAMS, dtype=torch.float32, device=device)
    has_m = mtp_mod is not None
    has_k = kn_payload is not None
    has_p = pointer is not None

    arms = [("ppm_only", False, True, False, False)]
    if has_m:
        arms.append(("mtp_only", False, False, True, False))
        arms.append(("ppm_mtp", False, True, True, False))
    if has_k:
        arms.append(("ppm_kn", False, True, False, True))
    if has_m and has_k:
        arms.append(("ppm_kn_mtp", False, True, True, True))
    if has_p:
        arms.append(("ptr_only", True, False, False, False))
        arms.append(("ptr_ppm", True, True, False, False))
        if has_m:
            arms.append(("ptr_mtp", True, False, True, False))
            arms.append(("ptr_ppm_mtp", True, True, True, False))
        if has_k:
            arms.append(("ptr_ppm_kn", True, True, False, True))
        if has_m and has_k:
            arms.append(("ptr_ppm_kn_mtp", True, True, True, True))

    best_val_bpb = base_val_bpb
    best_cfg = disabled_cfg
    arm_scores = {"static_neural": round(base_val_bpb, 6)}

    with torch.enable_grad():
        for arm_name, u_ptr, u_ppm, u_mtp, u_kn in arms:
            th = init_th.clone().detach()
            if u_ppm or u_mtp or u_kn:
                th.requires_grad_(True)
                opt_cal = torch.optim.Adam([th], lr=0.05)
                n_iters = 70 if smoke_mode else 200
                for _ in range(n_iters):
                    opt_cal.zero_grad()
                    loss_bpb = _eval_nll_bits(th, u_ptr, u_ppm, u_mtp, u_kn, fit_mask, fit_bytes)
                    reg = 1e-4 * (th - init_th).square().sum()
                    (loss_bpb + reg).backward()
                    opt_cal.step()
            with torch.no_grad():
                v_bpb = float(_eval_nll_bits(th, u_ptr, u_ppm, u_mtp, u_kn, val_mask, val_bytes).item())
                arm_scores[arm_name] = round(v_bpb, 6)
                if v_bpb < best_val_bpb - 1e-5:
                    best_val_bpb = v_bpb
                    best_cfg = {
                        "enabled": True,
                        "arm": arm_name,
                        "use_ptr": bool(u_ptr),
                        "use_ppm": bool(u_ppm),
                        "use_mtp": bool(u_mtp),
                        "use_kn": bool(u_kn),
                        "params": [round(float(x), 6) for x in th.detach().cpu().tolist()],
                    }

    info = {
        "status": f"enabled:{best_cfg.get('arm')}" if best_cfg["enabled"] else "kept_static",
        "n_scored_toks": int(tgt.numel()),
        "n_valid_docs": len(valid_docs),
        "base_fit_bpb": round(base_fit_bpb, 6),
        "base_val_bpb": round(base_val_bpb, 6),
        "best_val_bpb": round(best_val_bpb, 6),
        "val_gain_bpb": round(base_val_bpb - best_val_bpb, 6),
        "arm_val_bpb": arm_scores,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return best_cfg, info

